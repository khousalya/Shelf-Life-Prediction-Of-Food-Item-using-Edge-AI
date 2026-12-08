"""Raspberry Pi 5 BME280, PCF8591/MQ135 and explicit humidity fallback."""
from __future__ import annotations

import argparse
import json
import math
import time


class PiHardware:
    def __init__(self, bmp_address=0x76, adc_address=0x48, humidity_source="",
                 gas_adc_low=None, gas_adc_high=None):
        self.bmp_address, self.adc_address = bmp_address, adc_address
        self.humidity_source = humidity_source
        self.gas_adc_low = gas_adc_low
        self.gas_adc_high = gas_adc_high
        self.bus = None
        self.bme280 = None
        # Compatibility alias: earlier Pi code/status called the environmental
        # device ``bmp`` even though the deployed part is now correctly a BME280.
        self.bmp = None
        self.sht = None
        self.errors = []
        self._connect()

    def _connect(self):
        try:
            import board, busio
            self.bus = busio.I2C(board.SCL, board.SDA)
        except Exception as exc:
            self.errors.append(f"I2C bus: {exc}")
            return
        try:
            from adafruit_bme280 import basic as adafruit_bme280
            self.bme280 = adafruit_bme280.Adafruit_BME280_I2C(
                self.bus, address=self.bmp_address
            )
            self.bmp = self.bme280
        except Exception as exc:
            self.errors.append(f"BME280: {exc}")
        if self.bus is not None and self.humidity_source.lower() == "sht31":
            try:
                import adafruit_sht31d
                self.sht = adafruit_sht31d.SHT31D(self.bus)
            except Exception as exc:
                self.errors.append(f"SHT31 humidity: {exc}")

    def detect_adc(self):
        if self.bus is None:
            return False
        try:
            while not self.bus.try_lock():
                time.sleep(.01)
            try:
                return self.adc_address in self.bus.scan()
            finally:
                self.bus.unlock()
        except Exception as exc:
            self.errors.append(f"PCF8591 scan: {exc}")
            return False

    def read_adc(self, channel=0):
        if channel not in range(4):
            raise ValueError("PCF8591 channel must be 0..3")
        if not self.detect_adc():
            raise RuntimeError(f"PCF8591 not detected at I2C 0x{self.adc_address:02x}")
        try:
            from smbus2 import SMBus, i2c_msg
            # PCF8591 control byte: single-ended input, channel select bits 0..1.
            with SMBus(1) as bus:
                bus.i2c_rdwr(i2c_msg.write(self.adc_address, [0x40 | channel]))
                read = i2c_msg.read(self.adc_address, 2)
                bus.i2c_rdwr(read)
                return list(read)[1]  # first conversion is the previous sample
        except ImportError as exc:
            raise RuntimeError("install smbus2 for PCF8591 ADC access") from exc

    def read(self, humidity_manual=None, adc_channel=0):
        adc_available = self.detect_adc()
        data = {"hardware": {"bme280": self.bme280 is not None,
                              # Retained for existing dashboard/status consumers.
                              "bmp280": self.bme280 is not None,
                              "pcf8591": adc_available,
                              "humidity": False},
                "diagnostics": list(self.errors)}
        if self.bme280 is not None:
            self._read_bme280(data)
        if self.sht is not None:
            if "humidity_pct" not in data:
                self._read_humidity(data, self.sht.relative_humidity, "SHT31")
        if "humidity_pct" not in data and humidity_manual is not None:
            h = float(humidity_manual)
            self._read_humidity(data, h, "manual-demonstration")
        data["hardware"]["humidity"] = "humidity_pct" in data
        if adc_available:
            try:
                raw = self.read_adc(adc_channel)
            except Exception as exc:
                data["hardware"]["pcf8591"] = False
                data["diagnostics"].append(f"PCF8591/MQ135 read failed: {exc}")
                data.update(mq135_adc=None, gas_feature=None, gas_status="ADC read failed")
            else:
                gas_feature = None
                gas_status = "raw ADC only; calibration and training-scale mapping not established"
                if self.gas_adc_low is not None and self.gas_adc_high is not None:
                    try:
                        gas_feature = self.map_adc_to_training_feature(
                            raw, self.gas_adc_low, self.gas_adc_high
                        )
                        gas_status = "explicit user linear mapping to training Gas feature range; not ppm"
                    except (TypeError, ValueError) as exc:
                        data["diagnostics"].append(f"MQ135 gas-feature calibration invalid: {exc}")
                        gas_status = "raw ADC only; configured calibration is invalid"
                data.update(mq135_adc=raw, gas_feature=gas_feature, gas_status=gas_status)
        else:
            data.update(mq135_adc=None, gas_feature=None, gas_status="ADC unavailable")
        return data

    @staticmethod
    def _valid_measurement(value, low, high):
        value = float(value)
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"value {value!r} is outside valid range {low}..{high}")
        return value

    def _read_bme280(self, data):
        # Read independently so one corrupt channel does not hide the other valid
        # measurements from the same sensor.
        for attr, output, bounds in (
            ("temperature", "temperature_c", (-40.0, 85.0)),
            ("pressure", "pressure_hpa", (300.0, 1100.0)),
            ("relative_humidity", "humidity_pct", (0.0, 100.0)),
        ):
            try:
                value = self._valid_measurement(getattr(self.bme280, attr), *bounds)
                if output == "humidity_pct":
                    self._read_humidity(data, value, "BME280")
                else:
                    data[output] = round(value, 2)
            except Exception as exc:
                data["diagnostics"].append(f"BME280 {output} read invalid: {exc}")

    @classmethod
    def _read_humidity(cls, data, value, source):
        value = cls._valid_measurement(value, 0.0, 100.0)
        data.update(humidity_pct=round(value, 2), humidity_source=source)

    @staticmethod
    def map_adc_to_training_feature(adc: int, adc_at_152: float, adc_at_193: float) -> float:
        """Explicit two-point demo calibration onto recorded model feature units.

        Values 152..193 are the training-run Gas feature envelope, not ppm. The
        caller must supply measured ADC reference points; we do not infer them.
        """
        if adc_at_152 == adc_at_193:
            raise ValueError("calibration reference ADC values must differ")
        fraction = (float(adc) - float(adc_at_152)) / (float(adc_at_193) - float(adc_at_152))
        return min(193.0, max(152.0, 152.0 + fraction * 41.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--humidity", type=float, help="Explicit manual demo input, percent RH")
    ap.add_argument("--adc-channel", type=int, default=0)
    ap.add_argument("--bmp-address", type=lambda x: int(x, 0), default=0x76)
    ap.add_argument("--adc-address", type=lambda x: int(x, 0), default=0x48)
    ap.add_argument("--humidity-source", default="", help="sht31 to probe optional SHT31")
    ap.add_argument("--gas-adc-at-152", type=float, help="explicit MQ135 ADC reference for training Gas=152")
    ap.add_argument("--gas-adc-at-193", type=float, help="explicit MQ135 ADC reference for training Gas=193")
    args = ap.parse_args()
    print(json.dumps(PiHardware(args.bmp_address, args.adc_address, args.humidity_source,
        args.gas_adc_at_152, args.gas_adc_at_193).read(args.humidity, args.adc_channel), indent=2))


if __name__ == "__main__":
    main()
