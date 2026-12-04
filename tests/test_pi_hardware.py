"""Mocked tests for BME280 and PCF8591 acquisition; no Pi hardware required."""
from __future__ import annotations

import sys
import types
import unittest
from unittest.mock import patch

from tools.pi_hardware import PiHardware


class FakeI2C:
    def __init__(self, *_args):
        pass

    def try_lock(self):
        return True

    def scan(self):
        return [0x76, 0x48]

    def unlock(self):
        pass


class PiHardwareTests(unittest.TestCase):
    def modules(self, sensor_ctor):
        board = types.ModuleType("board")
        board.SCL, board.SDA = object(), object()
        busio = types.ModuleType("busio")
        busio.I2C = FakeI2C
        package = types.ModuleType("adafruit_bme280")
        package.__path__ = []
        basic = types.ModuleType("adafruit_bme280.basic")
        basic.Adafruit_BME280_I2C = sensor_ctor
        package.basic = basic
        return {"board": board, "busio": busio,
                "adafruit_bme280": package, "adafruit_bme280.basic": basic}

    def create_hardware(self, sensor_ctor):
        with patch.dict(sys.modules, self.modules(sensor_ctor)):
            hardware = PiHardware()
        return hardware

    def test_bme280_driver_reads_temperature_pressure_and_real_humidity(self):
        made = []

        class Sensor:
            temperature = 23.75
            pressure = 1007.2
            relative_humidity = 48.6

        def construct(bus, address):
            made.append((bus, address))
            return Sensor()

        hardware = self.create_hardware(construct)
        hardware.detect_adc = lambda: False
        result = hardware.read(humidity_manual=90.0)
        self.assertEqual(made[0][1], 0x76)
        self.assertEqual(result["temperature_c"], 23.75)
        self.assertEqual(result["pressure_hpa"], 1007.2)
        self.assertEqual(result["humidity_pct"], 48.6)
        self.assertEqual(result["humidity_source"], "BME280")
        self.assertTrue(result["hardware"]["bme280"])
        self.assertTrue(result["hardware"]["bmp280"])  # legacy status alias

    def test_missing_bme280_has_diagnostics_and_no_implicit_humidity(self):
        def missing(_bus, address):
            raise RuntimeError("Failed to find BME280! Chip ID 0x60 at 0x76")

        hardware = self.create_hardware(missing)
        hardware.detect_adc = lambda: False
        result = hardware.read()
        self.assertFalse(result["hardware"]["bme280"])
        self.assertNotIn("humidity_pct", result)
        self.assertTrue(any("BME280:" in error for error in result["diagnostics"]))

    def test_invalid_bme_measurements_are_omitted_and_reported(self):
        class Sensor:
            temperature = float("nan")
            pressure = 1200.0
            relative_humidity = 101.0

        hardware = self.create_hardware(lambda *_args, **_kwargs: Sensor())
        hardware.detect_adc = lambda: False
        result = hardware.read()
        self.assertNotIn("temperature_c", result)
        self.assertNotIn("pressure_hpa", result)
        self.assertNotIn("humidity_pct", result)
        self.assertEqual(len(result["diagnostics"]), 3)

    def test_invalid_bme_humidity_uses_only_explicit_manual_fallback(self):
        class Sensor:
            temperature = 22.0
            pressure = 1000.0
            relative_humidity = float("nan")

        hardware = self.create_hardware(lambda *_args, **_kwargs: Sensor())
        hardware.detect_adc = lambda: False
        result = hardware.read(humidity_manual=57.0)
        self.assertEqual(result["humidity_pct"], 57.0)
        self.assertEqual(result["humidity_source"], "manual-demonstration")

    def test_manual_humidity_is_validated_and_labelled(self):
        hardware = self.create_hardware(lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("absent")))
        hardware.detect_adc = lambda: False
        self.assertNotIn("humidity_pct", hardware.read())
        result = hardware.read(humidity_manual=60.0)
        self.assertEqual(result["humidity_pct"], 60.0)
        self.assertEqual(result["humidity_source"], "manual-demonstration")
        with self.assertRaises(ValueError):
            hardware.read(humidity_manual=101.0)

    def test_pcf8591_channel_read_returns_raw_adc_without_gas_units(self):
        class Message(list):
            pass

        class I2CMessage:
            @staticmethod
            def write(address, data):
                return ("write", address, data)

            @staticmethod
            def read(address, size):
                return Message([0] * size)

        class SMBus:
            instances = []

            def __init__(self, _bus):
                self.messages = []
                self.instances.append(self)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def i2c_rdwr(self, message):
                self.messages.append(message)
                if isinstance(message, Message):
                    message[:] = [0, 137]

        smbus2 = types.ModuleType("smbus2")
        smbus2.SMBus, smbus2.i2c_msg = SMBus, I2CMessage
        hardware = PiHardware.__new__(PiHardware)
        hardware.adc_address = 0x48
        hardware.detect_adc = lambda: True
        with patch.dict(sys.modules, {"smbus2": smbus2}):
            raw = hardware.read_adc(channel=2)
        self.assertEqual(raw, 137)
        self.assertEqual(SMBus.instances[0].messages[0], ("write", 0x48, [0x42]))
        self.assertIsInstance(SMBus.instances[0].messages[1], Message)
        SMBus.instances.clear()
        hardware.bme280 = None
        hardware.sht = None
        hardware.errors = []
        hardware.gas_adc_low = hardware.gas_adc_high = None
        with patch.dict(sys.modules, {"smbus2": smbus2}):
            sample = hardware.read(adc_channel=2)
        self.assertEqual(sample["mq135_adc"], 137)
        self.assertIsNone(sample["gas_feature"])
        self.assertIn("not established", sample["gas_status"])
        with self.assertRaises(ValueError):
            hardware.read_adc(channel=4)


if __name__ == "__main__":
    unittest.main()
