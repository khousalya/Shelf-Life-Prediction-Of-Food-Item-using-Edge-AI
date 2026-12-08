"""Periodically publish real BMP280/PCF8591 readings (no synthesized inputs)."""
from __future__ import annotations
import argparse
import os
import sys
import urllib.error
import json
import time
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.pi_agent import Uploader, device_error_message, buffer_reading, flush_buffer
from tools.pi_hardware import PiHardware


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=os.environ.get("SHELFLIFE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--token", default=os.environ.get("SHELFLIFE_TOKEN", ""))
    ap.add_argument("--interval", type=float, default=float(os.environ.get("SHELFLIFE_INTERVAL", "120")))
    ap.add_argument("--humidity", type=float, default=(float(os.environ["SHELFLIFE_MANUAL_HUMIDITY"]) if os.environ.get("SHELFLIFE_MANUAL_HUMIDITY") else None))
    ap.add_argument("--humidity-source", default=os.environ.get("SHELFLIFE_HUMIDITY_SENSOR", ""))
    args = ap.parse_args()
    if not args.token:
        ap.error("SHELFLIFE_TOKEN is required")
    low = os.environ.get("SHELFLIFE_GAS_ADC_AT_152")
    high = os.environ.get("SHELFLIFE_GAS_ADC_AT_193")
    bus = PiHardware(humidity_source=args.humidity_source,
                     gas_adc_low=float(low) if low else None,
                     gas_adc_high=float(high) if high else None)
    uploader = Uploader(args.url, args.token)
    history_path = Path(os.environ.get("SHELFLIFE_HISTORY_PATH", str(Path.home() / ".shelflife-sensor-history.jsonl")))
    while True:
        try:
            sample = bus.read(args.humidity)
        except Exception as exc:
            print(json.dumps({"hardware_error": str(exc), "diagnostics": bus.errors}),
                  file=sys.stderr, flush=True)
            time.sleep(max(5.0, args.interval))
            continue
        row = {key: sample.get(key) for key in ("temperature_c", "pressure_hpa", "humidity_pct", "humidity_source", "mq135_adc", "gas_feature")}
        row["recorded_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        if row.get("temperature_c") is not None and row.get("humidity_pct") is not None and row.get("gas_feature") is not None:
            try:
                old = []
                for line in history_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    try:
                        old.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            except OSError:
                old = []
            old.append({"recorded_at": row["recorded_at"], "temperature_c": row["temperature_c"],
                        "humidity_pct": row["humidity_pct"], "gas": row["gas_feature"]})
            history_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = history_path.with_suffix(history_path.suffix + ".tmp")
            temp_path.write_text("\n".join(json.dumps(item) for item in old[-2000:]) + "\n", encoding="utf-8")
            temp_path.replace(history_path)
        if not any(row.get(key) is not None for key in ("temperature_c", "pressure_hpa", "humidity_pct")):
            print({"skipped": "no live environmental reading", "diagnostics": sample["diagnostics"]}, flush=True)
        else:
            try:
                flush_buffer(uploader)
                print(uploader.send(row), flush=True)
            except urllib.error.HTTPError as exc:
                buffer_reading(row)
                print(device_error_message(exc), file=sys.stderr, flush=True)
            except Exception as exc:
                buffer_reading(row)
                print(json.dumps({"upload_error": device_error_message(exc), "sample": row}),
                      file=sys.stderr, flush=True)
        time.sleep(max(5.0, args.interval))


if __name__ == "__main__":
    main()
