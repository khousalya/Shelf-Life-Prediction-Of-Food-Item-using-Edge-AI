"""Capture or select a Pi-side image, run models locally, and sync records."""
from __future__ import annotations
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
import urllib.request
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.pi_agent import (
    Uploader, capture_frame, default_capture_command, device_error_message,
    upload_capture,
)
from tools.pi_hardware import PiHardware
from shelflife.edge_inference import EdgeInference
from shelflife.rsl_model import RSLModel


def select_image(explicit_image: Path | None, capture_command: str | None,
                 fallback_image: Path | None = None) -> tuple[Path, str]:
    """Select one source image, in explicit/camera/configured-fallback order."""
    def is_readable(path: Path) -> bool:
        try:
            with Image.open(path) as candidate:
                candidate.verify()
            return True
        except (OSError, ValueError):
            return False

    if explicit_image is not None:
        if explicit_image.is_file():
            if not is_readable(explicit_image):
                raise FileNotFoundError(f"--image is not a readable image: {explicit_image}")
            return explicit_image, "explicit_image"
        raise FileNotFoundError(f"--image was supplied but is not a file: {explicit_image}")

    if capture_command:
        image = capture_frame(capture_command)
        if image is not None and image.is_file() and is_readable(image):
            return image, "captured"
        if image is not None:
            image.unlink(missing_ok=True)

    if fallback_image is not None:
        if fallback_image.is_file():
            if not is_readable(fallback_image):
                raise FileNotFoundError(f"configured SHELFLIFE_FALLBACK_IMAGE is not a readable image: {fallback_image}")
            return fallback_image, "fallback_image"
        raise FileNotFoundError(
            f"configured SHELFLIFE_FALLBACK_IMAGE is not a file: {fallback_image}"
        )
    raise FileNotFoundError(
        "CSI camera capture failed and no valid fallback image is configured; "
        "pass --image <path> or set SHELFLIFE_FALLBACK_IMAGE"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, help="Use this exact image and skip camera capture")
    ap.add_argument("--item-id", type=str, default=os.environ.get("SHELFLIFE_ITEM_ID", ""))
    ap.add_argument("--humidity", type=float, help="Manual demo humidity in percent RH")
    ap.add_argument("--sensor39", type=Path, help="JSON file with original preprocessed 39-value input")
    ap.add_argument("--rsl-history", type=Path, help="JSON array of calibrated training-scale fusion history")
    ap.add_argument("--url", default=os.environ.get("SHELFLIFE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--token", default=os.environ.get("SHELFLIFE_TOKEN", ""))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    capture_cmd = os.environ.get("SHELFLIFE_CAPTURE_COMMAND") or default_capture_command()
    configured_fallback = os.environ.get("SHELFLIFE_FALLBACK_IMAGE")
    try:
        image, image_source = select_image(
            args.image, capture_cmd,
            Path(configured_fallback).expanduser() if configured_fallback else None,
        )
    except FileNotFoundError as exc:
        ap.error(str(exc))
    image_selected_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    gas_low, gas_high = os.environ.get("SHELFLIFE_GAS_ADC_AT_152"), os.environ.get("SHELFLIFE_GAS_ADC_AT_193")
    try:
        sensor = PiHardware(humidity_source=os.environ.get("SHELFLIFE_HUMIDITY_SENSOR", ""),
            gas_adc_low=float(gas_low) if gas_low else None,
            gas_adc_high=float(gas_high) if gas_high else None).read(args.humidity)
    except Exception as exc:
        ap.error(f"hardware read failed: {exc}")
    bundle = os.environ.get("RSL_BUNDLE_DIR", str(ROOT / "ml/rsl_multimodal"))
    model_file = os.environ.get("RSL_MODEL_FILE", "models/fusion_blocked_full_float16.tflite")
    rsl = RSLModel(bundle, model_file)
    identity_model = os.environ.get("PRODUCE_IDENTITY_MODEL_DIR")
    variety_model = os.environ.get("BANANA_VARIETY_MODEL_FILE")
    variety_threshold = float(os.environ.get("BANANA_VARIETY_CONFIDENCE_THRESHOLD", "0.80"))
    if variety_model:
        edge = EdgeInference(ROOT, identity_model or None, variety_model, variety_threshold)
    else:
        edge = EdgeInference(ROOT, identity_model or None)
    sensor39 = json.loads(args.sensor39.read_text()) if args.sensor39 else None
    history = json.loads(args.rsl_history.read_text()) if args.rsl_history else None
    if history is None:
        history_path = Path(os.environ.get("SHELFLIFE_HISTORY_PATH", str(Path.home() / ".shelflife-sensor-history.jsonl")))
        if history_path.is_file():
            rows = []
            for line in history_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    print("Ignoring an incomplete sensor-history row", file=sys.stderr)
            history = []
            previous = None
            parsed_rows = []
            selected_time = datetime.now(timezone.utc)
            max_age = float(os.environ.get("SHELFLIFE_RSL_MAX_READING_AGE_SECONDS", "600"))
            for row in rows:
                try:
                    stamp = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
                    if stamp.tzinfo is None:
                        stamp = stamp.replace(tzinfo=timezone.utc)
                    temperature = float(row["temperature_c"])
                    humidity = float(row["humidity_pct"])
                    gas = float(row["gas"])
                except (KeyError, TypeError, ValueError):
                    continue
                age = (selected_time - stamp).total_seconds()
                if (not all(math.isfinite(value) for value in (temperature, humidity, gas))
                        or gas < 0 or age < 0 or age > max_age):
                    continue
                parsed_rows.append((stamp, temperature, humidity, gas))
            spacing_seconds = float(os.environ.get("RSL_MIN_READING_SPACING_SECONDS", "90"))
            for stamp, temperature, humidity, gas in sorted(parsed_rows, key=lambda row: row[0]):
                if previous is not None and (stamp - previous).total_seconds() < spacing_seconds:
                    continue
                gap = (stamp - previous).total_seconds() / 3600 if previous else 0.0
                history.append({"temperature_c": temperature, "humidity_pct": humidity,
                                "gas": gas, "hours_since_previous": gap})
                previous = stamp
    uploader = None
    banana_variety = None
    if not args.dry_run and args.item_id:
        if not args.token:
            ap.error("set SHELFLIFE_TOKEN or pass --token to load item metadata and sync results")
        uploader = Uploader(args.url, args.token)
        try:
            metadata = uploader.get_item_metadata(args.item_id).get("data", {})
            banana_variety = metadata.get("banana_variety")
        except Exception as exc:
            ap.error(f"could not load item metadata: {device_error_message(exc)}")
    result = edge.predict(image, sensor39=sensor39, rsl_history=history, rsl_model=rsl,
                          banana_variety=banana_variety)
    hardware_status = {
        "camera_capture": image_source,
        "sensors": sensor.get("hardware"),
        "diagnostics": sensor.get("diagnostics", []),
    }
    payload = {"result": result, "sensors": sensor,
               "hardware_status": hardware_status,
               "image_reference": image.name,
               "image_selected_at": image_selected_at,
               "captured_at": image_selected_at if image_source == "captured" else None,
               "firmware": "pi-edge-agent/1.0"}
    print(json.dumps({"sensors": sensor, "result": result}, indent=2))
    if args.dry_run:
        return 0
    if not args.token:
        ap.error("set SHELFLIFE_TOKEN or pass --token to sync results")
    uploader = uploader or Uploader(args.url, args.token)
    recorded = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    reading = {"recorded_at": recorded, "temperature_c": sensor.get("temperature_c"),
        "pressure_hpa": sensor.get("pressure_hpa"), "humidity_pct": sensor.get("humidity_pct"),
        "humidity_source": sensor.get("humidity_source"), "mq135_adc": sensor.get("mq135_adc"),
        "gas_feature": sensor.get("gas_feature")}
    if args.item_id:
        reading["item_id"] = int(args.item_id)
    if any(v is not None for k, v in reading.items() if k not in {"recorded_at", "item_id", "humidity_source", "mq135_adc"}):
        try:
            uploader.send(reading)
        except Exception as exc:
            ap.error(device_error_message(exc))
    try:
        uploaded_image = upload_capture(uploader, image, args.item_id,
                                        image_selected_at if image_source == "captured" else None)
    except Exception as exc:
        ap.error(device_error_message(exc))
    payload["image_reference"] = uploaded_image.get("data", {}).get("image_path", image.name)
    request = urllib.request.Request(args.url.rstrip("/") + "/api/device/v1/edge/predictions",
        data=json.dumps(payload).encode(), headers={"Content-Type":"application/json",
        "Authorization":f"Bearer {args.token}", "User-Agent":"pi-edge-agent/1.0"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            print(response.read().decode())
    except Exception as exc:
        ap.error(device_error_message(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
