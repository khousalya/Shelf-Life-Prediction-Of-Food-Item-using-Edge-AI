"""Capture or select a Pi-side image, run models locally, and sync records."""
from __future__ import annotations
import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.pi_agent import Uploader, capture_frame, default_capture_command, upload_capture
from tools.pi_hardware import PiHardware
from shelflife.edge_inference import EdgeInference
from shelflife.rsl_model import RSLModel


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, help="Use this image if camera is absent")
    ap.add_argument("--item-id", type=str, default=os.environ.get("SHELFLIFE_ITEM_ID", ""))
    ap.add_argument("--humidity", type=float, help="Manual demo humidity in percent RH")
    ap.add_argument("--sensor39", type=Path, help="JSON file with original preprocessed 39-value input")
    ap.add_argument("--rsl-history", type=Path, help="JSON array of calibrated training-scale fusion history")
    ap.add_argument("--url", default=os.environ.get("SHELFLIFE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--token", default=os.environ.get("SHELFLIFE_TOKEN", ""))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    capture_cmd = default_capture_command()
    image = capture_frame(capture_cmd) if capture_cmd else None
    captured_from_camera = image is not None
    if image is None:
        image = args.image
    if image is None or not image.is_file():
        ap.error("CSI camera unavailable; pass --image with a fallback photo stored on the Pi")
    captured_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    gas_low, gas_high = os.environ.get("SHELFLIFE_GAS_ADC_AT_152"), os.environ.get("SHELFLIFE_GAS_ADC_AT_193")
    sensor = PiHardware(humidity_source=os.environ.get("SHELFLIFE_HUMIDITY_SENSOR", ""),
        gas_adc_low=float(gas_low) if gas_low else None,
        gas_adc_high=float(gas_high) if gas_high else None).read(args.humidity)
    bundle = os.environ.get("RSL_BUNDLE_DIR", str(ROOT / "ml/rsl_multimodal"))
    model_file = os.environ.get("RSL_MODEL_FILE", "models/fusion_blocked_full_float16.tflite")
    rsl = RSLModel(bundle, model_file)
    identity_model = os.environ.get("PRODUCE_IDENTITY_MODEL_DIR")
    edge = EdgeInference(ROOT, identity_model or None)
    sensor39 = json.loads(args.sensor39.read_text()) if args.sensor39 else None
    history = json.loads(args.rsl_history.read_text()) if args.rsl_history else None
    if history is None:
        history_path = Path(os.environ.get("SHELFLIFE_HISTORY_PATH", str(Path.home() / ".shelflife-sensor-history.jsonl")))
        if history_path.is_file():
            rows = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            history = []
            previous = None
            for row in rows:
                stamp = datetime.fromisoformat(row["recorded_at"].replace("Z", "+00:00"))
                gap = max(0.0, (stamp - previous).total_seconds() / 3600) if previous else 0.0
                history.append({"temperature_c": row["temperature_c"], "humidity_pct": row["humidity_pct"],
                                "gas": row["gas"], "hours_since_previous": gap})
                previous = stamp
    result = edge.predict(image, sensor39=sensor39, rsl_history=history, rsl_model=rsl)
    hardware_status = {
        "camera_capture": "captured" if captured_from_camera else "fallback_image",
        "sensors": sensor.get("hardware"),
        "diagnostics": sensor.get("diagnostics", []),
    }
    payload = {"result": result, "sensors": sensor,
               "hardware_status": hardware_status,
               "image_reference": image.name, "captured_at": captured_at,
               "firmware": "pi-edge-agent/1.0"}
    print(json.dumps({"sensors": sensor, "result": result}, indent=2))
    if args.dry_run:
        return 0
    if not args.token:
        ap.error("set SHELFLIFE_TOKEN or pass --token to sync results")
    uploader = Uploader(args.url, args.token)
    recorded = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    reading = {"recorded_at": recorded, "temperature_c": sensor.get("temperature_c"),
        "pressure_hpa": sensor.get("pressure_hpa"), "humidity_pct": sensor.get("humidity_pct"),
        "humidity_source": sensor.get("humidity_source"), "mq135_adc": sensor.get("mq135_adc")}
    if args.item_id:
        reading["item_id"] = int(args.item_id)
    if any(v is not None for k, v in reading.items() if k not in {"recorded_at", "item_id", "humidity_source", "mq135_adc"}):
        uploader.send(reading)
    uploaded_image = upload_capture(uploader, image, args.item_id, captured_at)
    payload["image_reference"] = uploaded_image.get("data", {}).get("image_path", image.name)
    request = urllib.request.Request(args.url.rstrip("/") + "/api/device/v1/edge/predictions",
        data=json.dumps(payload).encode(), headers={"Content-Type":"application/json",
        "Authorization":f"Bearer {args.token}", "User-Agent":"pi-edge-agent/1.0"}, method="POST")
    with urllib.request.urlopen(request, timeout=20) as response:
        print(response.read().decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
