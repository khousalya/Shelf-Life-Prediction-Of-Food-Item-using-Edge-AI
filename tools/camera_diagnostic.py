"""Probe the Raspberry Pi CSI camera stack and optionally capture one image."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=Path("captures") / "pi-camera.jpg")
    ap.add_argument("--capture", action="store_true")
    args = ap.parse_args()
    try:
        from picamera2 import Picamera2
    except ImportError:
        print(json.dumps({"available": False, "error": "picamera2 is not installed"}, indent=2))
        return 2
    try:
        cameras = Picamera2.global_camera_info()
        if not cameras:
            raise RuntimeError("No CSI camera detected")
        result = {"available": True, "cameras": cameras, "captured_at": None, "path": None}
        if args.capture:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            captured = False
            last_error = None
            for attempt in range(2):
                temp = args.output.with_name(f".{args.output.stem}.{time.time_ns()}.tmp.jpg")
                camera = None
                try:
                    camera = Picamera2()
                    camera.configure(camera.create_still_configuration(main={"size": (1280, 960)}))
                    camera.start()
                    camera.capture_file(str(temp))
                    if not temp.is_file() or temp.stat().st_size == 0:
                        raise RuntimeError("camera returned without writing an image")
                    temp.replace(args.output)
                    captured = True
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt == 0:
                        time.sleep(.5)
                finally:
                    if camera is not None:
                        try:
                            camera.stop()
                        except Exception:
                            pass
                    temp.unlink(missing_ok=True)
            if not captured:
                raise RuntimeError(f"CSI camera capture failed after 2 attempts: {last_error}")
            result.update(captured_at=datetime.now(timezone.utc).isoformat(), path=str(args.output.resolve()))
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"available": False, "error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
