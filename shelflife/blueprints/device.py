"""Device ingest API used by the Raspberry Pi agent.

Authenticated with a bearer token rather than a session cookie, so it is CSRF
exempt by construction. Endpoints are deliberately small and forgiving about
extra fields: firmware on an edge node is harder to update than the server.
"""

from __future__ import annotations

import os
import json
import uuid
from typing import Any

from flask import Blueprint, current_app, jsonify, request

from .. import services
from datetime import timedelta

from ..db import iso_now, parse_ts, utcnow
from ..security import authenticate_device, client_key, rate_limiter, touch_device
from ..sensors import SensorValidationError, validate_payload
from ..db import query_one

bp = Blueprint("device", __name__, url_prefix="/api/device")

MAX_IMAGE_BYTES = 6 * 1024 * 1024
IMAGE_SIGNATURES = ((b"\xff\xd8\xff", ".jpg"), (b"\x89PNG\r\n\x1a\n", ".png"))


def ok(data: Any = None, status: int = 200):
    return jsonify({"ok": True, "data": data or {}}), status


def fail(code: str, message: str, status: int = 400, **extra: Any):
    payload = {"code": code, "message": message}
    payload.update(extra)
    return jsonify({"ok": False, "error": payload}), status


def _require_device():
    """Return ``(device, error_response)``; exactly one is not None."""
    allowed, retry_after = rate_limiter.check(client_key("device"), 600, 60)
    if not allowed:
        return None, fail("rate_limited", "Too many device requests.", 429,
                          retry_after=retry_after)
    device = authenticate_device()
    if device is None:
        return None, fail(
            "unauthorised",
            "Send a valid device token as 'Authorization: Bearer <token>'.",
            401,
        )
    return device, None


@bp.post("/v1/readings")
def ingest_reading():
    """Store one environment sample from the Pi.

    Body::

        {"temperature_c": 28.7, "humidity_pct": 58.0, "gas_ppm": 185,
         "recorded_at": "2026-08-25T10:30:00Z", "item_id": 7,
         "firmware": "pi-agent 1.1"}

    At least one measurement is required. ``mq135_adc`` is raw ADC and ``gas_feature``
    is a separately calibrated training-scale value. Raw ADC is never treated as ppm.
    """
    device, error = _require_device()
    if error:
        return error

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return fail("invalid_body", "Send a JSON object.", 400)

    try:
        cleaned = validate_payload(payload)
    except SensorValidationError as exc:
        return fail("invalid_reading", str(exc), 422)
    raw_adc = payload.get("mq135_adc")
    if raw_adc not in (None, ""):
        try:
            raw_adc = int(raw_adc)
            if not 0 <= raw_adc <= 255:
                raise ValueError
        except (TypeError, ValueError):
            return fail("invalid_reading", "mq135_adc must be an integer in 0..255.", 422)
    cleaned["mq135_adc"] = raw_adc
    try:
        cleaned["gas_feature"] = _optional_finite(payload.get("gas_feature"), "gas_feature")
    except ValueError as exc:
        return fail("invalid_reading", str(exc), 422)
    cleaned["humidity_source"] = str(payload.get("humidity_source") or "")[:40] or None

    item_id = payload.get("item_id")
    if item_id is not None:
        try:
            item_id = int(item_id)
        except (TypeError, ValueError):
            return fail("invalid_item", "item_id must be an integer.", 422)
        if services.get_item(device["user_id"], item_id) is None:
            return fail("invalid_item", "That item does not belong to this device's owner.", 404)

    reading_id = services.record_live_reading(device["user_id"], device["id"], item_id, cleaned)
    touch_device(device["id"], payload.get("firmware"))

    return ok({"reading_id": reading_id, "recorded_at": cleaned["recorded_at"]}, 201)


@bp.post("/v1/readings/batch")
def ingest_batch():
    """Store several samples at once, for an agent that buffered while offline.

    Valid rows are stored even if some rows are rejected, so one bad sample does
    not cost the device its whole buffer. The response reports both counts.
    """
    device, error = _require_device()
    if error:
        return error

    payload = request.get_json(silent=True)
    rows = payload.get("readings") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return fail("invalid_body", "Send {\"readings\": [...]} with at least one row.", 400)
    if len(rows) > 500:
        return fail("too_many", "Send at most 500 readings per batch.", 413)

    stored, rejected = 0, []
    for index, row in enumerate(rows):
        try:
            row = row if isinstance(row, dict) else {}
            cleaned = validate_payload(row)
            cleaned["mq135_adc"] = _optional_adc(row.get("mq135_adc"))
            cleaned["gas_feature"] = _optional_finite(row.get("gas_feature"), "gas_feature")
            cleaned["humidity_source"] = str(row.get("humidity_source") or "")[:40] or None
        except SensorValidationError as exc:
            rejected.append({"index": index, "reason": str(exc)})
            continue
        except ValueError as exc:
            rejected.append({"index": index, "reason": str(exc)})
            continue
        item_id = row.get("item_id")
        if item_id is not None:
            try:
                item_id = int(item_id)
            except (TypeError, ValueError):
                rejected.append({"index": index, "reason": "item_id must be an integer"})
                continue
            if services.get_item(device["user_id"], item_id) is None:
                rejected.append({"index": index, "reason": "item does not belong to this device owner"})
                continue
        services.record_live_reading(device["user_id"], device["id"], item_id, cleaned)
        stored += 1

    if stored:
        touch_device(device["id"], (payload or {}).get("firmware"))
    return ok({"stored": stored, "rejected": rejected}, 201 if stored else 422)


def _optional_adc(value):
    if value in (None, ""):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        raise ValueError("mq135_adc must be an integer in 0..255")
    if not 0 <= result <= 255:
        raise ValueError("mq135_adc must be an integer in 0..255")
    return result


def _optional_finite(value, name):
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite number")
    import math
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@bp.post("/v1/edge/predictions")
def ingest_edge_prediction():
    """Persist a prediction produced on the authenticated Raspberry Pi itself."""
    device, error = _require_device()
    if error:
        return error
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), dict):
        return fail("invalid_body", "Send a JSON object with a result object.", 400)
    result = payload["result"]
    identity = result.get("identity") or {}
    ripeness = result.get("ripeness") or {}
    days = result.get("days_to_ripen") or {}
    shelf = result.get("remaining_shelf_life") or {}
    sensor = payload.get("sensors") or {}
    hardware = payload.get("hardware_status")
    if not isinstance(hardware, dict):
        hardware = None
    if not isinstance(identity, dict) or not isinstance(ripeness, dict):
        return fail("invalid_result", "Model outputs must be JSON objects.", 422)
    image_reference = payload.get("image_reference")
    if image_reference:
        image_reference = str(image_reference)
        upload_dir = os.path.realpath(current_app.config["UPLOAD_DIR"])
        resolved = os.path.realpath(os.path.join(upload_dir, image_reference))
        if (os.path.basename(image_reference) != image_reference or
                not resolved.startswith(upload_dir + os.sep) or
                not os.path.isfile(resolved) or
                not image_reference.startswith(f"dev{device['id']}_")):
            return fail("invalid_image_reference", "Prediction image must reference this device's uploaded capture.", 422)
    created = iso_now()
    from ..db import execute
    cursor = execute("""INSERT INTO edge_predictions (
        user_id, created_at, captured_at, image_path, detections_json, hardware_status_json,
        shelf_warnings_json, shelf_model, shelf_model_kind, identity, identity_confidence, ripeness,
        ripeness_confidence, days_to_ripen, remaining_shelf_life_days, variety_json, visual_advisory_json,
        temperature_c, pressure_hpa, humidity_pct, humidity_source, mq135_adc,
        gas_feature, model_status, prediction_source
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'raspberry-pi-local')""",
        (device["user_id"], created, str(payload.get("captured_at") or "") or None,
         str(image_reference or "")[:255] or None,
         json.dumps(identity.get("detections") or []),
         json.dumps(hardware) if hardware is not None else None,
         json.dumps(shelf.get("warnings") or []),
         shelf.get("model"), shelf.get("model_kind"),
         identity.get("identity"), identity.get("confidence"), ripeness.get("class"),
         ripeness.get("confidence"), days.get("days"), shelf.get("days"),
         json.dumps({"variety": result.get("variety"), "identification": result.get("variety_identification"),
                     "route": result.get("processing_route"),
                     "validation_scope": result.get("variety_validation_scope")}),
         json.dumps(result.get("visual_advisory") or {}),
         sensor.get("temperature_c"), sensor.get("pressure_hpa"), sensor.get("humidity_pct"),
         sensor.get("humidity_source"), sensor.get("mq135_adc"), sensor.get("gas_feature"),
         ";".join(str((result.get(k) or {}).get("status", "unknown"))
                  for k in ("identity", "ripeness", "days_to_ripen", "remaining_shelf_life"))))
    touch_device(device["id"], payload.get("firmware"))
    return ok({"prediction_id": int(cursor.lastrowid), "created_at": created}, 201)


@bp.post("/v1/captures")
def upload_capture():
    """Accept a camera frame from the device and attach it to an item."""
    device, error = _require_device()
    if error:
        return error

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return fail("no_file", "Attach the frame as multipart field 'image'.", 422)

    head = uploaded.stream.read(16)
    uploaded.stream.seek(0)
    extension = next((ext for sig, ext in IMAGE_SIGNATURES if head.startswith(sig)), None)
    if extension is None:
        return fail("unsupported_type", "Capture must be a JPEG or PNG.", 415)

    stored_name = f"dev{device['id']}_{iso_now().replace(':', '').replace('-', '')}_{uuid.uuid4().hex[:6]}{extension}"
    destination = os.path.join(current_app.config["UPLOAD_DIR"], stored_name)
    uploaded.save(destination)

    if os.path.getsize(destination) > MAX_IMAGE_BYTES:
        os.remove(destination)
        return fail("payload_too_large", "Capture exceeds the size limit.", 413)

    # When the frame was taken. The trained model pairs a photo with the readings around
    # it, so an agent that uploads a buffered frame late should say when it was captured.
    captured_at = None
    raw_captured = (request.form.get("captured_at") or "").strip()
    if raw_captured:
        parsed = parse_ts(raw_captured)
        if parsed is None:
            os.remove(destination)
            return fail("invalid_captured_at", "captured_at is not a valid timestamp.", 422)
        if parsed > utcnow() + timedelta(minutes=5):
            os.remove(destination)
            return fail("invalid_captured_at", "captured_at is in the future.", 422)
        captured_at = parsed.replace(microsecond=0).isoformat()

    item_id = request.form.get("item_id")
    attached_to = None
    if item_id:
        try:
            item_id = int(item_id)
        except ValueError:
            os.remove(destination)
            return fail("invalid_item", "item_id must be an integer.", 422)
        if services.get_item(device["user_id"], item_id) is None:
            os.remove(destination)
            return fail("invalid_item", "That item does not belong to this device's owner.", 404)
        services.update_item(
            device["user_id"], item_id,
            {"image_path": stored_name, "image_captured_at": captured_at,
             "device_id": device["id"]},
        )
        attached_to = item_id

    touch_device(device["id"])
    return ok({"image_path": stored_name, "attached_to_item": attached_to,
               "captured_at": captured_at}, 201)


@bp.get("/v1/config")
def device_heartbeat():
    """Let the agent confirm its token and learn the expected reporting cadence."""
    device, error = _require_device()
    if error:
        return error
    touch_device(device["id"], request.args.get("firmware"))
    return ok(
        {
            "device": {"id": device["id"], "name": device["name"], "location": device["location"]},
            # The trained model was fitted on readings 2 minutes apart.
            "report_interval_seconds": current_app.config["DEVICE_REPORT_INTERVAL_SECONDS"],
            "online_window_seconds": current_app.config["DEVICE_ONLINE_SECONDS"],
            "server_time": iso_now(),
            "server_version": current_app.config["APP_VERSION"],
        }
    )


@bp.get("/v1/items/<int:item_id>")
def device_item_metadata(item_id: int):
    """Return only the selected item's explicit variety routing metadata."""
    device, error = _require_device()
    if error:
        return error
    item = services.get_item(device["user_id"], item_id)
    if item is None:
        return fail("not_found", "No such item for this device owner.", 404)
    return ok({"id": item_id, "food_key": item["food_key"],
               "banana_variety": item.get("banana_variety")})
