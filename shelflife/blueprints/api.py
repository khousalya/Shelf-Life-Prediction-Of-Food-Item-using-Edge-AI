"""Browser-facing JSON API.

Every response uses the same envelope so the frontend has exactly one shape to
handle::

    {"ok": true,  "data": {...}}
    {"ok": false, "error": {"code": "...", "message": "..."}}
"""

from __future__ import annotations

import os
import json
import uuid
from datetime import timedelta
from typing import Any

from flask import Blueprint, current_app, jsonify, request, url_for
from werkzeug.utils import secure_filename

from .. import services
from ..db import execute, iso_now, parse_ts, utcnow
from ..security import (
    client_key,
    current_user,
    generate_device_token,
    login_required,
    rate_limiter,
)

bp = Blueprint("api", __name__, url_prefix="/api")

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
# Magic bytes checked so a renamed executable cannot be stored as ".jpg".
IMAGE_SIGNATURES = (
    (b"\xff\xd8\xff", "jpeg"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"RIFF", "webp"),
)


def ok(data: Any = None, status: int = 200):
    return jsonify({"ok": True, "data": data if data is not None else {}}), status


def fail(code: str, message: str, status: int = 400, **extra: Any):
    payload: dict[str, Any] = {"code": code, "message": message}
    payload.update(extra)
    return jsonify({"ok": False, "error": payload}), status


def body() -> dict[str, Any]:
    payload = request.get_json(silent=True)
    return payload if isinstance(payload, dict) else {}


def _int_arg(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(request.args.get(name, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(value, high))


# --- read endpoints -----------------------------------------------------------
@bp.get("/v1/dashboard")
@login_required
def dashboard_state():
    user = current_user()
    force = request.args.get("refresh") == "1"
    if force:
        allowed, retry_after = rate_limiter.check(client_key(f"predict:{user['id']}"), 30, 60)
        if not allowed:
            return fail("rate_limited", "Slow down a moment.", 429, retry_after=retry_after)
    return ok(services.dashboard_snapshot(user["id"], force_predict=force))


@bp.get("/v1/readings/latest")
@login_required
def latest_reading():
    user = current_user()
    return ok(services.latest_reading(user["id"]))


@bp.get("/v1/readings/history")
@login_required
def reading_history():
    user = current_user()
    hours = _int_arg("hours", 12, 1, 24 * 30)
    points = _int_arg("points", 48, 4, 300)
    return ok(services.reading_history(user["id"], hours=hours, max_points=points))


@bp.get("/v1/items")
@login_required
def list_items():
    user = current_user()
    status = request.args.get("status", "active")
    if status not in {"active", "consumed", "discarded", "all"}:
        status = "active"
    settings = services.user_settings(user["id"])
    threshold = float(settings["alert_days_before"]) * 24.0
    reading = services.latest_reading(user["id"])
    summaries = []
    for item in services.list_items(user["id"], status):
        prediction = services.refresh_item_prediction(user["id"], item, reading)
        summaries.append(services.summarise_item(user["id"], item, reading, threshold, prediction))
    return ok({"items": summaries, "reading": reading})


@bp.get("/v1/items/<int:item_id>")
@login_required
def item_detail(item_id: int):
    user = current_user()
    item = services.get_item(user["id"], item_id)
    if item is None:
        return fail("not_found", "No such item.", 404)
    settings = services.user_settings(user["id"])
    threshold = float(settings["alert_days_before"]) * 24.0
    reading = services.latest_reading(user["id"])
    prediction = services.refresh_item_prediction(user["id"], item, reading)
    return ok(
        {
            "item": services.summarise_item(user["id"], item, reading, threshold, prediction),
            "history": services.prediction_history(item_id, limit=120),
            "reading": reading,
        }
    )


# --- item mutations -------------------------------------------------------------
def _parse_stored_at(raw: str | None) -> tuple[str | None, str | None]:
    """Return ``(iso_timestamp, error_message)``."""
    if not raw:
        return iso_now(), None
    parsed = parse_ts(raw)
    if parsed is None:
        return None, "stored_at is not a valid date/time."
    if parsed > utcnow() + timedelta(minutes=5):
        return None, "stored_at cannot be in the future."
    if parsed < utcnow() - timedelta(days=365):
        return None, "stored_at cannot be more than a year ago."
    return parsed.replace(microsecond=0).isoformat(), None


@bp.post("/v1/items")
@login_required
def create_item():
    user = current_user()
    payload = body()

    label = (payload.get("label") or "").strip()[:80]
    if not label:
        return fail("invalid_label", "Give the item a name.", 422)

    try:
        food_type_id = int(payload.get("food_type_id"))
    except (TypeError, ValueError):
        return fail("invalid_food_type", "Choose a produce type.", 422)
    if services.food_type_by_id(food_type_id) is None:
        return fail("invalid_food_type", "That produce type does not exist.", 422)
    variety = _validated_banana_variety(payload.get("banana_variety"), food_type_id)
    if variety[1]:
        return fail("invalid_banana_variety", variety[1], 422)

    storage = (payload.get("storage") or "room").strip().lower()
    if storage not in services.STORAGE_LOCATIONS:
        return fail(
            "invalid_storage",
            f"Storage must be one of: {', '.join(services.STORAGE_LOCATIONS)}.",
            422,
        )

    stored_at, error = _parse_stored_at(payload.get("stored_at"))
    if error:
        return fail("invalid_stored_at", error, 422)

    quantity = (payload.get("quantity") or "").strip()[:40] or None
    notes = (payload.get("notes") or "").strip()[:500] or None
    image_path = (payload.get("image_path") or "").strip() or None
    if image_path and not _owned_upload(image_path):
        return fail("invalid_image", "Unknown image reference.", 422)

    item_id = services.create_item(
        user["id"], food_type_id, label, quantity, storage, stored_at, notes, image_path,
        banana_variety=variety[0]
    )
    item = services.get_item(user["id"], item_id)
    settings = services.user_settings(user["id"])
    threshold = float(settings["alert_days_before"]) * 24.0
    reading = services.latest_reading(user["id"])
    prediction = services.run_prediction(user["id"], item, reading)
    return ok(
        {"item": services.summarise_item(user["id"], item, reading, threshold, prediction)},
        201,
    )


@bp.patch("/v1/items/<int:item_id>")
@login_required
def patch_item(item_id: int):
    user = current_user()
    if services.get_item(user["id"], item_id) is None:
        return fail("not_found", "No such item.", 404)

    payload = body()
    fields: dict[str, Any] = {}

    if "label" in payload:
        label = (payload.get("label") or "").strip()[:80]
        if not label:
            return fail("invalid_label", "Give the item a name.", 422)
        fields["label"] = label
    if "food_type_id" in payload:
        try:
            food_type_id = int(payload["food_type_id"])
        except (TypeError, ValueError):
            return fail("invalid_food_type", "Choose a produce type.", 422)
        if services.food_type_by_id(food_type_id) is None:
            return fail("invalid_food_type", "That produce type does not exist.", 422)
        fields["food_type_id"] = food_type_id
        if services.food_type_by_id(food_type_id).get("key", "").casefold() != "banana":
            fields["banana_variety"] = None
    if "banana_variety" in payload:
        food_type_id = fields.get("food_type_id", services.get_item(user["id"], item_id)["food_type_id"])
        variety, variety_error = _validated_banana_variety(payload.get("banana_variety"), food_type_id)
        if variety_error:
            return fail("invalid_banana_variety", variety_error, 422)
        fields["banana_variety"] = variety
    if "storage" in payload:
        storage = (payload.get("storage") or "").strip().lower()
        if storage not in services.STORAGE_LOCATIONS:
            return fail("invalid_storage", "Unknown storage location.", 422)
        fields["storage"] = storage
    if "stored_at" in payload:
        stored_at, error = _parse_stored_at(payload.get("stored_at"))
        if error:
            return fail("invalid_stored_at", error, 422)
        fields["stored_at"] = stored_at
    if "quantity" in payload:
        fields["quantity"] = (payload.get("quantity") or "").strip()[:40] or None
    if "notes" in payload:
        fields["notes"] = (payload.get("notes") or "").strip()[:500] or None
    if "image_path" in payload:
        image_path = (payload.get("image_path") or "").strip() or None
        if image_path and not _owned_upload(image_path):
            return fail("invalid_image", "Unknown image reference.", 422)
        fields["image_path"] = image_path

    if "status" in payload:
        status = (payload.get("status") or "").strip().lower()
        if status not in {"active", "consumed", "discarded"}:
            return fail("invalid_status", "Status must be active, consumed or discarded.", 422)
        services.close_item(user["id"], item_id, status)

    if fields:
        services.update_item(user["id"], item_id, fields)

    item = services.get_item(user["id"], item_id)
    settings = services.user_settings(user["id"])
    threshold = float(settings["alert_days_before"]) * 24.0
    reading = services.latest_reading(user["id"])
    # Anything that changes the item changes its prediction, so recompute now.
    prediction = services.refresh_item_prediction(user["id"], item, reading, force=True)
    return ok({"item": services.summarise_item(user["id"], item, reading, threshold, prediction)})


def _validated_banana_variety(value, food_type_id):
    food = services.food_type_by_id(food_type_id)
    if food is None:
        return None, "Choose a valid produce type."
    value = str(value or "").strip()
    if not value or value.casefold() in {"unknown", "not recorded"}:
        return None, None
    if food.get("key", "").casefold() != "banana":
        return None, "Banana variety can only be set for a banana item."
    if len(value) > 40:
        return None, "Banana variety must be 40 characters or fewer."
    return ("Elakki" if value.casefold() == "elakki" else value), None


@bp.delete("/v1/items/<int:item_id>")
@login_required
def delete_item(item_id: int):
    user = current_user()
    if not services.delete_item(user["id"], item_id):
        return fail("not_found", "No such item.", 404)
    return ok({"deleted": item_id})


@bp.post("/v1/items/<int:item_id>/predict")
@login_required
def predict_item(item_id: int):
    user = current_user()
    allowed, retry_after = rate_limiter.check(client_key(f"predict:{user['id']}"), 60, 60)
    if not allowed:
        return fail("rate_limited", "Too many predictions. Wait a moment.", 429,
                    retry_after=retry_after)

    item = services.get_item(user["id"], item_id)
    if item is None:
        return fail("not_found", "No such item.", 404)

    reading = services.latest_reading(user["id"])
    prediction = services.run_prediction(user["id"], item, reading)
    settings = services.user_settings(user["id"])
    threshold = float(settings["alert_days_before"]) * 24.0
    summary = services.summarise_item(user["id"], item, reading, threshold,
                                      services.latest_prediction(item_id))
    services.evaluate_alerts(user["id"], [summary], threshold)
    return ok({"prediction": prediction, "item": summary})


# --- image upload ---------------------------------------------------------------
def _owned_upload(relative_path: str) -> bool:
    """Confirm the path points inside the upload directory and exists."""
    if "/" in relative_path or "\\" in relative_path or relative_path.startswith("."):
        return False
    return os.path.isfile(os.path.join(current_app.config["UPLOAD_DIR"], relative_path))


def _sniff_image(head: bytes) -> str | None:
    for signature, kind in IMAGE_SIGNATURES:
        if head.startswith(signature):
            if kind == "webp" and head[8:12] != b"WEBP":
                continue
            return kind
    return None


@bp.post("/v1/uploads")
@login_required
def upload_image():
    user = current_user()
    allowed, retry_after = rate_limiter.check(client_key(f"upload:{user['id']}"), 40, 300)
    if not allowed:
        return fail("rate_limited", "Too many uploads. Wait a moment.", 429, retry_after=retry_after)

    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return fail("no_file", "Attach an image file.", 422)

    extension = os.path.splitext(secure_filename(uploaded.filename))[1].lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        return fail(
            "unsupported_type",
            f"Supported image types: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}.",
            415,
        )

    head = uploaded.stream.read(16)
    uploaded.stream.seek(0)
    if _sniff_image(head) is None:
        return fail("unsupported_type", "That file is not a readable JPEG, PNG or WebP.", 415)

    stored_name = f"u{user['id']}_{utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}{extension}"
    destination = os.path.join(current_app.config["UPLOAD_DIR"], stored_name)
    uploaded.save(destination)

    return ok(
        {
            "image_path": stored_name,
            "url": url_for("static", filename=f"uploads/{stored_name}"),
        },
        201,
    )


@bp.post("/v1/edge/predict")
@login_required
def edge_predict():
    """Accept an image and explicit sensor context; inference remains in this process."""
    user = current_user()
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return fail("no_file", "Attach an image in the image field.", 422)
    ext = os.path.splitext(secure_filename(uploaded.filename))[1].lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return fail("unsupported_type", "Use a JPEG, PNG or WebP image.", 415)
    head = uploaded.stream.read(16)
    uploaded.stream.seek(0)
    if _sniff_image(head) is None:
        return fail("unsupported_type", "That file is not a supported image.", 415)
    name = f"edge_u{user['id']}_{utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}{ext}"
    destination = os.path.join(current_app.config["UPLOAD_DIR"], name)
    uploaded.save(destination)
    try:
        import json
        sensor39 = request.form.get("sensor39")
        history = request.form.get("rsl_history")
        sensor39 = json.loads(sensor39) if sensor39 else None
        history = json.loads(history) if history else None
        inference = current_app.extensions["edge_inference"]
        predictor = current_app.extensions["predictors"].rsl
        result = inference.predict(destination, sensor39=sensor39, rsl_history=history, rsl_model=predictor)
    except Exception as exc:
        return fail("inference_failed", str(exc), 422)
    def number(key):
        try:
            value = request.form.get(key)
            return float(value) if value not in (None, "") else None
        except (TypeError, ValueError):
            return None
    identity = result["identity"]
    ripe = result["ripeness"]
    days = result["days_to_ripen"]
    shelf = result["remaining_shelf_life"]
    statuses = [identity["status"], ripe["status"], days["status"], shelf["status"]]
    model_status = ";".join(statuses)
    execute("""INSERT INTO edge_predictions (
        user_id, created_at, captured_at, image_path, detections_json, hardware_status_json,
        shelf_warnings_json, shelf_model, shelf_model_kind, identity, identity_confidence, ripeness,
        ripeness_confidence, days_to_ripen, remaining_shelf_life_days, variety_json, visual_advisory_json,
        temperature_c, pressure_hpa, humidity_pct, humidity_source, mq135_adc,
        gas_feature, model_status, prediction_source
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'windows-manual')""",
        (user["id"], iso_now(), request.form.get("captured_at") or iso_now(), name,
         json.dumps(identity.get("detections") or []), None,
         json.dumps(shelf.get("warnings") or []),
         shelf.get("model"), shelf.get("model_kind"),
         identity.get("identity"), identity.get("confidence"),
         ripe.get("class"), ripe.get("confidence"), days.get("days"), shelf.get("days"),
         json.dumps({"variety": result.get("variety"), "identification": result.get("variety_identification"),
                     "route": result.get("processing_route")}),
         json.dumps(result.get("visual_advisory") or {}),
         number("temperature_c"), number("pressure_hpa"), number("humidity_pct"),
         request.form.get("humidity_source"), int(number("mq135_adc")) if number("mq135_adc") is not None else None,
         number("gas_feature"), model_status))
    result["prediction_id"] = execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
    result["image_url"] = url_for("static", filename=f"uploads/{name}")
    return ok(result, 201)


@bp.get("/v1/edge/history")
@login_required
def edge_history():
    user = current_user()
    limit = _int_arg("limit", 30, 1, 200)
    source = request.args.get("source")
    if source == "raspberry-pi-local":
        rows = execute("SELECT * FROM edge_predictions WHERE user_id = ? AND prediction_source = ? "
                       "AND COALESCE(image_path, '') NOT LIKE 'edge_u%' "
                       "ORDER BY created_at DESC, id DESC LIMIT ?",
                       (user["id"], source, limit)).fetchall()
    else:
        rows = execute("SELECT * FROM edge_predictions WHERE user_id = ? "
                       "ORDER BY created_at DESC, id DESC LIMIT ?",
                       (user["id"], limit)).fetchall()
    predictions = []
    for row in rows:
        record = dict(row)
        for field, target, fallback in (
            ("detections_json", "detections", []),
            ("hardware_status_json", "hardware_status", None),
            ("shelf_warnings_json", "shelf_warnings", []),
            ("variety_json", "variety_info", {}),
            ("visual_advisory_json", "visual_advisory", {}),
        ):
            try:
                record[target] = json.loads(record[field]) if record.get(field) else fallback
            except (TypeError, ValueError):
                record[target] = fallback
        image_name = record.get("image_path")
        upload_dir = os.path.realpath(current_app.config["UPLOAD_DIR"])
        image_file = os.path.realpath(os.path.join(upload_dir, image_name or ""))
        record["image_url"] = (
            url_for("static", filename=f"uploads/{image_name}")
            if image_name and os.path.basename(image_name) == image_name
            and image_file.startswith(upload_dir + os.sep) and os.path.isfile(image_file)
            else None
        )
        predictions.append(record)
    return ok({"predictions": predictions})


@bp.get("/v1/edge/status")
@login_required
def edge_status():
    try:
        execute("SELECT 1").fetchone()
        database = "ok"
    except Exception as exc:
        database = f"error: {exc}"
    user = current_user()
    devices = services.device_list(user["id"])
    devices.sort(key=lambda row: (bool(row.get("online")), row.get("last_seen_at") or ""), reverse=True)
    device = devices[0] if devices else None
    live = execute("SELECT recorded_at, temperature_c, humidity_pct, pressure_hpa, mq135_adc, "
                   "gas_feature, humidity_source, device_id FROM readings "
                   "WHERE user_id = ? AND source = 'live' "
                   "ORDER BY recorded_at DESC, id DESC LIMIT 1", (user["id"],)).fetchone()
    latest_pi = execute("SELECT hardware_status_json, model_status, captured_at, temperature_c, "
                        "pressure_hpa, humidity_pct, humidity_source, mq135_adc, gas_feature "
                        "FROM edge_predictions "
                        "WHERE user_id = ? AND prediction_source = 'raspberry-pi-local' "
                        "AND COALESCE(image_path, '') NOT LIKE 'edge_u%' "
                        "ORDER BY created_at DESC, id DESC LIMIT 1", (user["id"],)).fetchone()
    try:
        hardware = json.loads(latest_pi["hardware_status_json"]) if latest_pi and latest_pi["hardware_status_json"] else None
    except (TypeError, ValueError):
        hardware = None
    live_reading = dict(live) if live else None
    pi_reading = ({"recorded_at": latest_pi["captured_at"],
                   **{key: latest_pi[key] for key in (
                       "temperature_c", "humidity_pct", "pressure_hpa", "humidity_source",
                       "mq135_adc", "gas_feature")}, "source": "raspberry-pi-local"}
                  if latest_pi else None)
    if pi_reading and (not live_reading or (pi_reading["recorded_at"] or "") >=
                       (live_reading["recorded_at"] or "")):
        reading = pi_reading
    else:
        reading = live_reading
    return ok({
        "backend": "ok" if database == "ok" else "degraded",
        "database": database,
        "windows_backend": {"status": "ok" if database == "ok" else "degraded",
                            "database": database},
        "raspberry_pi": {
            "status": ("not_reported" if not device or not device.get("last_seen_at")
                       else "online" if device.get("online") else "offline"),
            "device": ({"id": device["id"], "name": device["name"],
                        "last_seen_at": device.get("last_seen_at"), "online": device.get("online")}
                       if device else None),
            "reading": reading,
            "hardware_status": hardware,
            "model_status": latest_pi["model_status"] if latest_pi else None,
        },
    })


# --- alerts and settings ---------------------------------------------------------
@bp.get("/v1/alerts")
@login_required
def list_alerts():
    user = current_user()
    only_open = request.args.get("open") == "1"
    limit = _int_arg("limit", 50, 1, 200)
    return ok({"alerts": services.list_alerts(user["id"], limit=limit, only_open=only_open)})


@bp.post("/v1/alerts/<int:alert_id>/acknowledge")
@login_required
def acknowledge_alert(alert_id: int):
    user = current_user()
    if not services.acknowledge_alert(user["id"], alert_id):
        return fail("not_found", "No open alert with that id.", 404)
    return ok({"acknowledged": alert_id})


@bp.post("/v1/alerts/acknowledge-all")
@login_required
def acknowledge_all():
    user = current_user()
    return ok({"acknowledged": services.acknowledge_all_alerts(user["id"])})


@bp.get("/v1/settings")
@login_required
def get_settings():
    user = current_user()
    return ok(services.user_settings(user["id"]))


@bp.put("/v1/settings")
@login_required
def update_settings():
    user = current_user()
    payload = body()

    try:
        days = int(payload.get("alert_days_before", 2))
    except (TypeError, ValueError):
        return fail("invalid_threshold", "Reminder threshold must be a whole number of days.", 422)
    if not 1 <= days <= 30:
        return fail("invalid_threshold", "Reminder threshold must be between 1 and 30 days.", 422)

    unit = str(payload.get("temperature_unit", "C")).upper()
    if unit not in {"C", "F"}:
        return fail("invalid_unit", "Temperature unit must be C or F.", 422)

    execute(
        "UPDATE settings SET email_notifications = ?, sms_notifications = ?, "
        "alert_days_before = ?, temperature_unit = ? WHERE user_id = ?",
        (
            1 if payload.get("email_notifications") else 0,
            1 if payload.get("sms_notifications") else 0,
            days,
            unit,
            user["id"],
        ),
    )
    return ok(services.user_settings(user["id"]))


# --- devices ----------------------------------------------------------------------
@bp.get("/v1/devices")
@login_required
def list_devices():
    user = current_user()
    return ok({"devices": services.device_list(user["id"])})


@bp.post("/v1/devices")
@login_required
def create_device():
    user = current_user()
    payload = body()
    name = (payload.get("name") or "").strip()[:60]
    if not name:
        return fail("invalid_name", "Give the device a name.", 422)
    location = (payload.get("location") or "").strip()[:60] or None

    plaintext, token_hash, prefix = generate_device_token()
    cursor = execute(
        "INSERT INTO devices (user_id, name, location, token_hash, token_prefix, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (user["id"], name, location, token_hash, prefix, iso_now()),
    )
    return ok(
        {
            "device": {
                "id": int(cursor.lastrowid),
                "name": name,
                "location": location,
                "token_prefix": prefix,
            },
            # Shown once and never retrievable again: only the hash is stored.
            "token": plaintext,
        },
        201,
    )


@bp.delete("/v1/devices/<int:device_id>")
@login_required
def delete_device(device_id: int):
    user = current_user()
    cursor = execute(
        "DELETE FROM devices WHERE user_id = ? AND id = ?", (user["id"], device_id)
    )
    if not (cursor.rowcount or 0):
        return fail("not_found", "No such device.", 404)
    return ok({"deleted": device_id})


@bp.get("/v1/system")
@login_required
def system_status():
    user = current_user()
    registry = current_app.extensions["predictors"]
    return ok(
        {
            "model": registry.status(),
            "sensor_mode": services.sensor_mode(user["id"]),
            "sensor_source_config": current_app.config["SENSOR_SOURCE"],
            "version": current_app.config["APP_VERSION"],
            "environment": current_app.config["ENV_NAME"],
            "server_time": iso_now(),
        }
    )


@bp.get("/v1/food-types")
@login_required
def list_food_types():
    return ok({"food_types": services.food_types()})
