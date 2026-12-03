"""Unified local inference orchestration for Pi and demonstration uploads."""
from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
from PIL import Image

from .produce_classifier import ProduceClassifier


class _TFLiteRunner:
    def __init__(self, path: Path):
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=str(path), num_threads=2)
        self.interpreter.allocate_tensors()
        self.inputs = self.interpreter.get_input_details()
        self.output = self.interpreter.get_output_details()[0]

    def invoke(self, image, sensor=None):
        for detail in self.inputs:
            shape = detail["shape"]
            value = image if len(shape) == 4 else sensor
            if value is None:
                raise ValueError("TFLite model input is missing")
            value = np.asarray(value, dtype=np.float32)
            if tuple(shape) != tuple(value.shape):
                raise ValueError(f"TFLite input shape {tuple(shape)} != supplied shape {value.shape}")
            self.interpreter.set_tensor(detail["index"], value.astype(detail["dtype"]))
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output["index"])


class EdgeInference:
    def __init__(self, root: str | Path, identity_model: str | Path | None = None):
        self.root = Path(root)
        model_dir = Path(identity_model) if identity_model else self.root / "artifacts/produce_identity"
        identity_path = model_dir if model_dir.suffix.lower() == ".onnx" else model_dir / "best.onnx"
        try:
            from flask import current_app
            threshold = float(current_app.config.get("PRODUCE_CONFIDENCE_THRESHOLD", 0.25))
        except (ImportError, RuntimeError):
            import os
            threshold = float(os.environ.get("PRODUCE_CONFIDENCE_THRESHOLD", "0.25"))
        self.identity = ProduceClassifier(identity_path, confidence_threshold=threshold)
        self._lock = threading.RLock()
        self._banana_classifier = None
        self._days_model = None
        self._banana_classifier_tflite = None
        self._days_model_tflite = None
        self._banana_error = None

    @staticmethod
    def image_arrays(image_path: str | Path):
        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            image255 = np.asarray(rgb.resize((224, 224), Image.Resampling.LANCZOS), dtype=np.float32)[None, ...]
        return image255, image255 / 255.0

    @staticmethod
    def _crop_arrays(image: np.ndarray, bbox: dict):
        height, width = image.shape[:2]
        x1 = max(0, min(width, int(np.floor(bbox["x1"]))))
        y1 = max(0, min(height, int(np.floor(bbox["y1"]))))
        x2 = max(0, min(width, int(np.ceil(bbox["x2"]))))
        y2 = max(0, min(height, int(np.ceil(bbox["y2"]))))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("banana detection has an empty crop")
        crop = Image.fromarray(image[y1:y2, x1:x2].astype(np.uint8), mode="RGB")
        crop = crop.resize((224, 224), Image.Resampling.LANCZOS)
        image255 = np.asarray(crop, dtype=np.float32)[None, ...]
        return image255, image255 / 255.0

    def _load_banana_classifier(self):
        if self._banana_classifier is not None or self._banana_classifier_tflite is not None:
            return
        pi_model = self.root / "artifacts/pi_models/banana_ripeness.tflite"
        keras_model = self.root / "artifacts/banana_ripeness_model2_finetuned_best.keras"
        if pi_model.is_file():
            self._banana_classifier_tflite = _TFLiteRunner(pi_model)
        elif keras_model.is_file():
            import tensorflow as tf
            self._banana_classifier = tf.keras.models.load_model(keras_model, compile=False)
        else:
            raise FileNotFoundError("banana ripeness model artifact is missing")

    def _load_days_model(self):
        if self._days_model is not None or self._days_model_tflite is not None:
            return
        pi_model = self.root / "artifacts/pi_models/banana_days_to_ripe.tflite"
        keras_model = self.root / "artifacts/banana_days_to_ripe_multimodal_portable.keras"
        if pi_model.is_file():
            self._days_model_tflite = _TFLiteRunner(pi_model)
        elif keras_model.is_file():
            import tensorflow as tf
            self._days_model = tf.keras.models.load_model(keras_model, compile=False)
        else:
            raise FileNotFoundError("banana days-to-ripen model artifact is missing")

    def banana_artifact_status(self) -> str:
        pi_dir = self.root / "artifacts/pi_models"
        ripe_tflite = (pi_dir / "banana_ripeness.tflite").is_file()
        ripe_keras = (self.root / "artifacts/banana_ripeness_model2_finetuned_best.keras").is_file()
        days_tflite = (pi_dir / "banana_days_to_ripe.tflite").is_file()
        days_keras = (self.root / "artifacts/banana_days_to_ripe_multimodal_portable.keras").is_file()
        ripe = "tflite" if ripe_tflite else "keras_requires_tensorflow" if ripe_keras else "missing"
        days = "tflite" if days_tflite else "keras_requires_tensorflow" if days_keras else "missing"
        return f"ripeness={ripe}; days_to_ripen={days}"

    def predict(self, image_path: str | Path, *, sensor39=None, rsl_history=None,
                rsl_model=None) -> dict:
        with Image.open(image_path) as im:
            original_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        result = {
            "identity": {"status": "unavailable", "identity": None, "confidence": None,
                         "supported_classes": self.identity.labels, "detections": [],
                         "model": self.identity.model_path.name,
                         "error": getattr(self.identity, "error", None)},
            "ripeness": {"status": "not_applicable", "class": None, "confidence": None},
            "days_to_ripen": {"status": "not_applicable", "days": None},
            "remaining_shelf_life": {"status": "not_run", "days": None,
                "model": None, "validation_scope": "banana training experiment only; generalization to other produce is unvalidated"},
            "inference_location": "raspberry-pi-local",
        }
        if self.identity.available:
            ident = self.identity.predict(original_rgb)
            result["identity"] = {"status": "ok" if ident["identity"] else "no_detection", **ident}
            banana_detections = [d for d in ident["detections"]
                                 if d["class_name"].strip().lower().rstrip("s") == "banana"]
            if banana_detections:
                banana_detection = banana_detections[0]
                banana255, banana01 = self._crop_arrays(original_rgb, banana_detection["bbox"])
                with self._lock:
                    try:
                        self._load_banana_classifier()
                        if self._banana_classifier_tflite is not None:
                            probs = np.asarray(self._banana_classifier_tflite.invoke(banana255)).reshape(-1)
                        else:
                            probs = np.asarray(self._banana_classifier(banana255, training=False)).reshape(-1)
                        classes = ("unripe", "ripe", "overripe", "rotten")
                        if probs.size != 4:
                            raise ValueError(f"banana classifier returned {probs.size} values; expected 4")
                        if not np.isfinite(probs).all():
                            raise ValueError("banana classifier returned non-finite scores")
                        ix = int(probs.argmax())
                        condition = classes[ix]
                        result["ripeness"] = {"status": "ok", "class": condition,
                            "confidence": float(probs[ix]), "classes": list(classes),
                            "detection": banana_detection}
                    except Exception as exc:
                        condition = None
                        result["ripeness"] = {"status": "model_unavailable", "class": None,
                            "confidence": None, "detection": banana_detection, "error": str(exc)}
                        result["days_to_ripen"] = {"status": "not_run", "days": None,
                            "error": "banana ripeness model is unavailable; days-to-ripen requires an unripe banana"}

                    if condition == "unripe":
                        if sensor39 is None:
                            result["days_to_ripen"] = {"status": "missing_sensor39", "days": None,
                                "error": "39-value vector from the original banana preprocessing pipeline is required"}
                        else:
                            vector = np.asarray(sensor39, dtype=np.float32).reshape(-1)
                            if vector.size != 39 or not np.isfinite(vector).all():
                                raise ValueError("sensor39 must contain 39 finite, preprocessed values")
                            try:
                                self._load_days_model()
                                if self._days_model_tflite is not None:
                                    days_output = self._days_model_tflite.invoke(banana01, vector[None, :])
                                else:
                                    days_output = self._days_model(
                                        {"image_input": banana01, "sensor_input": vector[None, :]}, training=False)
                                days = float(np.asarray(days_output).reshape(-1)[0])
                                if not np.isfinite(days):
                                    raise ValueError("days-to-ripen model returned a non-finite value")
                                result["days_to_ripen"] = {"status": "ok", "days": max(0.0, days),
                                    "model": "banana_days_to_ripe_multimodal_portable.keras"}
                            except Exception as exc:
                                result["days_to_ripen"] = {"status": "model_unavailable", "days": None,
                                    "error": str(exc)}
                if rsl_model is not None:
                    if not rsl_model.available:
                        result["remaining_shelf_life"].update(status="model_unavailable", error=rsl_model.load_error)
                    elif rsl_model.image_only:
                        loaded = rsl_model._image_io.load_image(Path(image_path))
                        prediction = rsl_model.predict(loaded, [])
                        result["remaining_shelf_life"].update(status="ok", days=prediction.days,
                            model=rsl_model.version, model_kind="trained-model")
                    elif not rsl_history or len(rsl_history) < 5:
                        result["remaining_shelf_life"].update(status="insufficient_sensor_history",
                            error="fusion export requires at least five readings to build its five-reading rolling features, including temperature, humidity and calibrated training-scale gas")
                    else:
                        from .rsl_model import Reading
                        history = [Reading(float(row["temperature_c"]), float(row["humidity_pct"]),
                            float(row["gas"]), float(row.get("hours_since_previous", 0))) for row in rsl_history]
                        loaded = rsl_model._image_io.load_image(Path(image_path))
                        prediction = rsl_model.predict(loaded, history)
                        result["remaining_shelf_life"].update(status="ok", days=prediction.days,
                            model=rsl_model.version, model_kind="trained-model",
                            warnings=prediction.warnings)
            else:
                result["remaining_shelf_life"].update(status="outside_validation_scope")
        elif self.identity.error:
            result["identity"]["error"] = self.identity.error
        return result

