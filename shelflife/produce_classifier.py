"""YOLO ONNX produce detector for local Raspberry Pi inference."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


INPUT_SIZE = 640
DEFAULT_CONFIDENCE_THRESHOLD = 0.25


def parse_class_names(value: Any) -> list[str]:
    """Parse Ultralytics names metadata (JSON or Python literal) without eval()."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError) as exc:
                raise ValueError("ONNX metadata 'names' is neither JSON nor a Python literal") from exc
    if isinstance(value, list):
        items = list(enumerate(value))
    elif isinstance(value, dict):
        try:
            items = sorted(value.items(), key=lambda pair: int(pair[0]))
        except (TypeError, ValueError) as exc:
            raise ValueError("ONNX class-name mapping keys must be integer class IDs") from exc
        ids = [int(key) for key, _ in items]
        if ids != list(range(len(ids))):
            raise ValueError("ONNX class IDs must be contiguous starting at zero")
    else:
        raise ValueError("ONNX metadata 'names' must be a list or class-ID mapping")
    names = [name.strip() if isinstance(name, str) else "" for _, name in items]
    if not names or any(not name for name in names):
        raise ValueError("ONNX metadata contains no valid class names")
    return names


def letterbox_rgb(image: np.ndarray, size: int = INPUT_SIZE) -> tuple[np.ndarray, float, float, float]:
    """Letterbox RGB pixels to square, pad with 114, return NCHW float32 [0,1]."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.shape[0] or not rgb.shape[1]:
        raise ValueError("image must be a non-empty HxWx3 RGB array")
    if not np.isfinite(rgb).all():
        raise ValueError("image contains non-finite pixel values")
    rgb = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)
    height, width = rgb.shape[:2]
    ratio = min(size / width, size / height)
    new_width, new_height = int(round(width * ratio)), int(round(height * ratio))
    resized = np.asarray(Image.fromarray(rgb, mode="RGB").resize(
        (new_width, new_height), Image.Resampling.BILINEAR
    ))
    pad_x, pad_y = size - new_width, size - new_height
    left, top = int(round(pad_x / 2 - 0.1)), int(round(pad_y / 2 - 0.1))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_height, left:left + new_width] = resized
    nchw = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...] / np.float32(255.0)
    # Ultralytics scale_boxes removes the half-padding before integer border rounding.
    return nchw, ratio, pad_x / 2.0, pad_y / 2.0


class ProduceClassifier:
    """Run the exported YOLO11m NMS ONNX graph and retain all above-threshold boxes.

    ``labels_path`` is accepted for source compatibility with the former TFLite
    classifier constructor, but labels are sourced exclusively from ONNX metadata.
    """

    def __init__(self, model_path: str | Path, labels_path: str | Path | None = None,
                 confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD):
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path) if labels_path is not None else None
        self.confidence_threshold = float(confidence_threshold)
        self.session = None
        self.interpreter = None  # compatibility for callers checking old attribute
        self.labels: list[str] = []
        self.error: str | None = None
        self.input_name: str | None = None
        self.output_name: str | None = None
        self._load()

    def _load(self) -> None:
        try:
            if not 0.0 <= self.confidence_threshold <= 1.0:
                raise ValueError("confidence threshold must be between 0 and 1")
            if not self.model_path.is_file():
                raise FileNotFoundError(f"trained produce identity ONNX model not found: {self.model_path}")
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
            inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
            if len(inputs) != 1 or tuple(inputs[0].shape) != (1, 3, INPUT_SIZE, INPUT_SIZE):
                raise ValueError("produce detector must accept ONNX input [1,3,640,640]")
            if len(outputs) != 1 or tuple(outputs[0].shape) != (1, 300, 6):
                raise ValueError("produce detector must return NMS output [1,300,6]")
            metadata = self.session.get_modelmeta().custom_metadata_map or {}
            if "names" not in metadata:
                raise ValueError("ONNX model metadata does not contain class names under 'names'")
            self.labels = parse_class_names(metadata["names"])
            self.input_name = inputs[0].name
            self.output_name = outputs[0].name
            self.interpreter = self.session
        except Exception as exc:
            self.error = str(exc)
            self.session = None
            self.interpreter = None

    @property
    def available(self) -> bool:
        return self.session is not None

    def predict(self, pixels: np.ndarray) -> dict:
        if not self.available:
            raise RuntimeError(self.error or "produce identity model unavailable")
        image = np.asarray(pixels)
        if image.ndim == 4 and image.shape[0] == 1:
            image = image[0]
        tensor, scale, pad_x, pad_y = letterbox_rgb(image)
        raw = np.asarray(self.session.run([self.output_name], {self.input_name: tensor})[0])
        if raw.shape != (1, 300, 6):
            raise ValueError(f"YOLO output has shape {raw.shape}, expected (1,300,6)")
        height, width = image.shape[:2]
        detections = []
        for row in raw[0]:
            x1, y1, x2, y2, confidence, class_id_value = map(float, row)
            class_id = int(class_id_value)
            if confidence < self.confidence_threshold:
                continue
            if not (0 <= class_id < len(self.labels)):
                continue
            # Ultralytics nms=True exports xyxy pixel coordinates in the 640 input frame.
            x1 = float(np.clip((x1 - pad_x) / scale, 0, width))
            y1 = float(np.clip((y1 - pad_y) / scale, 0, height))
            x2 = float(np.clip((x2 - pad_x) / scale, 0, width))
            y2 = float(np.clip((y2 - pad_y) / scale, 0, height))
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append({
                "class_id": class_id,
                "class_name": self.labels[class_id],
                "confidence": confidence,
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            })
        detections.sort(key=lambda item: item["confidence"], reverse=True)
        top = detections[0] if detections else None
        # Keep the existing top-level identity/confidence fields for API compatibility.
        return {
            "identity": top["class_name"] if top else None,
            "confidence": top["confidence"] if top else None,
            "supported_classes": self.labels,
            "detections": detections,
            "model": self.model_path.name,
        }
