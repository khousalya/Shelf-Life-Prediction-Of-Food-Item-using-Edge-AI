"""Optional local banana-variety identification.

The default is deliberately unavailable. A generic produce detector cannot be
treated as a variety classifier, so only a configured local ONNX model with
explicit class metadata is accepted.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class VarietyIdentifier:
    def __init__(self, model_path: str | Path | None = None, confidence_threshold: float = .80):
        self.model_path = Path(model_path) if model_path else None
        self.confidence_threshold = float(confidence_threshold)
        self.session = None
        self.labels: list[str] = []
        self.error: str | None = None
        self._load()

    def _load(self) -> None:
        if not self.model_path:
            self.error = "no local variety model configured"
            return
        try:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"variety model not found: {self.model_path}")
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            metadata = self.session.get_modelmeta().custom_metadata_map or {}
            raw = metadata.get("names")
            if raw is None:
                raise ValueError("variety model metadata must contain class names under 'names'")
            self.labels = self._parse_names(raw)
            if not self.labels or "elakki" not in {x.lower() for x in self.labels}:
                raise ValueError("variety model must explicitly establish an Elakki class")
        except Exception as exc:
            self.error = str(exc)
            self.session = None

    @staticmethod
    def _parse_names(value: Any) -> list[str]:
        if isinstance(value, str):
            value = json.loads(value)
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        if isinstance(value, dict):
            return [str(value[k]).strip() for k in sorted(value, key=lambda x: int(x))]
        raise ValueError("invalid variety class metadata")

    @property
    def available(self) -> bool:
        return self.session is not None

    def identify(self, pixels: np.ndarray) -> dict:
        if not self.available:
            return {"variety": "Unknown", "confidence": None, "status": "not_established",
                    "model": None, "error": self.error}
        image = np.asarray(pixels)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("variety image must be HxWx3 RGB")
        inp = self.session.get_inputs()[0]
        shape = inp.shape
        if len(shape) != 4 or not all(isinstance(x, (int, np.integer)) for x in shape[1:]):
            raise ValueError("variety model must have a fixed 4-D image input")
        from PIL import Image
        if int(shape[1]) == 3:  # NCHW export
            resized = np.asarray(Image.fromarray(image).resize((int(shape[3]), int(shape[2]))), dtype=np.float32)
            tensor = resized.transpose(2, 0, 1)[None, ...] / 255.0
        else:  # NHWC export
            resized = np.asarray(Image.fromarray(image).resize((int(shape[2]), int(shape[1]))), dtype=np.float32)
            tensor = resized[None, ...] / 255.0
        if tuple(int(x) for x in shape) != tensor.shape:
            raise ValueError(f"variety model input shape {tuple(shape)} != {tensor.shape}")
        output = np.asarray(self.session.run(None, {inp.name: tensor})[0]).reshape(-1)
        if output.size != len(self.labels) or not np.isfinite(output).all():
            raise ValueError("variety model output does not match class metadata")
        index = int(output.argmax())
        confidence = float(output[index])
        if confidence < self.confidence_threshold:
            return {"variety": "Unknown", "confidence": confidence, "status": "low_confidence",
                    "model": self.model_path.name}
        return {"variety": self.labels[index], "confidence": confidence, "status": "confirmed",
                "model": self.model_path.name}
