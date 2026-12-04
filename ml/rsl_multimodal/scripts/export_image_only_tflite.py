"""Export and evaluate the existing single image-only RSL model as float16 TFLite.

No model training or weight modification happens here. Run on a TensorFlow-capable
development machine, with the blocked dataset images present:

    python scripts/export_image_only_tflite.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import common as C
from image_io import decoder, load_image

KERAS_MODEL = C.MODELS / "image_model_blocked_full.keras"
DEFAULT_OUTPUT = C.MODELS / "image_model_blocked_full_float16.tflite"


def _shape_tuple(shape):
    """Normalize Keras/TFLite-like shape objects to tuples, without importing TF."""
    if hasattr(shape, "as_list"):
        shape = shape.as_list()
    return tuple(None if dim is None else int(dim) for dim in shape)


def validate_image_model_contract(model) -> tuple[tuple, tuple]:
    """Ensure the supplied Keras artifact is the expected image -> scalar model."""
    if isinstance(model.input_shape, list) or isinstance(model.output_shape, list):
        raise ValueError("image-only model must have one input and one output tensor")
    input_shape = _shape_tuple(model.input_shape)
    output_shape = _shape_tuple(model.output_shape)
    if input_shape != (None, 224, 224, 3):
        raise ValueError(f"expected Keras input (None, 224, 224, 3), got {input_shape}")
    if len(output_shape) != 2 or output_shape[0] is not None or output_shape[1] != 1:
        raise ValueError(f"expected one scalar output per image, got {output_shape}")
    return input_shape, output_shape


def _metrics(y_true: np.ndarray, prediction: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype="float64").reshape(-1)
    prediction = np.asarray(prediction, dtype="float64").reshape(-1)
    if y_true.shape != prediction.shape or not y_true.size:
        raise ValueError("target and prediction arrays must be non-empty and have equal length")
    error = prediction - y_true
    ss_tot = float(np.square(y_true - y_true.mean()).sum())
    return {
        "MAE_days": float(np.abs(error).mean()),
        "R2": float(1.0 - np.square(error).sum() / ss_tot) if ss_tot else float("nan"),
        "n": int(y_true.size),
    }


def _predict_one(interpreter, image: np.ndarray) -> float:
    inputs = interpreter.get_input_details()
    if len(inputs) != 1 or len(inputs[0]["shape"]) != 4:
        raise ValueError("export must have exactly one rank-4 image input (no sensor input)")
    detail = inputs[0]
    expected = tuple(int(x) for x in detail["shape"])
    if expected != (1, 224, 224, 3):
        raise ValueError(f"expected TFLite input (1, 224, 224, 3), got {expected}")
    value = np.asarray(image, dtype="float32")
    if value.shape == (224, 224, 3):
        value = value[None, ...]
    if value.shape != expected:
        raise ValueError(f"image tensor has shape {value.shape}, expected {expected}")
    interpreter.set_tensor(detail["index"], value.astype(detail["dtype"]))
    interpreter.invoke()
    out = interpreter.get_output_details()[0]
    pred = np.asarray(interpreter.get_tensor(out["index"]), dtype="float32")
    if pred.size != 1:
        raise ValueError(f"expected one scalar prediction, got output shape {pred.shape}")
    return float(pred.reshape(-1)[0])


def export_and_evaluate(output: Path) -> dict:
    """Convert existing Keras weights and compare Keras/TFLite on blocked test images."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required on the export machine; it is not installed on the Pi."
        ) from exc

    if not KERAS_MODEL.is_file():
        raise FileNotFoundError(f"existing trained model not found: {KERAS_MODEL}")
    df = C.load_master()
    test = df.loc[df["split_blocked"] == "test"].reset_index(drop=True)
    if test.empty:
        raise ValueError("blocked held-out test split is empty")
    missing = [name for name in test["image_file"] if not (C.IMAGE_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} blocked test images are missing under {C.IMAGE_DIR}; "
            f"first missing: {missing[0]}"
        )
    decoder_name, exact, _decode = decoder()
    if not exact:
        raise RuntimeError(
            "Exact JPEG decoding is required for a comparable evaluation; install "
            "simplejpeg or run with TensorFlow available."
        )

    model = tf.keras.models.load_model(KERAS_MODEL, compile=False)
    keras_input_shape, keras_output_shape = validate_image_model_contract(model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    model_content = converter.convert()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(model_content)

    interpreter = tf.lite.Interpreter(model_content=model_content)
    for detail in interpreter.get_input_details():
        shape = detail["shape"].copy()
        shape[0] = 1
        interpreter.resize_tensor_input(detail["index"], shape, strict=False)
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(inputs[0]["shape"]) != 4 or len(outputs) != 1:
        raise ValueError("converted model does not have the expected image-only signature")
    tflite_input_shape = tuple(int(x) for x in inputs[0]["shape"])
    tflite_output_shape = tuple(int(x) for x in outputs[0]["shape"])
    if tflite_input_shape != (1, 224, 224, 3) or int(np.prod(tflite_output_shape)) != 1:
        raise ValueError(
            f"unexpected TFLite signature: {tflite_input_shape} -> {tflite_output_shape}"
        )

    y_true = test[C.TARGET].to_numpy(dtype="float64")
    keras_predictions = np.empty(len(test), dtype="float64")
    tflite_predictions = np.empty(len(test), dtype="float64")
    for i, filename in enumerate(test["image_file"]):
        image = load_image(C.IMAGE_DIR / filename).pixels
        keras_out = model(image, training=False)
        if hasattr(keras_out, "numpy"):
            keras_out = keras_out.numpy()
        keras_predictions[i] = float(np.asarray(keras_out).reshape(-1)[0])
        tflite_predictions[i] = _predict_one(interpreter, image)

    diff = np.abs(keras_predictions - tflite_predictions)
    report = {
        "model": KERAS_MODEL.name,
        "export": output.name,
        "split": "blocked",
        "target": "RemainingShelfLife = 11 - Day (days)",
        "preprocessing": {
            "image": "RGB 224x224, raw 0-255 float32; model's MobileNetV3 preprocessing is in-graph",
            "jpeg_decoder": decoder_name,
            "image_loader": "scripts/image_io.py (same as Pi inference)",
        },
        "keras_input_shape": list(keras_input_shape),
        "keras_output_shape": list(keras_output_shape),
        "tflite_input_shape": list(tflite_input_shape),
        "tflite_output_shape": list(tflite_output_shape),
        "model_size_bytes": len(model_content),
        "model_size_mib": len(model_content) / (1024 * 1024),
        "keras_metrics": _metrics(y_true, keras_predictions),
        "tflite_metrics": _metrics(y_true, tflite_predictions),
        "max_abs_prediction_difference_days": float(diff.max()),
        "tflite_minus_keras_mae_days": float(
            _metrics(y_true, tflite_predictions)["MAE_days"]
            - _metrics(y_true, keras_predictions)["MAE_days"]
        ),
    }
    report_path = C.RESULTS / "blocked_full" / "image_model_float16_tflite_report.json"
    C.save_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        report = export_and_evaluate(args.output)
    except (RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(C.json.dumps(C._json_safe(report), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
