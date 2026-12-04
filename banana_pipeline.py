"""Route banana images to the appropriate existing prediction model.

The classifier runs first.  Unripe bananas are sent to the Keras model that
predicts days until ripe; ripe bananas are sent to the recommended image-only
TFLite model that predicts remaining shelf life.  This module does not retrain
or modify any model files.

Example:
    python banana_pipeline.py --image "my files/capture.jpeg"
    python banana_pipeline.py --image photo.jpg --sensor39 sensor.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
CLASS_NAMES = ("unripe", "ripe", "overripe", "rotten")
CLASSIFIER_MODEL = ROOT / "artifacts" / "banana_ripeness_model2_finetuned_best.keras"
DAYS_TO_RIPE_MODEL = ROOT / "artifacts" / "banana_days_to_ripe_multimodal_portable.keras"
RSL_MODEL = ROOT / "ml" / "rsl_multimodal" / "models" / "fusion_blocked_full_float16.tflite"


def prepare_image(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the two image ranges used by the existing Keras models."""
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        image255 = np.asarray(rgb, dtype=np.float32)[None, ...]
    image01 = image255 / 255.0
    return image255, image01


def _vector(values: Any, size: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.size != size:
        raise ValueError(f"{name} must contain exactly {size} values; got {array.size}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return array[None, :]


def _load_keras(path: Path):
    import tensorflow as tf

    if not path.is_file():
        raise FileNotFoundError(f"Model asset missing: {path}")
    return tf.keras.models.load_model(path, compile=False)


def _load_tflite(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Model asset missing: {path}")
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    return interpreter


def _invoke_tflite(interpreter, image255: np.ndarray, sensor27: np.ndarray) -> float:
    inputs = interpreter.get_input_details()
    image_input = next((item for item in inputs if len(item["shape"]) == 4), None)
    sensor_input = next((item for item in inputs if len(item["shape"]) == 2), None)
    if image_input is None or sensor_input is None:
        raise ValueError("RSL fusion model must expose image and sensor inputs")

    def prepare(value, detail):
        if detail["dtype"] in (np.int8, np.uint8):
            scale, zero = detail["quantization"]
            if not scale:
                raise ValueError("RSL model has invalid input quantization")
            limits = np.iinfo(detail["dtype"])
            value = np.round(value / scale + zero).clip(limits.min, limits.max)
        return value.astype(detail["dtype"])

    interpreter.set_tensor(image_input["index"], prepare(image255, image_input))
    interpreter.set_tensor(sensor_input["index"], prepare(sensor27, sensor_input))
    interpreter.invoke()
    output = interpreter.get_output_details()[0]
    result = interpreter.get_tensor(output["index"])
    if output["dtype"] in (np.int8, np.uint8):
        scale, zero = output["quantization"]
        result = (result.astype(np.float32) - zero) * scale
    return float(np.asarray(result).reshape(-1)[0])


def predict_banana(
    image_path: str | Path,
    sensor39: Any | None = None,
    sensor27: Any | None = None,
    *,
    keras_loader: Callable[[Path], Any] = _load_keras,
    tflite_loader: Callable[[Path], Any] = _load_tflite,
) -> dict[str, Any]:
    """Classify a banana and run the correct downstream regression model.

    ``sensor39`` is required for an unripe banana and ``sensor27`` is required
    for a ripe banana. These are the two feature vectors produced by the
    project's existing preprocessing pipeline.
    """
    image255, image01 = prepare_image(image_path)
    return _predict_arrays(
        str(image_path), image255, image01, sensor39, sensor27,
        keras_loader=keras_loader, tflite_loader=tflite_loader,
    )


def predict_prepared_input(
    input_path: str | Path,
    *,
    keras_loader: Callable[[Path], Any] = _load_keras,
    tflite_loader: Callable[[Path], Any] = _load_tflite,
) -> dict[str, Any]:
    """Predict using the existing ``prepared_input.npz`` handoff file."""
    with np.load(input_path, allow_pickle=False) as handoff:
        required = {"image_01", "image_255", "sensor39", "sensor27"}
        missing = sorted(required.difference(handoff.files))
        if missing:
            raise ValueError(f"Prepared input is missing: {', '.join(missing)}")
        image01 = np.asarray(handoff["image_01"], dtype=np.float32)
        image255 = np.asarray(handoff["image_255"], dtype=np.float32)
        sensor39 = np.asarray(handoff["sensor39"], dtype=np.float32)
        sensor27 = np.asarray(handoff["sensor27"], dtype=np.float32)
        image_path = (
            str(handoff["image_path"].item())
            if "image_path" in handoff.files else str(input_path)
        )
    if image01.shape != (1, 224, 224, 3) or image255.shape != (1, 224, 224, 3):
        raise ValueError("Prepared image arrays must have shape (1, 224, 224, 3)")
    return _predict_arrays(
        image_path, image255, image01, sensor39, sensor27,
        keras_loader=keras_loader, tflite_loader=tflite_loader,
    )


def _predict_arrays(
    image_label: str,
    image255: np.ndarray,
    image01: np.ndarray,
    sensor39: Any | None,
    sensor27: Any | None,
    *,
    keras_loader: Callable[[Path], Any],
    tflite_loader: Callable[[Path], Any],
) -> dict[str, Any]:
    classifier = keras_loader(CLASSIFIER_MODEL)
    probabilities = np.asarray(classifier(image255, training=False)).reshape(-1)
    if probabilities.size != len(CLASS_NAMES):
        raise ValueError(
            f"Classifier returned {probabilities.size} values; expected {len(CLASS_NAMES)}"
        )

    index = int(np.argmax(probabilities))
    condition = CLASS_NAMES[index]
    result: dict[str, Any] = {
        "image": image_label,
        "ripeness": condition,
        "ripeness_probabilities": {
            name: round(float(probabilities[i]), 6)
            for i, name in enumerate(CLASS_NAMES)
        },
        "days_to_ripe": None,
        "remaining_shelf_life_days": None,
        "model_route": None,
    }

    if condition == "unripe":
        if sensor39 is None:
            raise ValueError(
                "sensor39 is required for an unripe banana; provide 39 values "
                "from the existing preprocessing pipeline"
            )
        days_model = keras_loader(DAYS_TO_RIPE_MODEL)
        sensor = _vector(sensor39, 39, "sensor39")
        prediction = days_model(
            {"image_input": image01, "sensor_input": sensor}, training=False
        )
        result["days_to_ripe"] = round(max(0.0, float(np.asarray(prediction).reshape(-1)[0])), 2)
        result["model_route"] = "raw_to_ripe"
    elif condition == "ripe":
        if sensor27 is None:
            raise ValueError(
                "sensor27 is required for a ripe banana; provide the 27-value "
                "vector from the existing preprocessing pipeline"
            )
        sensor = _vector(sensor27, 27, "sensor27")
        rsl = _invoke_tflite(tflite_loader(RSL_MODEL), image255, sensor)
        result["remaining_shelf_life_days"] = round(max(0.0, rsl), 2)
        result["model_route"] = "fusion_remaining_shelf_life"
    elif condition == "overripe":
        result["model_route"] = "condition_only"
        result["note"] = "Banana is overripe; remaining shelf life is treated as negligible."
    else:
        result["model_route"] = "condition_only"
        result["note"] = "Banana is rotten; it should not be consumed."

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Original banana image")
    parser.add_argument(
        "--input-npz",
        type=Path,
        help="Existing prepared_input.npz containing image and sensor vectors",
    )
    parser.add_argument(
        "--sensor39",
        type=Path,
        help="JSON file containing the 39-value sensor vector for unripe bananas",
    )
    parser.add_argument(
        "--sensor27",
        type=Path,
        help="JSON file containing the 27-value sensor vector for ripe bananas",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.input_npz:
        result = predict_prepared_input(args.input_npz)
    else:
        if not args.image:
            parser.error("provide --image or --input-npz")
        sensor39 = None
        sensor27 = None
        if args.sensor39:
            sensor39 = json.loads(args.sensor39.read_text(encoding="utf-8"))
        if args.sensor27:
            sensor27 = json.loads(args.sensor27.read_text(encoding="utf-8"))
        result = predict_banana(args.image, sensor39, sensor27)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
