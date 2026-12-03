"""Export existing banana Keras weights to TFLite for Pi runtime use."""
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "artifacts" / "pi_models"
out.mkdir(parents=True, exist_ok=True)
classifier = tf.keras.models.load_model(ROOT / "artifacts/banana_ripeness_model2_finetuned_best.keras", compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(classifier)
(out / "banana_ripeness.tflite").write_bytes(converter.convert())
days = tf.keras.models.load_model(ROOT / "artifacts/banana_days_to_ripe_multimodal_portable.keras", compile=False)
converter = tf.lite.TFLiteConverter.from_keras_model(days)
(out / "banana_days_to_ripe.tflite").write_bytes(converter.convert())
print(f"Exported existing weights to {out}; validate tensor signatures before deploying.")
