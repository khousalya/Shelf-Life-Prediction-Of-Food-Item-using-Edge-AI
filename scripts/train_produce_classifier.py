"""Train a MobileNetV3Small produce identity model from folder datasets.

Expected layout: dataset/{Training,Test}/<class-name>/*.{jpg,png,...}
Dataset: Fruits-360 (official project: https://github.com/fruits-360),
or an equivalent labeled dataset captured under demonstration conditions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--output", type=Path, default=Path("artifacts/produce_identity"))
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    train_root = next((p for p in (args.dataset / "Training", args.dataset / "train") if p.is_dir()), None)
    val_root = next((p for p in (args.dataset / "Test", args.dataset / "test", args.dataset / "Validation") if p.is_dir()), None)
    if train_root is None or val_root is None:
        ap.error("dataset must include Training/ and Test/ (or train/ and test/) class folders")
    train = tf.keras.utils.image_dataset_from_directory(train_root, image_size=(224, 224), batch_size=32,
        label_mode="int", shuffle=True, seed=42)
    val = tf.keras.utils.image_dataset_from_directory(val_root, image_size=(224, 224), batch_size=32,
        label_mode="int", shuffle=False)
    if train.class_names != val.class_names:
        ap.error("training and validation folders must have identical class folder names/order")
    args.output.mkdir(parents=True, exist_ok=True)
    base = tf.keras.applications.MobileNetV3Small(input_shape=(224, 224, 3), include_top=False,
        weights="imagenet", pooling="avg", include_preprocessing=True)
    base.trainable = False
    inp = tf.keras.Input((224, 224, 3), dtype=tf.float32, name="rgb_0_255")
    out = tf.keras.layers.Dense(len(train.class_names), activation="softmax")(base(inp, training=False))
    model = tf.keras.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train.prefetch(tf.data.AUTOTUNE), validation_data=val.prefetch(tf.data.AUTOTUNE), epochs=args.epochs)
    model.evaluate(val, verbose=2)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    (args.output / "produce_identity.tflite").write_bytes(converter.convert())
    (args.output / "labels.json").write_text(json.dumps({"classes": train.class_names}, indent=2), encoding="utf-8")
    model.save(args.output / "produce_identity.keras")


if __name__ == "__main__":
    main()
