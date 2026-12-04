"""Unit tests for banana_pipeline.py; models are mocked, not retrained."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

import banana_pipeline as pipeline


class FakeTFLite:
    def __init__(self, value=4.75):
        self.value = value
        self.input = {"index": 1, "shape": np.array([1, 224, 224, 3]), "dtype": np.float32}
        self.sensor = {"index": 3, "shape": np.array([1, 27]), "dtype": np.float32}
        self.output = {"index": 2, "dtype": np.float32}
        self.received = None

    def get_input_details(self):
        return [self.input, self.sensor]

    def get_output_details(self):
        return [self.output]

    def set_tensor(self, index, value):
        self.received = value

    def invoke(self):
        pass

    def get_tensor(self, index):
        return np.array([[self.value]], dtype=np.float32)


class BananaPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.image = Path(self.tempdir.name) / "banana.jpg"
        Image.new("RGB", (32, 32), (220, 180, 40)).save(self.image)

    def tearDown(self):
        self.tempdir.cleanup()

    def classifier(self, condition):
        values = {
            "unripe": [0.9, 0.05, 0.03, 0.02],
            "ripe": [0.05, 0.9, 0.03, 0.02],
            "overripe": [0.02, 0.05, 0.9, 0.03],
            "rotten": [0.02, 0.03, 0.05, 0.9],
        }[condition]
        model = Mock()
        model.return_value = np.array([values], dtype=np.float32)
        return model

    def test_unripe_routes_to_days_to_ripe(self):
        classifier = self.classifier("unripe")
        days = Mock(return_value=np.array([[2.4]], dtype=np.float32))

        def load(path):
            return classifier if path == pipeline.CLASSIFIER_MODEL else days

        result = pipeline.predict_banana(self.image, list(range(39)), keras_loader=load)
        self.assertEqual(result["ripeness"], "unripe")
        self.assertEqual(result["model_route"], "raw_to_ripe")
        self.assertEqual(result["days_to_ripe"], 2.4)
        self.assertIsNone(result["remaining_shelf_life_days"])

    def test_ripe_routes_to_remaining_shelf_life(self):
        classifier = self.classifier("ripe")
        fake_tflite = FakeTFLite(4.75)

        result = pipeline.predict_banana(
            self.image,
            sensor27=list(range(27)),
            keras_loader=lambda path: classifier,
            tflite_loader=lambda path: fake_tflite,
        )
        self.assertEqual(result["ripeness"], "ripe")
        self.assertEqual(result["remaining_shelf_life_days"], 4.75)
        self.assertEqual(result["model_route"], "fusion_remaining_shelf_life")

    def test_ripe_requires_sensor_vector(self):
        with self.assertRaises(ValueError):
            pipeline.predict_banana(
                self.image, keras_loader=lambda path: self.classifier("ripe")
            )

    def test_unripe_requires_sensor_vector(self):
        with self.assertRaises(ValueError):
            pipeline.predict_banana(self.image, keras_loader=lambda path: self.classifier("unripe"))

    def test_overripe_does_not_claim_remaining_life(self):
        result = pipeline.predict_banana(
            self.image, keras_loader=lambda path: self.classifier("overripe")
        )
        self.assertEqual(result["ripeness"], "overripe")
        self.assertIsNone(result["remaining_shelf_life_days"])

    def test_prepared_input_npz_contains_both_sensor_routes(self):
        prepared = Path(self.tempdir.name) / "prepared_input.npz"
        np.savez(
            prepared,
            image_01=np.zeros((1, 224, 224, 3), dtype=np.float32),
            image_255=np.zeros((1, 224, 224, 3), dtype=np.float32),
            sensor39=np.arange(39, dtype=np.float32)[None, :],
            sensor27=np.arange(27, dtype=np.float32)[None, :],
            image_path=np.array(str(self.image)),
        )
        classifier = self.classifier("ripe")
        result = pipeline.predict_prepared_input(
            prepared,
            keras_loader=lambda path: classifier,
            tflite_loader=lambda path: FakeTFLite(3.5),
        )
        self.assertEqual(result["ripeness"], "ripe")
        self.assertEqual(result["remaining_shelf_life_days"], 3.5)


if __name__ == "__main__":
    unittest.main()
