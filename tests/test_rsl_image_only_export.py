"""Unit tests for the separate image-only export and Pi prediction contract."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

RSL_SCRIPTS = Path(__file__).resolve().parents[1] / "ml" / "rsl_multimodal" / "scripts"
sys.path.insert(0, str(RSL_SCRIPTS))

import export_image_only_tflite as exporter  # noqa: E402
import predict_pi  # noqa: E402


class ImageOnlyExportTests(unittest.TestCase):
    def test_model_contract_is_image_to_scalar(self):
        class Model:
            input_shape = (None, 224, 224, 3)
            output_shape = (None, 1)

        self.assertEqual(
            exporter.validate_image_model_contract(Model()),
            ((None, 224, 224, 3), (None, 1)),
        )

    def test_model_contract_rejects_sensor_input(self):
        class Model:
            input_shape = [(None, 224, 224, 3), (None, 27)]
            output_shape = (None, 1)

        with self.assertRaises(ValueError):
            exporter.validate_image_model_contract(Model())

    def test_metrics_report_mae_and_r2(self):
        metrics = exporter._metrics(np.array([1, 3, 5]), np.array([2, 2, 6]))
        self.assertAlmostEqual(metrics["MAE_days"], 1.0)
        self.assertAlmostEqual(metrics["R2"], 0.625)
        self.assertEqual(metrics["n"], 3)

    def test_tflite_export_evaluator_uses_one_image_input(self):
        class Interpreter:
            def __init__(self):
                self.value = None
                self.invoked = False

            def get_input_details(self):
                return [{"index": 2, "shape": np.array([1, 224, 224, 3]),
                         "dtype": np.float32}]

            def set_tensor(self, _index, value):
                self.value = value

            def invoke(self):
                self.invoked = True

            def get_output_details(self):
                return [{"index": 8, "dtype": np.float32}]

            def get_tensor(self, _index):
                return np.array([[4.25]], dtype=np.float32)

        interp = Interpreter()
        got = exporter._predict_one(interp, np.zeros((1, 224, 224, 3), np.float32))
        self.assertEqual(got, 4.25)
        self.assertTrue(interp.invoked)
        self.assertEqual(interp.value.shape, (1, 224, 224, 3))

    def test_pi_image_only_route_needs_no_sensor_input(self):
        class Interpreter:
            def __init__(self):
                self.inputs = []

            def get_input_details(self):
                return [{"index": 0, "shape": np.array([1, 224, 224, 3]),
                         "dtype": np.float32, "quantization": (0.0, 0)}]

            def set_tensor(self, index, value):
                self.inputs.append((index, value))

            def invoke(self):
                pass

            def get_output_details(self):
                return [{"index": 1, "dtype": np.float32}]

            def get_tensor(self, _index):
                return np.array([[6.5]], dtype=np.float32)

        interp = Interpreter()
        prediction = predict_pi.predict_image_only(
            interp, np.zeros((1, 224, 224, 3), dtype=np.float32)
        )
        self.assertEqual(prediction, 6.5)
        self.assertEqual(len(interp.inputs), 1)

    def test_pi_route_rejects_fusion_sensor_signature(self):
        class FusionInterpreter:
            def get_input_details(self):
                return [
                    {"index": 0, "shape": np.array([1, 224, 224, 3]), "dtype": np.float32},
                    {"index": 1, "shape": np.array([1, 27]), "dtype": np.float32},
                ]

        with self.assertRaises(ValueError):
            predict_pi.predict_image_only(
                FusionInterpreter(), np.zeros((1, 224, 224, 3), dtype=np.float32)
            )


if __name__ == "__main__":
    unittest.main()
