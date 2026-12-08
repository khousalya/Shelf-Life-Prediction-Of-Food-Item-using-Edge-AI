"""Mocked tests for the YOLO ONNX detector and Pi edge-agent integration."""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from shelflife.edge_inference import EdgeInference
from shelflife.produce_classifier import ProduceClassifier, letterbox_rgb, parse_class_names


class _Tensor:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _Meta:
    def __init__(self, names):
        self.custom_metadata_map = {"names": names}


class _Session:
    instances = []
    output = np.zeros((1, 300, 6), dtype=np.float32)

    def __init__(self, path, providers):
        self.path, self.providers = path, providers
        self.inputs = [_Tensor("images", [1, 3, 640, 640])]
        self.outputs = [_Tensor("output0", [1, 300, 6])]
        self.names = "{0: 'apple', 1: 'banana', 2: 'tomato'}"
        self.last_feed = None
        self.__class__.instances.append(self)

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_modelmeta(self):
        return _Meta(self.names)

    def run(self, _outputs, feed):
        self.last_feed = feed
        return [self.output.copy()]


class ProduceOnnxTests(unittest.TestCase):
    def setUp(self):
        _Session.instances.clear()
        _Session.output[:] = 0
        self.temp = tempfile.TemporaryDirectory()
        self.model = Path(self.temp.name) / "best.onnx"
        self.model.touch()
        self.onnxruntime = types.ModuleType("onnxruntime")
        self.onnxruntime.InferenceSession = _Session
        self.onnxruntime.get_available_providers = lambda: ["CPUExecutionProvider"]
        self.patcher = patch.dict(sys.modules, {"onnxruntime": self.onnxruntime})
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.temp.cleanup()

    def classifier(self):
        _Session.instances.clear()
        return ProduceClassifier(self.model)

    def test_onnx_model_load_uses_cpu_and_embedded_metadata(self):
        detector = self.classifier()
        self.assertTrue(detector.available, detector.error)
        self.assertEqual(detector.labels, ["apple", "banana", "tomato"])
        self.assertEqual(_Session.instances[-1].providers, ["CPUExecutionProvider"])

    def test_parse_json_and_python_dictionary_metadata(self):
        self.assertEqual(parse_class_names('["apple", "banana"]'), ["apple", "banana"])
        self.assertEqual(parse_class_names("{1: 'banana', 0: 'apple'}"), ["apple", "banana"])
        with self.assertRaises(ValueError):
            parse_class_names("__import__('os').system('false')")

    def test_letterbox_rgb_padding_normalization_and_nchw(self):
        rgb = np.full((320, 640, 3), [255, 0, 0], dtype=np.uint8)
        tensor, ratio, pad_x, pad_y = letterbox_rgb(rgb)
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(ratio, 1.0)
        self.assertEqual((pad_x, pad_y), (0, 160.0))
        self.assertAlmostEqual(float(tensor[0, 0, 0, 0]), 114 / 255)
        self.assertAlmostEqual(float(tensor[0, 0, 200, 0]), 1.0)
        self.assertAlmostEqual(float(tensor[0, 1, 200, 0]), 0.0)
        self.assertAlmostEqual(float(tensor[0, 2, 200, 0]), 0.0)

    def test_single_detection_and_original_coordinate_mapping(self):
        _Session.output[0, 0] = [50, 185, 150, 235, 0.91, 1]
        detector = self.classifier()
        result = detector.predict(np.zeros((640, 1280, 3), dtype=np.uint8))
        self.assertEqual(result["identity"], "banana")
        self.assertAlmostEqual(result["confidence"], 0.91)
        self.assertEqual(len(result["detections"]), 1)
        box = result["detections"][0]["bbox"]
        self.assertEqual(box, {"x1": 100.0, "y1": 50.0, "x2": 300.0, "y2": 150.0})
        sent = _Session.instances[-1].last_feed["images"]
        self.assertEqual(sent.shape, (1, 3, 640, 640))

    def test_multiple_detections_are_preserved_and_sorted_by_confidence(self):
        _Session.output[0, :2] = [[20, 20, 80, 80, 0.62, 0], [100, 100, 200, 200, 0.95, 2]]
        result = self.classifier().predict(np.zeros((640, 640, 3), dtype=np.uint8))
        self.assertEqual([d["class_name"] for d in result["detections"]], ["tomato", "apple"])
        self.assertEqual(result["identity"], "tomato")

    def test_no_detection_is_empty_not_a_fabricated_class(self):
        result = self.classifier().predict(np.zeros((640, 640, 3), dtype=np.uint8))
        self.assertIsNone(result["identity"])
        self.assertIsNone(result["confidence"])
        self.assertEqual(result["detections"], [])

    def test_configurable_confidence_threshold_filters_boxes(self):
        _Session.output[0, 0] = [10, 10, 20, 20, 0.4, 0]
        detector = ProduceClassifier(self.model, confidence_threshold=0.5)
        self.assertEqual(detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))["detections"], [])

    def test_missing_model_is_unavailable(self):
        detector = ProduceClassifier(Path(self.temp.name) / "missing.onnx")
        self.assertFalse(detector.available)
        self.assertIn("trained produce identity ONNX model", detector.error)

    def test_banana_detection_routes_its_crop_and_not_other_classes(self):
        class FakeIdentity:
            available = True
            labels = ["apple", "banana"]
            model_path = self.model
            error = None

            def predict(_self, _image):
                return {"identity": "apple", "confidence": 0.8,
                    "supported_classes": _self.labels, "model": "best.onnx", "detections": [
                        {"class_name": "banana", "class_id": 1, "confidence": 0.91,
                         "bbox": {"x1": 10, "y1": 5, "x2": 30, "y2": 25}},
                        {"class_name": "apple", "class_id": 0, "confidence": 0.8,
                         "bbox": {"x1": 0, "y1": 0, "x2": 50, "y2": 50}},
                    ]}

        class BananaRunner:
            def __init__(self):
                self.image_shape = None

            def invoke(self, image, sensor=None):
                self.image_shape = image.shape
                return np.array([[0.1, 0.8, 0.08, 0.02]], dtype=np.float32)

        class ConfirmedElakkiRouter:
            def route(self, _path, pixels, *, produce_confirmed=True, selected_variety=None):
                self.pixels = pixels
                assert produce_confirmed
                return {"route": "elakki_rsl", "variety": "Elakki",
                    "identification": {"status": "confirmed", "confidence": .95},
                    "visual_advisory": {"status": "ok", "observations": {}, "advisory": ""}}

        with tempfile.TemporaryDirectory() as folder:
            image_path = Path(folder) / "scene.jpg"
            Image.new("RGB", (64, 48), (90, 120, 20)).save(image_path)
            edge = EdgeInference(folder)
            edge.identity = FakeIdentity()
            edge.variety_router = ConfirmedElakkiRouter()
            runner = BananaRunner()
            edge._banana_classifier_tflite = runner
            result = edge.predict(image_path)
        self.assertEqual(result["identity"]["identity"], "apple")
        self.assertEqual(result["ripeness"]["class"], "ripe")
        self.assertEqual(result["ripeness"]["detection"]["class_name"], "banana")
        self.assertEqual(runner.image_shape, (1, 224, 224, 3))
        self.assertEqual(edge.variety_router.pixels.shape, (20, 20, 3))
        self.assertEqual(result["days_to_ripen"]["status"], "not_applicable")


class PiEdgeAgentIntegration(unittest.TestCase):
    def test_explicit_image_wins_over_camera_capture(self):
        from tools.pi_edge_agent import select_image

        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "prepared.jpg"
            Image.new("RGB", (12, 8), (20, 30, 40)).save(photo)
            with patch("tools.pi_edge_agent.capture_frame", side_effect=AssertionError("camera must not run")):
                selected, source = select_image(photo, "rpicam-still -o {path}")
        self.assertEqual(selected, photo)
        self.assertEqual(source, "explicit_image")

    def test_camera_capture_precedes_configured_fallback(self):
        from tools.pi_edge_agent import select_image

        with tempfile.TemporaryDirectory() as folder:
            camera, fallback = Path(folder) / "camera.jpg", Path(folder) / "fallback.jpg"
            Image.new("RGB", (12, 8), (20, 30, 40)).save(camera)
            Image.new("RGB", (12, 8), (50, 60, 70)).save(fallback)
            with patch("tools.pi_edge_agent.capture_frame", return_value=camera):
                selected, source = select_image(None, "rpicam-still -o {path}", fallback)
            self.assertEqual((selected, source), (camera, "captured"))
            with patch("tools.pi_edge_agent.capture_frame", return_value=None):
                selected, source = select_image(None, "rpicam-still -o {path}", fallback)
        self.assertEqual((selected, source), (fallback, "fallback_image"))

    def test_original_capture_and_structured_detections_reach_device_api(self):
        from tools import pi_edge_agent as agent

        calls = {}
        class FakeInference:
            def __init__(self, root, model_dir=None):
                calls["inference_init"] = (root, model_dir)

            def predict(self, image, **_kwargs):
                calls["inference_image"] = Path(image)
                return {"identity": {"status": "ok", "identity": "banana", "confidence": .9,
                    "detections": [{"class_name": "banana", "confidence": .9,
                                    "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4}}]},
                    "ripeness": {"status": "not_applicable"},
                    "days_to_ripen": {"status": "not_applicable"},
                    "remaining_shelf_life": {"status": "not_run", "days": None},
                    "inference_location": "raspberry-pi-local"}

        class FakeHardware:
            def __init__(self, **_kwargs): pass
            def read(self, _humidity):
                return {"temperature_c": 26.0, "pressure_hpa": 1000.0,
                        "humidity_pct": 55.0, "humidity_source": "BME280", "mq135_adc": 111}

        class FakeUploader:
            def __init__(self, *_args): pass
            def send(self, row): calls["reading"] = row

        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *_args): return False
            def read(self): return b'{"ok":true}'

        def fake_urlopen(request, timeout):
            calls["request"] = json.loads(request.data.decode())
            calls["timeout"] = timeout
            return FakeResponse()

        def fake_upload(_uploader, image, _item_id, _captured_at):
            calls["upload_image"] = Path(image)
            return {"data": {"image_path": "saved.jpg"}}

        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder) / "captured.jpg"
            Image.new("RGB", (30, 20), "green").save(photo)
            argv = ["pi_edge_agent.py", "--image", str(photo), "--token", "test-token"]
            with (patch.object(sys, "argv", argv),
                  patch.object(agent, "default_capture_command", return_value=None),
                  patch.object(agent, "capture_frame", side_effect=AssertionError("explicit image must win")),
                  patch.object(agent, "EdgeInference", FakeInference),
                  patch.object(agent, "RSLModel"),
                  patch.object(agent, "PiHardware", FakeHardware),
                  patch.object(agent, "Uploader", FakeUploader),
                  patch.object(agent, "upload_capture", side_effect=fake_upload),
                  patch("urllib.request.urlopen", side_effect=fake_urlopen)):
                self.assertEqual(agent.main(), 0)
        self.assertEqual(calls["inference_image"], photo)
        self.assertEqual(calls["upload_image"], photo)
        self.assertEqual(calls["request"]["image_reference"], "saved.jpg")
        self.assertEqual(calls["request"]["hardware_status"]["camera_capture"], "explicit_image")
        self.assertEqual(calls["request"]["result"]["identity"]["detections"][0]["class_name"], "banana")
        self.assertEqual(calls["request"]["sensors"]["humidity_source"], "BME280")


if __name__ == "__main__":
    unittest.main()
