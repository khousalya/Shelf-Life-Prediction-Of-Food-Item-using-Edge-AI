from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from shelflife.edge_inference import EdgeInference
from tests.support import AppTestCase
from tools.pi_hardware import PiHardware
from datetime import datetime, timezone


class EdgeModelUnavailable(unittest.TestCase):
    def test_identity_model_does_not_claim_a_prediction_without_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            edge = EdgeInference(temp)
            self.assertFalse(edge.identity.available)
            self.assertIn("trained produce identity", edge.identity.error)

    def test_image_preprocessing_keeps_rgb_224_and_0_255(self):
        with tempfile.TemporaryDirectory() as temp:
            image_path = Path(temp) / "sample.png"
            Image.new("RGB", (40, 30), (128, 64, 32)).save(image_path)
            image255, image01 = EdgeInference.image_arrays(image_path)
            self.assertEqual(image255.shape, (1, 224, 224, 3))
            self.assertEqual(image255.dtype.name, "float32")
            self.assertAlmostEqual(float(image255[0, 100, 100, 0]), 128)
            self.assertAlmostEqual(float(image01[0, 100, 100, 0]), 128 / 255)

    def test_rsl_history_requires_five_finite_fusion_readings(self):
        valid = [{"temperature_c": 24, "humidity_pct": 60, "gas": 170,
                  "hours_since_previous": .5} for _ in range(5)]
        self.assertTrue(EdgeInference._valid_rsl_history(valid))
        self.assertFalse(EdgeInference._valid_rsl_history(valid[:4]))
        invalid = [*valid[:-1], {**valid[-1], "gas": None}]
        self.assertFalse(EdgeInference._valid_rsl_history(invalid))

    def test_gas_mapping_is_explicit_and_clamped_to_training_envelope(self):
        with self.assertRaises(ValueError):
            PiHardware.map_adc_to_training_feature(100, 110, 110)
        self.assertEqual(PiHardware.map_adc_to_training_feature(160, 110, 210), 172.5)

    def test_invalid_gas_calibration_keeps_raw_adc_without_claiming_feature(self):
        hardware = PiHardware(gas_adc_low=100, gas_adc_high=100)
        hardware.detect_adc = lambda: True
        hardware.read_adc = lambda _channel: 123
        sample = hardware.read()
        self.assertTrue(sample["hardware"]["pcf8591"])
        self.assertEqual(sample["mq135_adc"], 123)
        self.assertIsNone(sample["gas_feature"])
        self.assertIn("calibration invalid", sample["diagnostics"][-1])

    def test_manual_humidity_is_labeled_and_not_fabricated(self):
        hw = PiHardware()
        sample = hw.read(humidity_manual=61.5)
        self.assertEqual(sample["humidity_pct"], 61.5)
        self.assertEqual(sample["humidity_source"], "manual-demonstration")
        with self.assertRaises(ValueError):
            hw.read(humidity_manual=120)


class EdgePersistence(AppTestCase):
    def test_health_endpoint_checks_database_without_login(self):
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["ok"])
        self.assertEqual(response.get_json()["database"], "ok")

    def test_analysis_is_stored_and_read_back(self):
        self.register_and_login()
        buffer = io.BytesIO()
        Image.new("RGB", (40, 30), "green").save(buffer, format="PNG")
        response = self.client.post("/api/v1/edge/predict", data={
            "image": (io.BytesIO(buffer.getvalue()), "produce.png"),
            "temperature_c": "25.4", "pressure_hpa": "1001.2",
            "humidity_pct": "61", "humidity_source": "manual-demonstration",
            "mq135_adc": "123",
        }, headers={"X-CSRF-Token": self.api_token()}, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        payload = response.get_json()["data"]
        self.assertEqual(payload["identity"]["status"], "unavailable")
        self.assertIsNone(payload["identity"]["identity"])
        self.assertIsNone(payload["days_to_ripen"]["days"])
        history = self.client.get("/api/v1/edge/history").get_json()["data"]["predictions"]
        self.assertEqual(len(history), 1)
        self.assertIsNone(history[0]["identity"])
        self.assertEqual(history[0]["mq135_adc"], 123)
        self.assertEqual(history[0]["humidity_source"], "manual-demonstration")

    def test_status_separates_windows_backend_from_unreported_pi(self):
        self.register_and_login()
        response = self.client.get("/api/v1/edge/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertEqual(data["backend"], "ok")
        self.assertEqual(data["windows_backend"]["status"], "ok")
        self.assertEqual(data["raspberry_pi"]["status"], "not_reported")
        self.assertIsNone(data["raspberry_pi"]["hardware_status"])
        self.assertNotIn("camera_library", data)
        self.assertNotIn("picamera2", str(data).lower())

    def test_device_prediction_endpoint_stores_local_result(self):
        self.register_and_login()
        token = self.make_device()
        image_buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (70, 120, 35)).save(image_buffer, "JPEG")
        uploaded = self.client.post("/api/device/v1/captures",
            data={"image": (io.BytesIO(image_buffer.getvalue()), "pi.jpg")},
            content_type="multipart/form-data", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(uploaded.status_code, 201, uploaded.get_data(as_text=True))
        image_reference = uploaded.get_json()["data"]["image_path"]
        response = self.client.post("/api/device/v1/edge/predictions", json={
            "result": {"identity": {"status": "ok", "identity": "apple", "confidence": .95,
                                      "detections": [{"class_name": "apple", "confidence": .95,
                                          "bbox": {"x1": 1, "y1": 2, "x2": 30, "y2": 40}}]},
                       "ripeness": {"status": "not_applicable"},
                       "days_to_ripen": {"status": "not_applicable"},
                       "remaining_shelf_life": {"status": "not_run", "days": None,
                           "model": "fusion-model", "model_kind": "trained-model",
                           "warnings": []}},
            "sensors": {"temperature_c": 26, "pressure_hpa": 1000,
                        "humidity_pct": 60, "humidity_source": "manual-demonstration",
                        "mq135_adc": 111, "gas_feature": 174.0},
            "hardware_status": {"camera_capture": "captured",
                "sensors": {"bme280": True, "pcf8591": True, "humidity": True},
                "diagnostics": []},
            "image_reference": image_reference,
            "captured_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }, headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        history = self.client.get("/api/v1/edge/history").get_json()["data"]["predictions"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["prediction_source"], "raspberry-pi-local")
        self.assertEqual(history[0]["pressure_hpa"], 1000)
        self.assertEqual(json.loads(history[0]["detections_json"])[0]["class_name"], "apple")
        remote_history = self.client.get("/api/v1/edge/history?source=raspberry-pi-local").get_json()["data"]["predictions"]
        self.assertEqual(remote_history[0]["detections"][0]["class_name"], "apple")
        self.assertEqual(remote_history[0]["image_url"], f"/static/uploads/{image_reference}")
        status = self.client.get("/api/v1/edge/status").get_json()["data"]["raspberry_pi"]
        self.assertEqual(status["status"], "online")
        self.assertEqual(status["hardware_status"]["sensors"]["bme280"], True)
        self.assertEqual(status["reading"]["temperature_c"], 26)
        self.assertEqual(status["reading"]["gas_feature"], 174)

    def test_device_reading_requires_token_and_updates_last_seen(self):
        self.register_and_login()
        token = self.make_device()
        path = "/api/device/v1/readings"
        reading = {"temperature_c": 25.5, "humidity_pct": 57.0,
                   "pressure_hpa": 1002.0, "mq135_adc": 118,
                   "recorded_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                   "firmware": "test-agent"}
        denied = self.client.post(path, json=reading)
        self.assertEqual(denied.status_code, 401)
        accepted = self.client.post(path, json=reading,
                                    headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(accepted.status_code, 201, accepted.get_data(as_text=True))
        status = self.client.get("/api/v1/edge/status").get_json()["data"]["raspberry_pi"]
        self.assertEqual(status["status"], "online")
        self.assertEqual(status["reading"]["mq135_adc"], 118)


if __name__ == "__main__":
    unittest.main()
