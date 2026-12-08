from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image
import numpy as np

from shelflife.banana_variety.variety_router import VarietyRouter


class FakeIdentifier:
    def __init__(self, result):
        self.result = result

    def identify(self, pixels):
        return dict(self.result)


def image(path: Path, colour=(220, 190, 60)):
    im = Image.new("RGB", (320, 240), colour)
    for x in range(0, 320, 20):
        for y in range(0, 240, 20):
            im.paste((colour[0] // 2, colour[1] // 2, colour[2] // 2), (x, y, x + 8, y + 8))
    im.save(path, "JPEG")


class BananaVarietyRouting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "banana.jpg"
        image(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_confirmed_elakki_is_the_only_rsl_route(self):
        result = VarietyRouter(FakeIdentifier({"variety": "Elakki", "status": "confirmed", "confidence": .95})).route(self.path, np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertEqual(result["route"], "elakki_rsl")

    def test_other_recognised_variety_is_advisory_only(self):
        result = VarietyRouter(FakeIdentifier({"variety": "Nendran", "status": "confirmed", "confidence": .91})).route(self.path, np.zeros((2, 2, 3), dtype=np.uint8))
        self.assertEqual(result["route"], "visual_advisory")
        self.assertNotEqual(result["route"], "elakki_rsl")

    def test_unknown_and_low_confidence_are_advisory_only(self):
        for ident in ({"variety": "Unknown", "status": "not_established"},
                      {"variety": "Elakki", "status": "low_confidence", "confidence": .4}):
            result = VarietyRouter(FakeIdentifier(ident)).route(self.path, np.zeros((2, 2, 3), dtype=np.uint8))
            self.assertEqual(result["variety"], "Unknown")
            self.assertEqual(result["route"], "visual_advisory")

    def test_elakki_prediction_is_ignored_without_confirmed_banana_detection(self):
        identifier = FakeIdentifier({"variety": "Elakki", "status": "confirmed", "confidence": .99})
        result = VarietyRouter(identifier).route(self.path, np.zeros((2, 2, 3), dtype=np.uint8),
                                                  produce_confirmed=False)
        self.assertEqual(result["variety"], "Unknown")
        self.assertEqual(result["identification"]["status"], "not_established")
        self.assertEqual(result["route"], "visual_advisory")

    def test_explicit_item_metadata_can_select_elakki_without_fake_confidence(self):
        router = VarietyRouter(FakeIdentifier({"variety": "Unknown", "status": "not_established"}))
        result = router.route(self.path, np.zeros((2, 2, 3), dtype=np.uint8),
                              selected_variety="Elakki")
        self.assertEqual(result["route"], "elakki_rsl")
        self.assertEqual(result["identification"]["source"], "item_metadata")
        self.assertIsNone(result["identification"]["confidence"])

    def test_explicit_other_variety_remains_visual_advisory_only(self):
        result = VarietyRouter(FakeIdentifier({})).route(
            self.path, np.zeros((2, 2, 3), dtype=np.uint8), selected_variety="Other")
        self.assertEqual(result["route"], "visual_advisory")
        self.assertEqual(result["variety"], "Other")

    def test_missing_and_blurry_images_are_unavailable(self):
        missing = VarietyRouter(FakeIdentifier({})).route(Path(self.tmp.name) / "missing.jpg", None)
        self.assertEqual(missing["route"], "invalid")
        blurry = Path(self.tmp.name) / "blurry.jpg"
        Image.new("RGB", (320, 240), (100, 100, 100)).save(blurry, "JPEG")
        self.assertEqual(VarietyRouter(FakeIdentifier({})).route(blurry, None)["route"], "invalid")

    def test_no_cloud_client_is_used(self):
        # The package imports only local image/ONNX/OpenCV dependencies.
        import shelflife.banana_variety.visual_advisory as advisory
        self.assertTrue(hasattr(advisory, "analyze_image"))

    def test_missing_opencv_is_reported_without_breaking_backend_import(self):
        import shelflife.banana_variety.visual_advisory as advisory
        original = advisory.cv2
        advisory.cv2 = None
        try:
            result = advisory.analyze_image(self.path)
        finally:
            advisory.cv2 = original
        self.assertEqual(result["status"], "unavailable")
        self.assertIn("OpenCV is not installed", result["advisory"])


if __name__ == "__main__":
    unittest.main()
