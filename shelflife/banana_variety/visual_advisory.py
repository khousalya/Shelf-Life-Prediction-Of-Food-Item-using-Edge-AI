"""Lightweight visual observations; not a freshness, safety, or RSL model."""
from __future__ import annotations

from pathlib import Path
import numpy as np

try:
    import cv2
except ImportError:  # the Windows dashboard can receive Pi results without OpenCV
    cv2 = None


def analyze_image(path: str | Path) -> dict:
    if cv2 is None:
        return {"status": "unavailable", "observations": {},
                "advisory": "Visual advisory unavailable (OpenCV is not installed)."}
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return {"status": "invalid", "observations": {}, "advisory": "Capture a clearer image."}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3)
    dark = float(np.mean((pixels[:, 2] < 55) & (pixels[:, 1] > 25)))
    brown = float(np.mean((pixels[:, 0] >= 5) & (pixels[:, 0] <= 30) &
                          (pixels[:, 1] >= 45) & (pixels[:, 2] < 190)))
    yellow = float(np.mean((pixels[:, 0] >= 18) & (pixels[:, 0] <= 42) &
                           (pixels[:, 1] >= 55) & (pixels[:, 2] >= 80)))
    quality = "poor" if blur < 35 else "acceptable"
    observations = {"image_quality": quality, "blur_score": round(blur, 2),
                    "dark_region_fraction": round(dark, 4),
                    "brown_region_fraction": round(brown, 4),
                    "yellow_region_fraction": round(yellow, 4),
                    "visible_colour": "yellow-dominant" if yellow >= .20 else "mixed/unclear",
                    "brown_regions": "detected" if brown >= .08 else "not prominent"}
    if quality == "poor":
        advisory = "Image quality is poor; capture a clearer image."
    elif brown >= .08 or dark >= .20:
        advisory = "Visible brown or dark regions detected; inspect for spoilage."
    else:
        advisory = "Consume soon, subject to physical inspection."
    return {"status": "ok", "observations": observations, "advisory": advisory}
