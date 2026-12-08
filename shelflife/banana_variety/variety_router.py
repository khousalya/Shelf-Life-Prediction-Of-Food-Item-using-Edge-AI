"""Permission gate for the existing banana prediction pipeline."""
from __future__ import annotations

from pathlib import Path

from .visual_advisory import analyze_image


class VarietyRouter:
    def __init__(self, identifier):
        self.identifier = identifier

    def route(self, image_path: str | Path, pixels=None, *, produce_confirmed: bool = True,
              selected_variety: str | None = None) -> dict:
        visual = analyze_image(image_path)
        if visual["status"] == "invalid":
            return {"route": "invalid", "variety": "Unknown", "identification": {"status": "invalid"},
                    "visual_advisory": visual}
        if visual["observations"].get("image_quality") == "poor":
            return {"route": "invalid", "variety": "Unknown", "identification": {"status": "invalid", "reason": "blurry image"},
                    "visual_advisory": visual}
        if not produce_confirmed:
            ident = {"variety": "Unknown", "status": "not_established", "confidence": None,
                     "reason": "banana produce was not confirmed"}
            return {"route": "visual_advisory", "variety": "Unknown",
                    "identification": ident, "visual_advisory": visual}
        # A human-selected item label is explicit metadata, not a vision result.
        # It may unlock the experimental banana model path, but never claims a
        # cultivar classifier or cultivar-specific model validation.
        selected = (selected_variety or "").strip().casefold()
        if selected:
            name = "Elakki" if selected == "elakki" else selected.title()[:40]
            ident = {"variety": name, "status": "user_selected", "confidence": None,
                     "source": "item_metadata", "model": None}
            if selected == "elakki":
                return {"route": "elakki_rsl", "variety": "Elakki", "identification": ident,
                        "visual_advisory": visual}
            return {"route": "visual_advisory", "variety": name,
                    "identification": ident, "visual_advisory": visual}
        ident = self.identifier.identify(pixels) if pixels is not None else {"variety": "Unknown", "status": "not_established", "confidence": None}
        name = str(ident.get("variety") or "Unknown")
        if ident.get("status") == "confirmed" and name.lower() == "elakki":
            return {"route": "elakki_rsl", "variety": "Elakki", "identification": ident, "visual_advisory": visual}
        if ident.get("status") == "confirmed":
            return {"route": "visual_advisory", "variety": name, "identification": ident, "visual_advisory": visual}
        return {"route": "visual_advisory", "variety": "Unknown", "identification": ident, "visual_advisory": visual}
