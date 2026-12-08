import unittest
from types import SimpleNamespace

from src.core.model_resolver import resolve_model_name
from src.services.generation_handler import MODEL_CONFIG


class ModelResolverSizeQualityPriorityTests(unittest.TestCase):
    def test_pixel_size_does_not_override_quality_high(self):
        req = SimpleNamespace(size="1024x1024", quality="high")
        self.assertEqual(
            resolve_model_name("Nano Banana Pro", req, model_config=MODEL_CONFIG),
            "gemini-3.0-pro-image-square-4k",
        )

    def test_pixel_size_does_not_override_quality_medium(self):
        req = SimpleNamespace(
            generationConfig={"imageConfig": {"size": "1024x1792", "quality": "medium"}}
        )
        self.assertEqual(
            resolve_model_name("Nano Banana 2.1", req, model_config=MODEL_CONFIG),
            "gemini-3.1-flash-image-portrait-2k",
        )

    def test_explicit_image_size_beats_quality(self):
        req = SimpleNamespace(
            generationConfig={"imageConfig": {"imageSize": "2k", "quality": "high"}}
        )
        self.assertEqual(
            resolve_model_name("Nano Banana Pro", req, model_config=MODEL_CONFIG),
            "gemini-3.0-pro-image-landscape-2k",
        )

    def test_explicit_aspect_ratio_beats_pixel_size(self):
        req = SimpleNamespace(aspectRatio="9:16", size="1792x1024", quality="high")
        self.assertEqual(
            resolve_model_name("Nano Banana Pro", req, model_config=MODEL_CONFIG),
            "gemini-3.0-pro-image-portrait-4k",
        )

    def test_tier_token_in_size_still_works(self):
        req = SimpleNamespace(size="4k")
        self.assertEqual(
            resolve_model_name("Nano Banana Pro", req, model_config=MODEL_CONFIG),
            "gemini-3.0-pro-image-landscape-4k",
        )


if __name__ == "__main__":
    unittest.main()
