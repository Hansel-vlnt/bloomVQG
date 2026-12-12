"""Unit test untuk Fact Fusion Engine."""

import unittest
from src.modular_pipeline.fact_fusion import FactFusionEngine


class TestFactFusion(unittest.TestCase):
    def setUp(self):
        self.engine = FactFusionEngine(proximity_threshold=300.0)

    def test_normalize_box(self):
        norm = self.engine.normalize_box([100, 200, 300, 400], 1000, 1000)
        self.assertEqual(norm, [100, 200, 300, 400])

        norm2 = self.engine.normalize_box([50, 100, 150, 200], 500, 500)
        self.assertEqual(norm2, [100, 200, 300, 400])

    def test_proximity_fusion(self):
        objects = [
            {"bbox": [100, 100, 500, 500], "label": "segitiga", "confidence": 0.99}
        ]
        texts = [
            {"bbox": [120, 120, 180, 150], "text": "Alas = 12 cm"}
        ]
        res = self.engine.fuse(1000, 1000, objects, texts, domain="Matematika/Geometri")
        self.assertEqual(res["metadata"]["total_objects"], 1)
        self.assertEqual(res["metadata"]["total_text_labels"], 1)
        self.assertEqual(res["text_annotations"][0]["target_object"], "obj_1")
        self.assertIn("Alas = 12 cm", res["visual_entities"][0]["associated_labels"])

    def test_to_prompt_context(self):
        objects = [{"bbox": [50, 50, 200, 200], "label": "lingkaran"}]
        texts = [{"bbox": [60, 60, 100, 80], "text": "r = 7 cm"}]
        res = self.engine.fuse(1000, 1000, objects, texts)
        prompt_txt = self.engine.to_prompt_context(res)
        self.assertIn("FAKTA VISUAL TERVERIFIKASI", prompt_txt)
        self.assertIn("r = 7 cm", prompt_txt)


if __name__ == "__main__":
    unittest.main()
