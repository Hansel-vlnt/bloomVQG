"""Unit test untuk framework evaluasi NLP dan Compliance Metrics."""

import unittest
from src.evaluation.nlp_metrics import compute_bleu, compute_rouge_l, compute_distinct
from src.evaluation.compliance_metrics import evaluate_batch_compliance


class TestEvaluationMetrics(unittest.TestCase):
    def test_bleu(self):
        cand = "hitunglah luas daerah segitiga siku-siku tersebut"
        ref = "hitunglah luas segitiga siku-siku pada gambar"
        res = compute_bleu(cand, ref)
        self.assertGreater(res["bleu_1"], 0.5)

    def test_rouge_l(self):
        cand = "analisislah apa yang akan terjadi pada lampu jika sakelar dibuka"
        ref = "analisislah apa yang terjadi pada lampu jika sakelar diputus"
        res = compute_rouge_l(cand, ref)
        self.assertGreater(res["rouge_l_f1"], 0.7)

    def test_distinct(self):
        texts = [
            "sebutkan nama komponen a",
            "sebutkan nama bagian b",
            "hitunglah luas segitiga c"
        ]
        res = compute_distinct(texts)
        self.assertGreater(res["distinct_1"], 0.5)
        self.assertGreater(res["distinct_2"], 0.6)

    def test_compliance_metrics(self):
        batch = [
            {"target_level": "C1", "question_stem": "Sebutkan nama bagian A!"},
            {"target_level": "C2", "question_stem": "Jelaskan fungsi komponen B!"},
            {"target_level": "C3", "question_stem": "Sebutkan panjang sisi C!"}  # Gagal C3 (C1 verb)
        ]
        res = evaluate_batch_compliance(batch)
        self.assertEqual(res["total_samples"], 3)
        self.assertEqual(res["valid_samples"], 2)
        self.assertAlmostEqual(res["cr_kko_percent"], 66.67, places=1)


if __name__ == "__main__":
    unittest.main()
