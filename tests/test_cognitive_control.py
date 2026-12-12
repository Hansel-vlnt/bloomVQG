"""Unit test untuk verifikator leksikal dan closed loop engine Taksonomi Bloom."""

import unittest
from src.cognitive_control.lexical_verifier import LexicalVerifier
from src.cognitive_control.closed_loop_engine import ClosedLoopEngine


class TestCognitiveControl(unittest.TestCase):
    def test_c1_valid(self):
        text = "Pertanyaan: Sebutkan nama organel bernomor 1 pada gambar!\nKunci Jawaban: Mitokondria"
        res = LexicalVerifier.verify(text, "C1")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["matched_kko"], "sebutkan")

    def test_c1_fail_c4(self):
        # Bertanya C4 padahal diminta C1
        text = "Pertanyaan: Analisislah perubahan arus pada rangkaian jika sakelar S2 dibuka!"
        res = LexicalVerifier.verify(text, "C1")
        self.assertFalse(res["is_valid"])
        self.assertEqual(res["detected_level"], "C4")

    def test_c4_pseudo_hots_rejected(self):
        # Pseudo-HOTS: menggunakan 'Analisislah' tetapi diikuti 'apa nama' (C1)
        text = "Pertanyaan: Analisislah apa nama bagian yang ditunjuk panah A pada gambar segitiga!"
        res = LexicalVerifier.verify(text, "C4")
        self.assertFalse(res["is_valid"])
        self.assertIn("Pseudo-HOTS", res["error_reason"])

    def test_c4_valid(self):
        text = "Pertanyaan: Analisislah apa yang akan terjadi pada lampu L1 jika sakelar S dibuka!\nKunci: Padam"
        res = LexicalVerifier.verify(text, "C4")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["matched_kko"], "analisislah")

    def test_closed_loop_engine_convergence(self):
        # Simulasi generator: iterasi 1 gagal (hanya sebutkan), iterasi 2 mematuhi feedback
        def mock_generator(feedback):
            if feedback is None:
                return "Pertanyaan: Sebutkan bagian A pada gambar segitiga!"
            else:
                return "Pertanyaan: Hitunglah luas segitiga ABC berdasarkan panjang alas dan tingginya!"

        engine = ClosedLoopEngine(max_iterations=3)
        res = engine.execute_closed_loop(mock_generator, "C3")
        self.assertEqual(res["status"], "CONVERGED_SUCCESS")
        self.assertEqual(res["total_iterations"], 2)
        self.assertEqual(res["matched_kko"], "hitunglah")


if __name__ == "__main__":
    unittest.main()
