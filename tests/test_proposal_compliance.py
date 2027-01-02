"""Tests verifying strict alignment with Proposal (16 Dec 2026) procedures."""

from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

import numpy as np
import yaml

from src.cognitive_control.lexical_verifier import LexicalVerifier
from src.evaluation.compliance_metrics import compute_cohens_kappa, evaluate_batch_compliance
from src.evaluation.resource_profiler import ResourceProfiler
from src.modular_pipeline.fact_fusion import FactFusionEngine
from src.modular_pipeline.object_detector import DiagramObjectDetector, letterbox_padding

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestProposalCompliance(unittest.TestCase):
    def test_longest_match_first_uraikan_hubungan(self) -> None:
        text = "Pertanyaan: Uraikan hubungan antara arus dan tegangan pada gambar!\nKunci Jawaban Singkat: Berbanding lurus"
        res_c2 = LexicalVerifier.verify(text, "C2")
        self.assertFalse(res_c2["is_valid"])
        self.assertEqual(res_c2["detected_level"], "C4")

        res_c4 = LexicalVerifier.verify(text, "C4")
        self.assertTrue(res_c4["is_valid"])
        self.assertEqual(res_c4["matched_kko"], "uraikan hubungan")

    def test_earliest_position_beats_later_longer_verb(self) -> None:
        text = "Pertanyaan: Evaluasilah elemen tersebut beserta bukti identifikasi dari grafik!"
        res = LexicalVerifier.verify(text, "C5")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["matched_kko"], "evaluasilah")

    def test_interrogative_openers_rejected(self) -> None:
        for q in (
            "Pertanyaan: Mengapa lampu L1 padam jika sakelar dibuka?",
            "Pertanyaan: Bagaimana alur reaksi terang terjadi?",
            "Pertanyaan: Apa akibat jika hambatan diperbesar?",
        ):
            res = LexicalVerifier.verify(q, "C4")
            self.assertFalse(res["is_valid"], q)

    def test_multiline_question_and_think_tags(self) -> None:
        raw = (
            "<think>Pertimbangkan hukum Ohm dulu.</think>\n"
            "Pertanyaan:\n"
            "Berdasarkan gambar rangkaian tersebut,\n"
            "analisislah pengaruh membuka sakelar S1 terhadap lampu L2!\n\n"
            "Kunci Jawaban Singkat:\nLampu L2 padam."
        )
        res = LexicalVerifier.verify(raw, "C4")
        self.assertTrue(res["is_valid"])
        self.assertEqual(res["matched_kko"], "analisislah")
        self.assertIn("lampu L2", res["question_stem"])

    def test_bgr_no_channel_swap_in_cv_modules(self) -> None:
        det_src = (ROOT_DIR / "src" / "modular_pipeline" / "object_detector.py").read_text(encoding="utf-8")
        ocr_src = (ROOT_DIR / "src" / "modular_pipeline" / "ocr_extractor.py").read_text(encoding="utf-8")
        self.assertNotIn("COLOR_BGR2RGB", det_src)
        self.assertNotIn("COLOR_BGR2RGB", ocr_src)

    def test_c3_biologi_kimia_uses_tentukan_not_forced_hitunglah(self) -> None:
        from src.modular_pipeline.text_llm_generator import ModularTextLLMGenerator
        from src.vlm_pipeline.vlm_prompts import build_vlm_prompt

        pa = ModularTextLLMGenerator().build_modular_prompt("C3", "fakta", "Biologi")
        pb = build_vlm_prompt("C3", "Kimia", use_cog_cot=False)
        self.assertIn("'Tentukan'", pa)
        self.assertIn("'terapkan'", pa)
        self.assertIn("'Tentukan'", pb)
        self.assertIn("'terapkan'", pb)

    def test_cr_kko_iter1_vs_final_and_kappa(self) -> None:
        batch = [
            {
                "bloom_level": "C4",
                "question_stem": "Analisislah perubahan arus jika sakelar dibuka!",
                "total_iterations": 2,
                "status": "CONVERGED_SUCCESS",
                "history": [{"is_valid": False}, {"is_valid": True}],
            },
            {
                "bloom_level": "C1",
                "question_stem": "Sebutkan nama organel A!",
                "total_iterations": 1,
                "status": "CONVERGED_SUCCESS",
                "history": [{"is_valid": True}],
            },
        ]
        comp = evaluate_batch_compliance(batch)
        self.assertEqual(comp["cr_kko_iter1_percent"], 50.0)
        self.assertEqual(comp["cr_kko_percent"], 100.0)
        self.assertEqual(comp["fallback_count"], 0)

        kp = compute_cohens_kappa([5, 4, 2, 1], [4, 5, 3, 2])
        self.assertEqual(kp["raw_agreement_percent"], 100.0)
        self.assertEqual(kp["cohens_kappa"], 1.0)

    def test_fact_fusion_unknown_and_spatial_graph(self) -> None:
        engine = FactFusionEngine(conf_threshold=0.45)
        fused = engine.fuse(
            1000,
            1000,
            [{"bbox": [100, 100, 400, 400], "label": "resistor", "confidence": 0.9}],
            [
                {"bbox": [150, 150, 200, 200], "text": "10 ohm", "confidence": 0.95},
                {"bbox": [600, 600, 700, 650], "text": "xyz", "confidence": 0.2},
            ],
            domain="Fisika",
        )
        self.assertEqual(fused["metadata"]["unknown_count"], 1)
        self.assertGreaterEqual(fused["metadata"]["spatial_graph_nodes"], 3)
        self.assertGreaterEqual(fused["metadata"]["spatial_graph_edges"], 1)
        ctx = engine.to_prompt_context(fused)
        self.assertIn("unknown", ctx)

    def test_yolo_physics_gate_and_letterbox(self) -> None:
        self.assertTrue(DiagramObjectDetector._is_physics_domain("Fisika"))
        self.assertFalse(DiagramObjectDetector._is_physics_domain("Biologi"))
        self.assertFalse(DiagramObjectDetector._is_physics_domain("Kimia"))
        self.assertFalse(DiagramObjectDetector._is_physics_domain("Matematika"))

        img = np.zeros((300, 600, 3), dtype=np.uint8)
        padded, scale, pad_x, pad_y = letterbox_padding(img, size=640)
        self.assertEqual(padded.shape, (640, 640, 3))
        self.assertAlmostEqual(scale, 640 / 600, places=3)
        self.assertEqual(pad_x, 0)
        self.assertGreater(pad_y, 0)

    def test_nvml_or_smi_vram_readable(self) -> None:
        vram = ResourceProfiler.get_gpu_vram_mb()
        self.assertIsInstance(vram, float)
        self.assertGreaterEqual(vram, 0.0)

    @unittest.skipUnless((ROOT_DIR / "data" / "circuit_yolo" / "data.yaml").exists(), "YOLO data absent.")
    def test_circuit_yolo_10_active_classes_and_portable_yaml(self) -> None:
        cfg = yaml.safe_load((ROOT_DIR / "data" / "circuit_yolo" / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["nc"], 10)
        self.assertEqual(len(cfg["names"]), 10)
        self.assertNotIn("transformer", cfg["names"])
        self.assertNotIn("path", cfg)

    @unittest.skipUnless((ROOT_DIR / "data" / "datasets" / "train.jsonl").exists(), "Datasets absent.")
    def test_dataset_clean_hanzi_and_proposal_counts(self) -> None:
        hz = re.compile(r"[\u4e00-\u9fff]")
        with open(ROOT_DIR / "data" / "datasets" / "train.jsonl", encoding="utf-8") as fh:
            tr = [json.loads(l) for l in fh]
        with open(ROOT_DIR / "data" / "datasets" / "val.jsonl", encoding="utf-8") as fh:
            va = [json.loads(l) for l in fh]
        self.assertEqual(len(tr), 2627)
        self.assertEqual(len(va), 442)
        for r in tr + va:
            self.assertIsNone(hz.search(r["question"]), r["id"])
            self.assertIsNone(hz.search(r["answer"]), r["id"])
            if r["source_dataset"] not in ("sibi_kurmer", "osn_2025"):
                self.assertTrue(r["answer"].strip(), r["id"])

    def test_vlm_image_resize_caps_pixels_and_preserves_aspect(self):
        import base64
        import io
        import tempfile
        from PIL import Image
        from src.vlm_pipeline.ollama_vlm import OllamaVLMEngine

        engine = OllamaVLMEngine()
        with tempfile.TemporaryDirectory() as tmp:
            big_path = Path(tmp) / "big_rgba.png"
            small_path = Path(tmp) / "small_rgb.png"
            Image.new("RGBA", (2048, 1024), (0, 255, 0, 128)).save(big_path)
            Image.new("RGB", (400, 300), (255, 255, 255)).save(small_path)

            big_b64 = engine._encode_image_to_base64(str(big_path))
            with Image.open(io.BytesIO(base64.b64decode(big_b64))) as out_big:
                self.assertEqual(out_big.mode, "RGB")
                self.assertLessEqual(out_big.size[0] * out_big.size[1], engine.MAX_IMAGE_PIXELS)
                self.assertAlmostEqual(out_big.size[0] / out_big.size[1], 2.0, delta=0.02)

            small_b64 = engine._encode_image_to_base64(str(small_path))
            with Image.open(io.BytesIO(base64.b64decode(small_b64))) as out_small:
                self.assertEqual(out_small.size, (400, 300))

    def test_modular_prompt_guards_generic_detector_tags(self):
        from src.modular_pipeline.text_llm_generator import ModularTextLLMGenerator

        prompt = ModularTextLLMGenerator().build_modular_prompt(
            bloom_level="C3",
            fact_context="- Entitas visual 'kurva/bangun_kompleks' dengan label: [F, f, FF, Ff, ff].",
            subject_domain="Biologi",
        )
        for tag in ("kurva/bangun_kompleks", "bangun_poligon/komponen_diagram", "persegi_panjang"):
            self.assertIn(tag, prompt)

    def test_ocr_clean_strips_cjk_keeps_latin_and_science_symbols(self):
        from src.modular_pipeline.ocr_extractor import clean_ocr_text

        self.assertEqual(clean_ocr_text("772 所 20cm α±β Ω"), "772 20 cm α±β Ω")
        self.assertEqual(clean_ocr_text("二中"), "")
        self.assertEqual(clean_ocr_text("H₂O 40mL"), "H₂O 40 mL")

    def test_benchmark_scenarios_align_b_tuned_cog_cot_with_stage3(self):
        import importlib.util

        spec_mod = importlib.util.spec_from_file_location(
            "run_comparative_benchmark", ROOT_DIR / "scripts" / "run_comparative_benchmark.py"
        )
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        sc = {s["name"]: s for s in mod.build_scenarios("a-base", "a-tuned", "b-base", "b-tuned")}
        self.assertIsNone(sc["B_base_open"].get("use_cog_cot"))
        self.assertIsNone(sc["B_base_closed"].get("use_cog_cot"))
        self.assertIs(sc["B_tuned_open"].get("use_cog_cot"), False)
        self.assertIs(sc["B_tuned_closed"].get("use_cog_cot"), False)

    def test_ocr_merge_multiline_phrases_preserves_tables(self):
        from src.modular_pipeline.ocr_extractor import merge_multiline_phrases

        items = [
            {"bbox": [10, 10, 110, 30], "text": "retikulum", "confidence": 0.95, "uncertain": False},
            {"bbox": [12, 34, 120, 54], "text": "endoplasma", "confidence": 0.93, "uncertain": False},
            {"bbox": [14, 58, 70, 78], "text": "kasar", "confidence": 0.91, "uncertain": False},
            {"bbox": [200, 10, 230, 30], "text": "Ar", "confidence": 0.98, "uncertain": False},
            {"bbox": [200, 35, 240, 55], "text": "CH4", "confidence": 0.98, "uncertain": False},
            {"bbox": [300, 10, 380, 30], "text": "0.35 mol", "confidence": 0.97, "uncertain": False},
            {"bbox": [300, 35, 380, 55], "text": "0.90 mol", "confidence": 0.97, "uncertain": False},
        ]
        merged = merge_multiline_phrases(items)
        texts = [m["text"] for m in merged]
        self.assertIn("retikulum endoplasma kasar", texts)
        self.assertIn("Ar", texts)
        self.assertIn("CH4", texts)
        self.assertIn("0.35 mol", texts)
        self.assertIn("0.90 mol", texts)

    def test_fact_fusion_emits_spatial_rows_and_graph_edges(self):
        from src.modular_pipeline.fact_fusion import FactFusionEngine

        ff = FactFusionEngine()
        fused = ff.fuse(
            image_width=1000,
            image_height=1000,
            detected_objects=[
                {"bbox": [100, 200, 250, 350], "label": "resistor", "confidence": 0.9, "source": "yolo"},
                {"bbox": [280, 200, 430, 350], "label": "resistor", "confidence": 0.88, "source": "yolo"},
            ],
            extracted_texts=[
                {"bbox": [120, 150, 180, 185], "text": "4R", "confidence": 0.95, "uncertain": False},
                {"bbox": [310, 150, 370, 185], "text": "3R", "confidence": 0.95, "uncertain": False},
                {"bbox": [120, 450, 180, 485], "text": "P", "confidence": 0.95, "uncertain": False},
                {"bbox": [310, 450, 370, 485], "text": "Q", "confidence": 0.95, "uncertain": False},
            ],
            domain="Fisika",
        )
        ctx = ff.to_prompt_context(fused)
        self.assertIn("Tata Letak Baris Label:", ctx)
        self.assertIn("Baris 1: 4R | 3R", ctx)
        self.assertIn("Baris 2: P | Q", ctx)
        self.assertIn("Relasi Spasial Antar-Entitas (Graf):", ctx)
        self.assertIn("berdekatan", ctx)

    def test_object_detector_hue_naming_and_frame_neutralization(self):
        import tempfile
        import cv2
        import numpy as np
        from src.modular_pipeline.object_detector import DiagramObjectDetector

        self.assertEqual(DiagramObjectDetector._hue_to_color_name(60), "hijau")
        self.assertEqual(DiagramObjectDetector._hue_to_color_name(110), "biru")
        self.assertEqual(DiagramObjectDetector._hue_to_color_name(2), "merah")

        det = DiagramObjectDetector(yolo_model_path=None)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "framed.png"
            canvas = np.full((400, 400, 3), 255, dtype=np.uint8)
            cv2.rectangle(canvas, (10, 10), (390, 390), (0, 0, 0), 3)
            cv2.imwrite(str(p), canvas)
            objs = det.detect_entities(str(p), subject_domain="Kimia")
            self.assertTrue(any(o["label"] == "bingkai_diagram" for o in objs))

    def test_notebooks_qlora_hardening_settings(self):
        for nb_name in ("notebooks/02_train_qlora_qwen3_4b.ipynb", "notebooks/03_train_qlora_qwen3_vl_4b.ipynb"):
            src = (ROOT_DIR / nb_name).read_text(encoding="utf-8")
            for kw in ("paged_adamw_8bit", "use_reentrant", "greater_is_better", "use_cache = False"):
                self.assertIn(kw, src, f"{kw} missing in {nb_name}")
        nb03_src = (ROOT_DIR / "notebooks/03_train_qlora_qwen3_vl_4b.ipynb").read_text(encoding="utf-8")
        self.assertIn("ASST_MARKER", nb03_src)

    def test_export_lora_to_ollama_modelfiles(self):
        import importlib.util
        import tempfile

        spec_mod = importlib.util.spec_from_file_location(
            "export_lora_to_ollama", ROOT_DIR / "scripts" / "export_lora_to_ollama.py"
        )
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            g1 = Path(tmp) / "m.gguf"
            g2 = Path(tmp) / "mmproj.gguf"
            g1.write_bytes(b"gguf")
            g2.write_bytes(b"mmproj")
            mf_a = mod.build_modelfile("A", g1, None)
            self.assertIn("PARAMETER stop <|im_end|>", mf_a)
            mf_b = mod.build_modelfile("B", g1, g2)
            self.assertIn("RENDERER qwen3-vl-instruct", mf_b)
            self.assertIn("PARSER qwen3-vl-instruct", mf_b)
            self.assertEqual(mf_b.count("FROM "), 2)

    def test_load_bgr_image_composites_transparent_rgba_to_white(self):
        import tempfile
        import cv2
        import numpy as np
        from src.modular_pipeline.ocr_extractor import load_bgr_image

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "transparent.png"
            bgra = np.zeros((40, 40, 4), dtype=np.uint8)  # transparan penuh (alpha=0)
            bgra[10:20, 10:20] = [0, 0, 0, 255]  # piksel hitam solid
            cv2.imwrite(str(p), bgra)

            bgr = load_bgr_image(str(p))
            self.assertEqual(bgr.shape, (40, 40, 3))
            self.assertTrue((bgr[0, 0] == [255, 255, 255]).all())
            self.assertTrue((bgr[15, 15] == [0, 0, 0]).all())

    def test_c5_prompts_guide_indonesian_science_style_and_keep_no_answer_needle(self):
        from src.modular_pipeline.text_llm_generator import ModularTextLLMGenerator
        from src.vlm_pipeline.vlm_prompts import build_vlm_prompt

        needle = "\n\nKunci Jawaban Singkat:\n[Tuliskan poin jawaban benar di sini]"
        for lv in ("C1", "C2", "C3", "C4", "C5"):
            pa = ModularTextLLMGenerator().build_modular_prompt(lv, "fakta", "Fisika")
            pb = build_vlm_prompt(lv, "Fisika", use_cog_cot=False)
            self.assertIn(needle, pa)
            self.assertIn(needle, pb)
            self.assertIn("tanpa mengarang" if lv == "C3" else "hindari diksi kaku", pa.lower())
            self.assertIn("tanpa mengarang" if lv == "C3" else "hindari diksi kaku", pb.lower())
        pa5 = ModularTextLLMGenerator().build_modular_prompt("C5", "fakta", "Kimia")
        pb5 = build_vlm_prompt("C5", "Kimia", use_cog_cot=False)
        self.assertIn("Gaya Soal Sains Indonesia", pa5)
        self.assertIn("Gaya Soal Sains Indonesia", pb5)
        self.assertIn("self-contained", pa5)
        self.assertIn("self-contained", pb5)
        self.assertNotIn("'ujilah keabsahan'", pa5)
        self.assertNotIn("'ujilah keabsahan'", pb5)

    @unittest.skipUnless((ROOT_DIR / "data" / "datasets" / "train.jsonl").exists(), "Datasets absent.")
    def test_dataset_clean_indonesian_mipa_style(self):
        rx_stiff = re.compile(r"\b(?:ketidak)?keabsahan\b|\bvaliditas\b|argumen\s+kritis", re.I)
        for rel in ("data/datasets/train.jsonl", "data/datasets/val.jsonl"):
            rows = [json.loads(l) for l in (ROOT_DIR / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
            for r in rows:
                self.assertIsNone(rx_stiff.search(r["question"]), f"Stiff C5 phrase in {rel}:{r['id']}")
                self.assertFalse(r["question"][0].islower(), f"Lowercase start in {rel}:{r['id']}")
                if r["subject"] == "Kimia" and "konsentrasi" in r["question"].lower():
                    self.assertNotRegex(r["question"].lower(), r"\bsolusi\b", f"Kimia solusi in {rel}:{r['id']}")


if __name__ == "__main__":
    unittest.main()
