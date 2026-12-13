"""Integrity checks for locked test images, test reference pairs, and zero-leakage dataset splits."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from PIL import Image

from src.cognitive_control.lexical_verifier import LexicalVerifier

ROOT_DIR = Path(__file__).resolve().parent.parent
TEST_MANIFEST = ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json"
TEST_REF = ROOT_DIR / "data" / "test_locked" / "test_reference_160.jsonl"
TRAIN_PATH = ROOT_DIR / "data" / "datasets" / "train.jsonl"
VAL_PATH = ROOT_DIR / "data" / "datasets" / "val.jsonl"


class TestDatasetIntegrity(unittest.TestCase):
    @unittest.skipUnless(TEST_MANIFEST.exists(), "Locked local test manifest not staged.")
    def test_locked_test_images_valid_and_disjoint(self) -> None:
        manifest = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_images"], 32)
        self.assertEqual(manifest["subject_counts"], {"BIO": 8, "FIS": 8, "KIM": 8, "MAT": 8})

        dhashes = []
        for rec in manifest["records"]:
            img_p = ROOT_DIR / rec["locked_image_path"]
            if not img_p.exists():
                self.skipTest("Locked test image binaries omitted in clone.")
            with Image.open(img_p) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreaterEqual(min(im.size), 300)
            dh = int(rec["dhash_hex"], 16)
            for prev in dhashes:
                self.assertGreater((dh ^ prev).bit_count(), 6)
            dhashes.append(dh)

    @unittest.skipUnless(TEST_REF.exists(), "Hold-out test reference file not staged.")
    def test_reference_160_lexically_valid(self) -> None:
        with open(TEST_REF, encoding="utf-8") as fh:
            rows = [json.loads(ln) for ln in fh]
        self.assertEqual(len(rows), 160)
        for row in rows:
            res = LexicalVerifier.verify(row["question"], row["bloom_level"])
            self.assertTrue(res["is_valid"], f"Failed {row['id']}: {res.get('error_reason')}")

    @unittest.skipUnless(TRAIN_PATH.exists() and VAL_PATH.exists() and TEST_MANIFEST.exists(), "Dataset splits not finalized.")
    def test_zero_leakage_across_splits(self) -> None:
        manifest = json.loads(TEST_MANIFEST.read_text(encoding="utf-8"))
        blocked_sha = set(manifest["blocked_sha256"])
        blocked_dh = [int(h, 16) for h in manifest["blocked_dhashes_hex"]]

        with open(TRAIN_PATH, encoding="utf-8") as fh:
            train_rows = [json.loads(ln) for ln in fh]
        with open(VAL_PATH, encoding="utf-8") as fh:
            val_rows = [json.loads(ln) for ln in fh]
        train_shas = {r["image_sha256"] for r in train_rows}
        val_shas = {r["image_sha256"] for r in val_rows}

        self.assertTrue(train_shas.isdisjoint(val_shas))
        self.assertTrue(train_shas.isdisjoint(blocked_sha))
        self.assertTrue(val_shas.isdisjoint(blocked_sha))

        for row in train_rows + val_rows:
            dh = int(row["dhash_hex"], 16)
            self.assertTrue(all((dh ^ bdh).bit_count() > 6 for bdh in blocked_dh))
            res = LexicalVerifier.verify(row["question"], row["bloom_level"])
            self.assertTrue(res["is_valid"], f"Failed {row['id']}: {res.get('error_reason')}")


if __name__ == "__main__":
    unittest.main()
