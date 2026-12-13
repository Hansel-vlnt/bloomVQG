"""Standardize, deduplicate, and audit unified non-Kaggle STEM visual-QA pool with 0% test leakage."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent

SELF_REFLECTION_RE = re.compile(
    r"(?:apakah\s+(?:kamu|saya)\s+sudah\s+(?:mahir|bisa|menguasai|memahami)|"
    r"sudahkah\s+(?:kamu|saya)|sejauh\s+mana\s+pemahaman|\bref?leksi\b|penguatan\s+pemahaman)",
    re.IGNORECASE,
)
TEXTBOOK_NOISE_RE = re.compile(
    r"(?:\bjawab\s*:|\bpembahasan\s*:|\bbab\s+\d+\s+[A-Z]|"
    r"\d+\s+(?:kimia|fisika|biologi|matematika)\s+untuk\s+sm[ap])",
    re.IGNORECASE,
)

# Classify SMP IPA & AI2D into Biologi / Fisika / Kimia by highest keyword hit count
BIO_KW = re.compile(
    r"\b(sel|organel|mitokondria|kloroplas|jantung|paru|pernapasan|pencernaan|ginjal|kulit|ekosistem|"
    r"rantai makanan|jaring|biosfer|gen|dna|kromosom|enzim|hormon|tumbuhan|bunga|daun|akar|saraf|"
    r"cell|plant|leaf|flower|food web|food chain|predator|prey|organism|animal|heart|lung|"
    r"brain|digest|organ|photosynthesis|ecosystem|consumer|producer|decomposer|life cycle|larva|insect)\b",
    re.IGNORECASE,
)
CHEM_KW = re.compile(
    r"\b(atom|elektron|proton|neutron|molekul|ion|ikatan|asam|basa|ph|reaksi kimia|entalpi|"
    r"molar|titrasi|elektrolisis|larutan|senyawa|unsur|koloid|laju reaksi|"
    r"electron|proton|neutron|molecule|element|periodic|acid|base|beaker|flask|reaction|compound|mixture)\b",
    re.IGNORECASE,
)
PHY_KW = re.compile(
    r"\b(gaya|vektor|kecepatan|percepatan|hukum newton|energi|usaha|daya|kalor|listrik|"
    r"rangkaian|hambatan|ohm|tegangan|arus listrik|magnet|lensa|cermin|optik|gelombang|bunyi|cahaya|katrol|"
    r"circuit|battery|bulb|resistor|switch|magnet|force|gravity|friction|prism|light|mirror|lens|wave|pulley|lever|gear|volt|current|pendulum)\b",
    re.IGNORECASE,
)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    g = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(g)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for b in diff.flatten():
        val = (val << 1) | int(b)
    return val


def standardize_image(raw_img: Image.Image) -> tuple[Image.Image, float]:
    """Composite onto white RGB canvas and guarantee >=300 px shortest side via undistorted scale + white padding."""
    if raw_img.mode in ("RGBA", "LA") or ("transparency" in raw_img.info):
        bg = Image.new("RGB", raw_img.size, (255, 255, 255))
        rgba = raw_img.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[3])
        im = bg
    else:
        im = raw_img.convert("RGB")
    w, h = im.size
    if min(w, h) < 300:
        scale = min(300.0 / min(w, h), 1024.0 / max(w, h))
        if scale > 1.0:
            im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
    if min(im.width, im.height) < 300:
        cw, ch = max(300, im.width), max(300, im.height)
        canvas = Image.new("RGB", (cw, ch), (255, 255, 255))
        canvas.paste(im, ((cw - im.width) // 2, (ch - im.height) // 2))
        im = canvas
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return im, sharpness


def classify_science_subject(text: str) -> str | None:
    scores = {
        "Biologi": len(BIO_KW.findall(text)),
        "Kimia": len(CHEM_KW.findall(text)),
        "Fisika": len(PHY_KW.findall(text)),
    }
    best_subj, best_cnt = max(scores.items(), key=lambda kv: kv[1])
    if best_cnt == 0:
        return None
    # Tie-break prefers Biologi -> Fisika -> Kimia for general school science phrasing
    return best_subj


def is_locked_leak(
    sha: str,
    dh: int,
    blocked_sha: set[str],
    blocked_dhash: list[int],
    max_hamming: int = 6,
) -> bool:
    if sha in blocked_sha:
        return True
    for bdh in blocked_dhash:
        if (dh ^ bdh).bit_count() <= max_hamming:
            return True
    return False


def image_from_parquet_cell(cell: Any) -> Image.Image | None:
    if cell is None:
        return None
    if isinstance(cell, list) or isinstance(cell, np.ndarray):
        if len(cell) == 0:
            return None
        cell = cell[0]
    b = cell["bytes"] if isinstance(cell, dict) and "bytes" in cell else cell
    if not isinstance(b, (bytes, bytearray)):
        return None
    return Image.open(io.BytesIO(b))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deduplicated zero-leakage multi-source STEM visual-QA pool.")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "processed" / "unified_pool")
    parser.add_argument("--lock-manifest", type=Path, default=ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json")
    args = parser.parse_args()

    out_dir = args.out_dir
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    locked = json.loads(args.lock_manifest.read_text(encoding="utf-8"))
    blocked_sha = set(locked["blocked_sha256"])
    blocked_dhash = [int(h, 16) for h in locked["blocked_dhashes_hex"]]
    locked_pages = {(r["source_book_slug"], int(r["page"])) for r in locked["records"]}

    seen_dhashes: dict[int, tuple[str, int]] = {}  # dhash -> (std_image_path, sha)
    records: list[dict[str, Any]] = []
    skipped = Counter()

    def register_image(
        raw_im: Image.Image,
        src_tag: str,
        min_orig_side: int = 120,
        max_aspect: float = 2.8,
    ) -> tuple[str, str, int, int, int] | None:
        ow, oh = raw_im.size
        if min(ow, oh) < min_orig_side:
            skipped[f"{src_tag}:too_small"] += 1
            return None
        aspect = max(ow, oh) / max(1, min(ow, oh))
        if aspect > max_aspect:
            skipped[f"{src_tag}:extreme_aspect"] += 1
            return None
        std_im, sharp = standardize_image(raw_im)
        if sharp < 35.0:
            skipped[f"{src_tag}:blurry_or_blank"] += 1
            return None
        buf = io.BytesIO()
        std_im.save(buf, format="PNG", optimize=True)
        png_bytes = buf.getvalue()
        sha = hashlib.sha256(png_bytes).hexdigest()
        dh = compute_dhash(std_im)
        if is_locked_leak(sha, dh, blocked_sha, blocked_dhash, max_hamming=6):
            skipped[f"{src_tag}:test_leak_blocked"] += 1
            return None
        # Deduplicate across pool by Hamming dHash <= 4
        for prev_dh, (prev_path, prev_sha) in seen_dhashes.items():
            if sha == prev_sha or (dh ^ prev_dh).bit_count() <= 4:
                return prev_path, prev_sha, std_im.width, std_im.height, prev_dh
        fname = f"{src_tag}_{sha[:16]}.png"
        fpath = img_dir / fname
        if not fpath.exists():
            fpath.write_bytes(png_bytes)
        rel_path = fpath.relative_to(ROOT_DIR).as_posix()
        seen_dhashes[dh] = (rel_path, sha)
        return rel_path, sha, std_im.width, std_im.height, dh

    # 1. SIBI Curated (native Indonesian)
    sibi_pairs_path = ROOT_DIR / "data" / "processed" / "sibi_curated" / "visual_qa_pairs.jsonl"
    for idx, line in enumerate(open(sibi_pairs_path, encoding="utf-8")):
        row = json.loads(line)
        q_txt = " ".join(row.get("question_text", "").split())
        if len(q_txt) < 28 or SELF_REFLECTION_RE.search(q_txt) or TEXTBOOK_NOISE_RE.search(q_txt):
            skipped["sibi:noise_or_reflection"] += 1
            continue
        if (row.get("book_slug"), int(row.get("page", 0))) in locked_pages:
            skipped["sibi:locked_page_blocked"] += 1
            continue
        subj = row.get("subject_group", "")
        if subj == "IPA":
            subj = classify_science_subject(f"{row.get('caption','')} {q_txt}") or ""
        if subj not in ("Biologi", "Fisika", "Kimia", "Matematika"):
            skipped["sibi:unmapped_subject"] += 1
            continue
        img_p = ROOT_DIR / row["image_path"]
        if not img_p.exists():
            continue
        src_sha = hashlib.sha256(img_p.read_bytes()).hexdigest()
        if src_sha in blocked_sha:
            skipped["sibi:test_leak_blocked"] += 1
            continue
        with Image.open(img_p) as im:
            reg = register_image(im, "sibi", min_orig_side=240)
        if not reg:
            continue
        std_path, sha, w, h, dh = reg
        records.append({
            "source_dataset": f"sibi_{row.get('source','')}",
            "source_split": "train",
            "source_id": f"sibi_{idx:05d}",
            "language": "id",
            "subject": subj,
            "image_path": std_path,
            "image_sha256": sha,
            "dhash_hex": f"{dh:016x}",
            "width": w,
            "height": h,
            "original_question": q_txt,
            "original_answer": "",
            "original_explanation": f"Caption: {row.get('caption','')}",
            "sibi_bloom_kko": row.get("detected_bloom_kko"),
            "pairing_tier": row.get("pairing_tier"),
        })

    # 2. ScienceQA-IMG (grade >= 6 biology/physics/chemistry)
    sq_topic_map = {"biology": "Biologi", "physics": "Fisika", "chemistry": "Kimia"}
    for sp, fn in [("train", "train_00.parquet"), ("val", "validation_00.parquet")]:
        df = pq.read_table(ROOT_DIR / "data" / "hf_raw" / "scienceqa" / "default" / fn).to_pandas()
        sub = df[(df["subject"] == "natural science") & (df["grade"].isin([f"grade{i}" for i in range(6, 13)])) & (df["topic"].isin(sq_topic_map))]
        for ridx, row in sub.iterrows():
            im = image_from_parquet_cell(row["image"])
            if im is None:
                continue
            reg = register_image(im, "sqa", min_orig_side=120)
            if not reg:
                continue
            std_path, sha, w, h, dh = reg
            choices = list(row["choices"]) if row["choices"] is not None else []
            ans_idx = int(row["answer"])
            ans_txt = str(choices[ans_idx]) if 0 <= ans_idx < len(choices) else str(row["answer"])
            records.append({
                "source_dataset": "scienceqa",
                "source_split": sp,
                "source_id": f"sqa_{sp}_{ridx}",
                "language": "en",
                "subject": sq_topic_map[row["topic"]],
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "width": w,
                "height": h,
                "original_question": str(row["question"]).strip(),
                "original_answer": ans_txt.strip(),
                "original_explanation": (str(row["solution"] or "") + " " + str(row["lecture"] or "")).strip()[:600],
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
            })

    # 3. MMMU (Biology, Chemistry, Physics, Math; single-image; valid answer)
    mmmu_map = {"Biology": "Biologi", "Chemistry": "Kimia", "Physics": "Fisika", "Math": "Matematika"}
    for cfg, subj in mmmu_map.items():
        for pf_path in sorted((ROOT_DIR / "data" / "hf_raw" / "mmmu" / cfg).glob("*.parquet")):
            sp_tag = "val" if "validation" in pf_path.stem else "train"
            df = pq.read_table(pf_path).to_pandas()
            ok = df[df["image_2"].isna() & ~df["answer"].isin(["?", "", None]) & df["image_1"].notna()]
            for _, row in ok.iterrows():
                im = image_from_parquet_cell(row["image_1"])
                if im is None:
                    continue
                reg = register_image(im, "mmmu", min_orig_side=75, max_aspect=8.5)
                if not reg:
                    continue
                std_path, sha, w, h, dh = reg
                q_clean = re.sub(r"<image\s*\d*>", "", str(row["question"])).strip()
                ans_raw = str(row["answer"]).strip()
                if str(row["question_type"]) == "multiple-choice" and len(ans_raw) == 1 and "A" <= ans_raw <= "H":
                    try:
                        opts_raw = row["options"]
                        opts = eval(opts_raw) if isinstance(opts_raw, str) else list(opts_raw)
                        oi = ord(ans_raw) - ord("A")
                        if 0 <= oi < len(opts):
                            ans_raw = str(opts[oi]).strip()
                    except Exception:
                        pass
                records.append({
                    "source_dataset": "mmmu",
                    "source_split": sp_tag,
                    "source_id": str(row["id"]),
                    "language": "en",
                    "subject": subj,
                    "image_path": std_path,
                    "image_sha256": sha,
                    "dhash_hex": f"{dh:016x}",
                    "width": w,
                    "height": h,
                    "original_question": q_clean,
                    "original_answer": ans_raw,
                    "original_explanation": str(row["explanation"] or "").strip()[:600],
                    "sibi_bloom_kko": None,
                    "pairing_tier": "benchmark_verified",
                })

    # 4. Geometry3K (Matematika open-ended geometry)
    for sp, fn in [("train", "train_00.parquet"), ("val", "validation_00.parquet")]:
        df = pq.read_table(ROOT_DIR / "data" / "hf_raw" / "geometry3k" / "default" / fn).to_pandas()
        for ridx, row in df.iterrows():
            im = image_from_parquet_cell(row["images"])
            if im is None:
                continue
            reg = register_image(im, "g3k", min_orig_side=120)
            if not reg:
                continue
            std_path, sha, w, h, dh = reg
            prob = re.sub(r"<image>", "", str(row["problem"])).strip()
            records.append({
                "source_dataset": "geometry3k",
                "source_split": sp,
                "source_id": f"g3k_{sp}_{ridx}",
                "language": "en",
                "subject": "Matematika",
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "width": w,
                "height": h,
                "original_question": prob,
                "original_answer": str(row["answer"]).strip(),
                "original_explanation": "",
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
            })

    # 5. AI2D (science diagrams with meaningful non-letter options)
    for shard_idx, pf_path in enumerate(sorted((ROOT_DIR / "data" / "hf_raw" / "ai2d" / "default").glob("*.parquet"))):
        df = pq.read_table(pf_path).to_pandas()
        for ridx, row in df.iterrows():
            opts = [str(o).strip() for o in (row["options"] if row["options"] is not None else [])]
            if not opts or all(len(o) <= 2 for o in opts):
                skipped["ai2d:letter_only_opts"] += 1
                continue
            q_txt = str(row["question"]).strip()
            subj = classify_science_subject(f"{q_txt} {' '.join(opts)}")
            if subj not in ("Biologi", "Fisika", "Kimia"):
                skipped["ai2d:ambiguous_subject"] += 1
                continue
            im = image_from_parquet_cell(row["image"])
            if im is None:
                continue
            reg = register_image(im, "ai2d", min_orig_side=140)
            if not reg:
                continue
            std_path, sha, w, h, dh = reg
            ans_idx = int(row["answer"])
            ans_txt = opts[ans_idx] if 0 <= ans_idx < len(opts) else str(row["answer"])
            records.append({
                "source_dataset": "ai2d",
                "source_split": "train",
                "source_id": f"ai2d_{shard_idx}_{ridx}",
                "language": "en",
                "subject": subj,
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "width": w,
                "height": h,
                "original_question": q_txt,
                "original_answer": ans_txt,
                "original_explanation": "",
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
            })

    # Final leakage assertion across the ENTIRE output pool
    for rec in records:
        dh_int = int(rec["dhash_hex"], 16)
        assert not is_locked_leak(rec["image_sha256"], dh_int, blocked_sha, blocked_dhash, max_hamming=6), (
            f"LEAKAGE DETECTED on {rec['source_id']}"
        )

    out_jsonl = out_dir / "unified_raw_pool.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_subj_src: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    uniq_imgs_by_subj: dict[str, set[str]] = defaultdict(set)
    for r in records:
        by_subj_src[r["subject"]][r["source_dataset"]] += 1
        uniq_imgs_by_subj[r["subject"]].add(r["image_sha256"])

    report = {
        "total_pairs": len(records),
        "total_unique_images": len({r["image_sha256"] for r in records}),
        "leakage_vs_32_test_locked": 0,
        "by_subject_total": dict(Counter(r["subject"] for r in records)),
        "unique_images_by_subject": {k: len(v) for k, v in uniq_imgs_by_subj.items()},
        "by_subject_and_source": {k: dict(v) for k, v in by_subj_src.items()},
        "by_language": dict(Counter(r["language"] for r in records)),
        "skipped": dict(skipped),
    }
    (out_dir / "unified_pool_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
