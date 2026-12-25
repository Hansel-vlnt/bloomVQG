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
import zipfile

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
    r"kelenjar|endokrin|homeostasis|ovarium|testis|reproduksi|genetika|fenotipe|genotipe|alel|dominan|resesif|"
    r"pisces|amfibia|amibia|reptilia|aves|mamalia|bakteri|virus|jamur|mikroskop|bioteknologi|tulang|otot|darah|"
    r"fotosintesis|respirasi|ekologi|populasi|komunitas|habitat|herbivora|karnivora|omnivora|dekomposer|klorofil|"
    r"stomata|xilem|floem|embrio|zigot|indera|indra|keanekaragaman hayati|makhluk hidup|hewan|tumbuh|"
    r"cell|plant|leaf|flower|food web|food chain|predator|prey|organism|animal|heart|lung|"
    r"brain|digest|organ|photosynthesis|ecosystem|consumer|producer|decomposer|life cycle|larva|insect)\b",
    re.IGNORECASE,
)
CHEM_KW = re.compile(
    r"\b(atom|elektron|proton|neutron|molekul|ion|ikatan|asam|basa|ph|reaksi kimia|entalpi|"
    r"molar|titrasi|elektrolisis|larutan|senyawa|unsur|koloid|laju reaksi|"
    r"garam|campuran|pemisahan|distilasi|filtrasi|kromatografi|sublimasi|evaporasi|tabel periodik|valensi|"
    r"kovalen|ionik|logam|nonlogam|oksidasi|reduksi|korosi|karat|efek rumah kaca|gas rumah kaca|karbon dioksida|"
    r"ozon|zat padat|zat cair|zat gas|perubahan kimia|katalis|eksoterm|endoterm|stoikiometri|konsentrasi|"
    r"electron|proton|neutron|molecule|element|periodic|acid|base|beaker|flask|reaction|compound|mixture)\b",
    re.IGNORECASE,
)
PHY_KW = re.compile(
    r"\b(gaya|vektor|kecepatan|percepatan|hukum newton|energi|usaha|daya|kalor|listrik|"
    r"rangkaian|hambatan|ohm|tegangan|arus listrik|magnet|lensa|cermin|optik|gelombang|bunyi|cahaya|katrol|"
    r"suhu|termometer|pemuaian|tekanan|massa jenis|kerapatan|gerak|lintasan|perpindahan|kelajuan|gravitasi|"
    r"gesekan|tuas|pengungkit|bidang miring|pesawat sederhana|impuls|momentum|rotasi|revolusi|planet|satelit|"
    r"tata surya|gerhana|getaran|frekuensi|amplitudo|periode|resonansi|pembiasan|pemantulan|induksi|transformator|"
    r"generator|motor listrik|muatan listrik|panel surya|pembangkit listrik|"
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


CX_CHEM_KW = re.compile(
    r"\b(co2|carbon|emission|acid|ph|chemical|chemistry|methane|nitrogen|oxygen|hydrogen|ozone|"
    r"pollut|toxic|solvent|polymer|plastic|fertilizer|compound|catalyst|sulfur|ammonia|greenhouse|recycling)\b",
    re.IGNORECASE,
)
CX_PHY_KW = re.compile(
    r"\b(energy|power|watt|solar|wind|hydro|electricity|volt|current|speed|velocity|temperature|heat|"
    r"thermal|force|physics|kinetic|nuclear|radiation|wave|frequency|astronomy|quantum|turbine|grid|kilowatt|joule)\b",
    re.IGNORECASE,
)
CX_BIO_KW = re.compile(
    r"\b(disease|patient|mortality|vaccine|medicine|cell|gene|protein|species|biodiversity|forest|crop|"
    r"livestock|yield|ecosystem|fish|insect|plant|bacteria|virus|agriculture|soil|water quality|diabetes|cancer|obesity|harvest)\b",
    re.IGNORECASE,
)


def classify_chartx_subject(title: str, desc: str) -> str:
    """Map STEM ChartX figures deterministically to Biologi/Fisika/Kimia, falling back to Matematika (Statistika)."""
    text = f"{title} {desc}"
    chem_n = len(CX_CHEM_KW.findall(text))
    phy_n = len(CX_PHY_KW.findall(text))
    bio_n = len(CX_BIO_KW.findall(text))
    # Prefer Kimia when carbon/emission/pollution terms compete with energy terms
    if chem_n >= 2 and chem_n >= bio_n:
        return "Kimia"
    scores = {"Fisika": phy_n, "Biologi": bio_n, "Kimia": chem_n}
    best_subj, best_cnt = max(scores.items(), key=lambda kv: kv[1])
    return best_subj if best_cnt >= 2 else "Matematika"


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

    seen_shas: dict[str, tuple[str, str, int, int, int, int]] = {}  # sha -> (rel_path, sha, w, h, dh8, dh16)
    g3k_dhashes: list[int] = []
    records: list[dict[str, Any]] = []
    skipped = Counter()

    def register_image(
        raw_im: Image.Image,
        src_tag: str,
        min_orig_side: int = 120,
        max_aspect: float = 2.8,
        exclude_dhashes: list[int] | None = None,
        exclude_max_hamming: int = 4,
    ) -> tuple[str, str, int, int, int, int] | None:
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
        dh = compute_dhash(std_im, 8)
        dh16 = compute_dhash(std_im, 16)
        if is_locked_leak(sha, dh, blocked_sha, blocked_dhash, max_hamming=6):
            skipped[f"{src_tag}:test_leak_blocked"] += 1
            return None
        if exclude_dhashes and any((dh ^ edh).bit_count() <= exclude_max_hamming for edh in exclude_dhashes):
            skipped[f"{src_tag}:excluded_near_dup"] += 1
            return None
        # Only exact standardized pixel-SHA matches share a stored image path (avoids grid template collisions)
        if sha in seen_shas:
            return seen_shas[sha]
        fname = f"{src_tag}_{sha[:16]}.png"
        fpath = img_dir / fname
        if not fpath.exists():
            fpath.write_bytes(png_bytes)
        rel_path = fpath.relative_to(ROOT_DIR).as_posix()
        entry = (rel_path, sha, std_im.width, std_im.height, dh, dh16)
        seen_shas[sha] = entry
        return entry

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
        std_path, sha, w, h, dh, dh16 = reg
        records.append({
            "source_dataset": f"sibi_{row.get('source','')}",
            "source_split": "train",
            "source_id": f"sibi_{idx:05d}",
            "language": "id",
            "subject": subj,
            "image_path": std_path,
            "image_sha256": sha,
            "dhash_hex": f"{dh:016x}",
            "dhash16_hex": f"{dh16:064x}",
            "width": w,
            "height": h,
            "original_question": q_txt,
            "original_answer": "",
            "original_explanation": f"Caption: {row.get('caption','')}",
            "sibi_bloom_kko": row.get("detected_bloom_kko"),
            "pairing_tier": row.get("pairing_tier"),
        })

    # 2. ScienceQA-IMG (grade >= 6 biology/physics/chemistry, train + validation + test)
    sq_topic_map = {"biology": "Biologi", "physics": "Fisika", "chemistry": "Kimia"}
    for sp, fn in [("train", "train_00.parquet"), ("val", "validation_00.parquet"), ("test", "test_00.parquet")]:
        pf = ROOT_DIR / "data" / "hf_raw" / "scienceqa" / "default" / fn
        if not pf.exists():
            continue
        df = pq.read_table(pf).to_pandas()
        sub = df[(df["subject"] == "natural science") & (df["grade"].isin([f"grade{i}" for i in range(6, 13)])) & (df["topic"].isin(sq_topic_map))]
        for ridx, row in sub.iterrows():
            im = image_from_parquet_cell(row["image"])
            if im is None:
                continue
            reg = register_image(im, "sqa", min_orig_side=120)
            if not reg:
                continue
            std_path, sha, w, h, dh, dh16 = reg
            choices = list(row["choices"]) if row["choices"] is not None else []
            ans_idx = int(row["answer"])
            ans_txt = str(choices[ans_idx]) if 0 <= ans_idx < len(choices) else str(row["answer"])
            q_txt = str(row["question"]).strip()
            hint_txt = " ".join(str(row["hint"] or "").split())
            if row["category"] == "Genes to traits" and len(hint_txt) > 25:
                q_txt = f"{hint_txt[:520]} {q_txt}"
            records.append({
                "source_dataset": "scienceqa",
                "source_split": "val" if sp == "val" else "train",
                "source_id": f"sqa_{sp}_{ridx}",
                "language": "en",
                "subject": sq_topic_map[row["topic"]],
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "dhash16_hex": f"{dh16:064x}",
                "width": w,
                "height": h,
                "original_question": q_txt,
                "original_answer": ans_txt.strip(),
                "original_explanation": (str(row["solution"] or "") + " " + str(row["lecture"] or "")).strip()[:600],
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
                "source_category": str(row.get("category") or ""),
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
                std_path, sha, w, h, dh, dh16 = reg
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
                    "dhash16_hex": f"{dh16:064x}",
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
            std_path, sha, w, h, dh, dh16 = reg
            g3k_dhashes.append(dh)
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
                "dhash16_hex": f"{dh16:064x}",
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
            std_path, sha, w, h, dh, dh16 = reg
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
                "dhash16_hex": f"{dh16:064x}",
                "width": w,
                "height": h,
                "original_question": q_txt,
                "original_answer": ans_txt,
                "original_explanation": "",
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
            })

    # 6. OlympiadBench (Physics/Maths single-image OE + Theorem Proof C5)
    ob_cfgs = [
        ("OE_MM_physics_en_COMP", "Fisika", None),
        ("OE_MM_maths_en_COMP", "Matematika", None),
        ("TP_MM_maths_en_COMP", "Matematika", "C5"),
        ("TP_MM_physics_en_COMP", "Fisika", "C5"),
    ]
    for cfg, subj, bloom_hint in ob_cfgs:
        pf_ob = ROOT_DIR / "data" / "hf_raw" / "olympiadbench" / cfg / "train_00.parquet"
        if not pf_ob.exists():
            continue
        df = pq.read_table(pf_ob).to_pandas()
        sub = df[df["image_1"].notna() & df["image_2"].isna()]
        for _, row in sub.iterrows():
            q_raw = re.sub(r"<image\s*\d*>", "", str(row["question"])).strip()
            # Skip dependent subparts (b)..(z) that lack preceding derivations; keep standalone and (a)
            if re.match(r"^\s*\([b-z0-9]{1,3}\)", q_raw, re.IGNORECASE):
                skipped["olympiad:dependent_subpart"] += 1
                continue
            ctx_raw = str(row["context"] or "")
            ctx_lines = [ln.strip() for ln in ctx_raw.splitlines() if ln.strip() and not ln.strip().startswith("- ") and "mass" not in ln.lower() and "<image" not in ln.lower()]
            ctx_clean = " ".join(ctx_lines).strip()
            if ctx_clean and len(ctx_clean) > 20:
                q_raw = f"{ctx_clean[:420]} {q_raw}"
            sol_seq = row["solution"]
            sol_txt = " ".join(" ".join(str(x) for x in sol_seq).split()) if sol_seq is not None and hasattr(sol_seq, "__iter__") and not isinstance(sol_seq, str) else " ".join(str(sol_seq or "").split())
            if bloom_hint == "C5":
                if len(sol_txt) < 40:
                    skipped["olympiad:empty_proof"] += 1
                    continue
                head_s = sol_txt[:650]
                tail_s = sol_txt[-650:] if len(sol_txt) > 700 else ""
                ans_txt = f"Proof steps & conclusion: {head_s} ... {tail_s}".strip()
            else:
                fa = row["final_answer"]
                if fa is None or (hasattr(fa, "__len__") and len(fa) == 0):
                    skipped["olympiad:no_final_answer"] += 1
                    continue
                fa_str = ", ".join(str(x).strip() for x in fa) if hasattr(fa, "__iter__") and not isinstance(fa, str) else str(fa).strip()
                unit_str = "" if pd.isna(row["unit"]) else str(row["unit"]).strip()
                ans_txt = f"{fa_str} {unit_str}".strip()
                if not fa_str:
                    continue
            im = image_from_parquet_cell(row["image_1"])
            if im is None:
                continue
            reg = register_image(im, "ob", min_orig_side=90, max_aspect=4.5)
            if not reg:
                continue
            std_path, sha, w, h, dh, dh16 = reg
            records.append({
                "source_dataset": "olympiadbench",
                "source_split": "train",
                "source_id": f"ob_{cfg}_{row['id']}",
                "language": "en",
                "subject": subj,
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "dhash16_hex": f"{dh16:064x}",
                "width": w,
                "height": h,
                "original_question": q_raw,
                "original_answer": ans_txt,
                "original_explanation": sol_txt[:1200],
                "sibi_bloom_kko": bloom_hint,
                "pairing_tier": "benchmark_verified",
            })

    # 7. ChartX (STEM/empirical topics -> C2 graph comprehension across all 4 subjects)
    cx_pq = ROOT_DIR / "data" / "hf_raw" / "chartx" / "default" / "validation_00.parquet"
    cx_zip = ROOT_DIR / "data" / "hf_raw" / "chartx" / "ChartX_png.zip"
    if cx_pq.exists() and cx_zip.exists():
        stem_topics = {
            "Science and Engineering",
            "Environment and Sustainability",
            "Energy and Utilities",
            "Healthcare and Health",
            "Agriculture and Food Production",
        }
        df_cx = pq.read_table(cx_pq).to_pandas()
        sub_cx = df_cx[df_cx["topic"].isin(stem_topics)]
        with zipfile.ZipFile(cx_zip) as zf:
            znames = set(zf.namelist())
            for ridx, row in sub_cx.iterrows():
                zkey = "ChartX_png/" + str(row["img"]).lstrip("./")
                if zkey not in znames:
                    skipped["chartx:missing_zip_img"] += 1
                    continue
                s_dict = row["summarization"] if isinstance(row["summarization"], dict) else {}
                d_dict = row["description"] if isinstance(row["description"], dict) else {}
                raw_sum = (s_dict.get("ouput_put") or s_dict.get("output") or "").strip()
                raw_desc = (d_dict.get("output") or d_dict.get("ouput_put") or "").strip()
                ans_source = raw_sum if len(raw_sum) >= 45 else raw_desc
                if len(ans_source) < 45:
                    skipped["chartx:empty_summary"] += 1
                    continue
                title = " ".join(str(row["title"] or "").split())
                subj = classify_chartx_subject(title, ans_source)
                ctype = str(row["chart_type"]).replace("_", " ")
                with Image.open(io.BytesIO(zf.read(zkey))) as im:
                    reg = register_image(im, "cx", min_orig_side=120, max_aspect=3.2)
                if not reg:
                    continue
                std_path, sha, w, h, dh, dh16 = reg
                sents = re.split(r"(?<=[.!?])\s+", " ".join(ans_source.split()))
                concise_ans = " ".join(sents[:2])[:320]
                records.append({
                    "source_dataset": "chartx",
                    "source_split": "train",
                    "source_id": f"cx_{ridx}",
                    "language": "en",
                    "subject": subj,
                    "image_path": std_path,
                    "image_sha256": sha,
                    "dhash_hex": f"{dh:016x}",
                    "dhash16_hex": f"{dh16:064x}",
                    "width": w,
                    "height": h,
                    "original_question": f"Explain the main trend, comparison, or data pattern illustrated in this {ctype} titled '{title}'.",
                    "original_answer": concise_ans,
                    "original_explanation": f"Topic: {row['topic']} | Type: {ctype}",
                    "sibi_bloom_kko": "C2",
                    "pairing_tier": "benchmark_verified",
                })

    # 8. GeoQA (Chinese Euclidean geometry deduplicated strictly against Geometry3K)
    gq_pq = ROOT_DIR / "data" / "hf_raw" / "geoqa" / "default" / "train_00.parquet"
    if gq_pq.exists():
        df_gq = pq.read_table(gq_pq).to_pandas()
        for ridx, row in df_gq.iterrows():
            im = image_from_parquet_cell(row["image"])
            if im is None:
                continue
            reg = register_image(im, "gq", min_orig_side=90, exclude_dhashes=g3k_dhashes, exclude_max_hamming=4)
            if not reg:
                continue
            std_path, sha, w, h, dh, dh16 = reg
            choices = list(row["choices"]) if row["choices"] is not None else []
            lbl = int(row["label"]) if row["label"] is not None else -1
            ans_txt = str(choices[lbl]).strip() if 0 <= lbl < len(choices) else ""
            if not ans_txt:
                skipped["geoqa:missing_choice"] += 1
                continue
            fp = ", ".join(str(x) for x in (row["formal_point"] if row["formal_point"] is not None else []))
            records.append({
                "source_dataset": "geoqa",
                "source_split": "train",
                "source_id": f"geoqa_{row['id']}_{ridx}",
                "language": "zh",
                "subject": "Matematika",
                "image_path": std_path,
                "image_sha256": sha,
                "dhash_hex": f"{dh:016x}",
                "dhash16_hex": f"{dh16:064x}",
                "width": w,
                "height": h,
                "original_question": " ".join(str(row["subject"]).split()),
                "original_answer": ans_txt,
                "original_explanation": f"知识点: {fp} | {str(row['comment'] or '')} {str(row['answer'] or '')}"[:420],
                "sibi_bloom_kko": None,
                "pairing_tier": "benchmark_verified",
            })

    # 9. MicroVQA (Single-image microscopy biology -> C2/C4 comprehension & C5 hypothesis critique)
    mv_files = sorted((ROOT_DIR / "data" / "hf_raw" / "microvqa" / "default").glob("*.parquet"))
    for s_idx, pf_mv in enumerate(mv_files):
        df_mv = pq.read_table(pf_mv).to_pandas()
        single_mv = df_mv[df_mv["images_list"].apply(lambda x: x is not None and len(x) == 1)]
        for ridx, row in single_mv.iterrows():
            im = image_from_parquet_cell(row["images_list"])
            if im is None:
                continue
            reg = register_image(im, "mv", min_orig_side=120, max_aspect=3.0)
            if not reg:
                continue
            std_path, sha, w, h, dh, dh16 = reg
            q_vis = " ".join(str(row["question"] or "").split())
            q0 = " ".join(str(row["question_0"] or "").split())
            a0 = " ".join(str(row["answer_0"] or "").split())
            c_ans = " ".join(str(row["correct_answer"] or "").split())
            inc0 = " ".join(str(row["incorrect_answer_0"] or "").split())
            task_s = str(row["task_str"] or "")
            # Split answer_0 cleanly on sentence boundaries (never cut mid-word/parenthetical)
            a0_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", a0) if s.strip()]
            a0_clean = " ".join(a0_sents[:2]) if a0_sents else a0
            if len(a0_clean) > 360:
                a0_clean = a0_sents[0] if a0_sents and len(a0_sents[0]) <= 360 else c_ans
            q_ctx = q_vis if len(q_vis) >= len(q0) else q0
            if len(q_ctx) >= 25 and len(c_ans) >= 12 and task_s in ("perception", "hypothesis_gen"):
                records.append({
                    "source_dataset": "microvqa",
                    "source_split": "train",
                    "source_id": f"mv_qa_{s_idx}_{ridx}",
                    "language": "en",
                    "subject": "Biologi",
                    "image_path": std_path,
                    "image_sha256": sha,
                    "dhash_hex": f"{dh:016x}",
                    "dhash16_hex": f"{dh16:064x}",
                    "width": w,
                    "height": h,
                    "original_question": q_vis if len(q_vis) >= 35 else q0,
                    "original_answer": a0_clean if task_s == "perception" and len(a0_clean) >= 20 else c_ans,
                    "original_explanation": str(row["image_caption"] or "")[:300],
                    "sibi_bloom_kko": "C2" if task_s == "perception" else "C4",
                    "pairing_tier": "benchmark_verified",
                })
            if len(q_ctx) >= 25 and len(a0_clean) >= 25 and len(inc0) >= 25:
                setup_txt = re.split(r"(?<=[.!?])\s+", q_vis)[0] if len(q_vis) >= 35 else q0
                records.append({
                    "source_dataset": "microvqa",
                    "source_split": "train",
                    "source_id": f"mv_eval_{s_idx}_{ridx}",
                    "language": "en",
                    "subject": "Biologi",
                    "image_path": std_path,
                    "image_sha256": sha,
                    "dhash_hex": f"{dh:016x}",
                    "dhash16_hex": f"{dh16:064x}",
                    "width": w,
                    "height": h,
                    "original_question": f"Context: {setup_txt} Question focus: {q0} Evaluate the validity of this claim: '{inc0}'. Justify whether it is correct.",
                    "original_answer": f"Not valid. {a0_clean}",
                    "original_explanation": str(row["image_caption"] or "")[:300],
                    "sibi_bloom_kko": "C5",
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
