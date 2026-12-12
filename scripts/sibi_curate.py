"""Kurasi dan pemetaan ketat (image <-> soal <-> panduan guru) hasil ekstraksi SIBI.

Menghasilkan:
- figures_curated.jsonl: gambar bersih terdeduplikasi (SHA-256 + Hamming dHash <= 4)
- visual_qa_pairs.jsonl: pasangan soal asli yang benar-benar merujuk ke gambar terkait
- curation_report.json: audit distribusi per mapel, kurikulum, dan tier keterkaitan
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.lexical_verifier import LexicalVerifier

DEFAULT_IN_DIR = ROOT_DIR / "data" / "processed" / "sibi_extracted"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "processed" / "sibi_curated"

FIG_NUM_RE = re.compile(r"\bGambar\s+(\d+(?:[\s.]+\d+)*)\b", re.IGNORECASE)
ACT_NUM_RE = re.compile(r"\b(Aktivitas|Latihan|Eksplorasi|Uji\s+Kompetensi|Reviu\s+Bab|Asesmen)\s*([\d.]*)", re.IGNORECASE)
ASK_VERB_RE = re.compile(
    r"\b(?:sebutkan|jelaskan|uraikan|terangkan|tentukan|hitung|hitunglah|kalkulasilah|"
    r"analisislah|bandingkan|evaluasilah|nilailah|kritiklah|buktikan|tuliskan|"
    r"identifikasi|tunjukkan|berikan\s+alasan|jawablah|mengapa|bagaimana|berapakah|manakah)\b",
    re.IGNORECASE,
)
EXPOSITORY_NOISE_RE = re.compile(
    r"(?:merupakan\s+nilai|dapat\s+dinyatakan|dapat\s+dijabarkan|merupakan\s+konstanta|"
    r"jika\s+digunakan\s+posisi\s+acuan|bab\s+\d+\s*\||kalian\s+mungkin\s+penasaran)",
    re.IGNORECASE,
)


def hamming_dist(h1: str, h2: str) -> int:
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


def infer_track(book_slug: str, level: str) -> str:
    low = f"{book_slug} {level}".lower()
    if any(k in low for k in ("teknik-kimia", "kimia-analisis", "projek-ipas")):
        return "smk"
    return "smp_sma"


def deduplicate_figures(figs: List[Dict[str, Any]], max_hamming: int = 4) -> List[Dict[str, Any]]:
    # Prioritaskan caption_anchored dan sharpness lebih tinggi
    ordered = sorted(
        figs,
        key=lambda f: (
            0 if f.get("extraction_mode") == "caption_anchored" else 1,
            -float(f.get("sharpness", 0.0)),
        ),
    )
    kept: List[Dict[str, Any]] = []
    buckets: Dict[Tuple[str, str], List[int]] = defaultdict(list)

    for fig in ordered:
        dh_hex = fig.get("dhash")
        if not dh_hex:
            continue
        key = (fig.get("subject_group", ""), fig.get("book_slug", ""))
        dh_int = int(dh_hex, 16)
        is_dup = False
        for prev_int in buckets[key]:
            if bin(dh_int ^ prev_int).count("1") <= max_hamming:
                is_dup = True
                break
        if is_dup:
            continue
        buckets[key].append(dh_int)
        fig["track"] = infer_track(fig.get("book_slug", ""), str(fig.get("level", "")))
        kept.append(fig)

    return kept


def find_teacher_context(
    q: Dict[str, Any],
    answers_by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    key = (q.get("source", ""), q.get("subject_group", ""), str(q.get("class", "")))
    candidates = answers_by_key.get(key, [])
    if not candidates:
        return None
    m = ACT_NUM_RE.search(q.get("question_text", ""))
    if m:
        phrase = f"{m.group(1)} {m.group(2)}".strip().lower()
        for ans in candidates:
            if phrase and phrase in ans.get("text", "").lower():
                return {"page": ans["page"], "book_slug": ans["book_slug"], "matched_anchor": phrase}
    for ans in candidates:
        if "kunci jawaban" in ans.get("text", "").lower():
            return {"page": ans["page"], "book_slug": ans["book_slug"], "matched_anchor": "kunci jawaban"}
    return None


def is_clean_question_text(text: str) -> bool:
    clean = " ".join(text.split())
    if len(clean) < 25 or len(clean) > 650:
        return False
    if EXPOSITORY_NOISE_RE.search(clean):
        return False
    if "?" not in clean and not ASK_VERB_RE.search(clean):
        return False
    low = clean.lower()
    if low.startswith(("gambar ", "tabel ", "sumber:", "bab ")):
        if "?" not in clean:
            return False
    return True


def detect_bloom_kko(text: str) -> Optional[str]:
    for lvl in ("C5", "C4", "C3", "C2", "C1"):
        res = LexicalVerifier.verify(text, lvl)
        if res.get("is_valid"):
            return lvl
    return None


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Kurasi pasangan gambar-soal asli dari hasil ekstraksi SIBI.")
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_IN_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    figs_raw = [json.loads(ln) for ln in open(args.in_dir / "figures.jsonl", encoding="utf-8")]
    qs_raw = [json.loads(ln) for ln in open(args.in_dir / "questions_raw.jsonl", encoding="utf-8")]
    ans_raw = [json.loads(ln) for ln in open(args.in_dir / "teacher_answers_raw.jsonl", encoding="utf-8")]

    figs_clean = deduplicate_figures(figs_raw, max_hamming=4)

    # Indeks gambar terkurasi berdasarkan (book_slug, figure_id) dan (book_slug, page)
    fig_by_id: Dict[Tuple[str, str], Dict[str, Any]] = {}
    figs_by_page: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for f in figs_clean:
        fig_by_id[(f["book_slug"], f["figure_id"])] = f
        figs_by_page[(f["book_slug"], int(f["page"]))].append(f)

    answers_by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for a in ans_raw:
        src = a.get("source") or ("k13" if str(a.get("curriculum", "")) == "2013" else "kurmer")
        key = (src, a.get("subject_group", ""), str(a.get("class", "")))
        answers_by_key[key].append(a)

    pairs: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()

    for q in qs_raw:
        q_txt = " ".join(q.get("question_text", "").split())
        if not is_clean_question_text(q_txt):
            continue

        slug = q.get("book_slug", "")
        page = int(q.get("page", 0))
        matched_figs: List[Tuple[str, Dict[str, Any]]] = []

        # Tier 1: soal secara eksplisit menyebut "Gambar X.Y"
        for m in FIG_NUM_RE.finditer(q_txt):
            fid = "Gambar " + " ".join(m.group(1).split())
            if (slug, fid) in fig_by_id:
                matched_figs.append(("tier1_explicit_fig_ref", fig_by_id[(slug, fid)]))

        # Tier 2: berada di halaman yang sama dengan 1 gambar jelas atau merujuk visual
        if not matched_figs:
            page_figs = figs_by_page.get((slug, page), [])
            if len(page_figs) == 1 and (q.get("is_exercise_section") or q.get("has_figure_ref") or "?" in q_txt):
                matched_figs.append(("tier2_single_fig_same_page", page_figs[0]))
            elif len(page_figs) > 1 and q.get("has_figure_ref"):
                # Ambil caption_anchored pertama pada halaman jika hanya merujuk umum
                captioned = [pf for pf in page_figs if pf.get("extraction_mode") == "caption_anchored"]
                target_fig = captioned[0] if len(captioned) == 1 else page_figs[0]
                matched_figs.append(("tier2_multi_fig_same_page", target_fig))

        if not matched_figs:
            continue

        bg_match = find_teacher_context(q, answers_by_key)
        kko_lvl = detect_bloom_kko(q_txt)

        for tier, fig in matched_figs:
            pair_key = (fig["image_path"], q_txt)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            pairs.append(
                {
                    "image_path": fig["image_path"],
                    "figure_id": fig["figure_id"],
                    "caption": fig["caption"],
                    "labels": fig.get("labels", []),
                    "book_slug": slug,
                    "book_title": q.get("book_title"),
                    "source": q.get("source"),
                    "track": infer_track(slug, str(q.get("level", ""))),
                    "subject_group": q.get("subject_group"),
                    "level": q.get("level"),
                    "class": q.get("class"),
                    "page": page,
                    "question_text": q_txt,
                    "question_format": q.get("question_format"),
                    "is_exercise_section": q.get("is_exercise_section"),
                    "pairing_tier": tier,
                    "detected_bloom_kko": kko_lvl,
                    "teacher_guide_ref": bg_match,
                }
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "figures_curated.jsonl", "w", encoding="utf-8") as f:
        for row in figs_clean:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(args.out_dir / "visual_qa_pairs.jsonl", "w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    unique_paired_imgs = {p["image_path"] for p in pairs}
    report = {
        "raw_figures": len(figs_raw),
        "curated_figures_dedup": len(figs_clean),
        "curated_figures_by_subject": dict(Counter(f["subject_group"] for f in figs_clean)),
        "curated_figures_by_source": dict(Counter(f["source"] for f in figs_clean)),
        "curated_figures_by_track": dict(Counter(f["track"] for f in figs_clean)),
        "total_visual_qa_pairs": len(pairs),
        "unique_images_with_questions": len(unique_paired_imgs),
        "pairs_by_tier": dict(Counter(p["pairing_tier"] for p in pairs)),
        "pairs_by_subject": dict(Counter(p["subject_group"] for p in pairs)),
        "pairs_by_source": dict(Counter(p["source"] for p in pairs)),
        "pairs_in_exercise_section": sum(1 for p in pairs if p.get("is_exercise_section")),
        "pairs_with_teacher_guide_ref": sum(1 for p in pairs if p.get("teacher_guide_ref") is not None),
        "pairs_matching_strict_kko": dict(Counter(p["detected_bloom_kko"] or "non_kko_raw" for p in pairs)),
    }
    with open(args.out_dir / "curation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("=== LAPORAN KURASI SIBI ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
