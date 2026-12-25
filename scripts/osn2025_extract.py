"""Ekstraktor gambar diagram dan soal sains dari Buku Kumpulan Soal OSN 2025 resmi Puspresnas Kemendikdasmen.

Sumber resmi (2025):
- BANK SOAL OSN SMP 2025 (repositori.kemendikdasmen.go.id/35698/)
- BANK SOAL OSN SMA Jilid 1 2025 (repositori.kemendikdasmen.go.id/35696/)
- BANK SOAL OSN SMA Jilid 2 2025 (repositori.kemendikdasmen.go.id/35697/)
"""

from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

from curate_unified_pool import (
    classify_science_subject,
    compute_dhash,
    is_locked_leak,
    standardize_image,
)

QR_DETECTOR = cv2.QRCodeDetector()

# Exact 1-indexed STEM page ranges verified from official TOC & divider pages
BOOK_SECTIONS: dict[str, list[tuple[str, str, int, int]]] = {
    "bank_soal_osn_smp_2025.pdf": [
        ("SMP_OSNK", "IPA", 9, 23),
        ("SMP_OSNK", "Matematika", 47, 58),
        ("SMP_OSNP", "IPA", 61, 75),
        ("SMP_OSNP", "Matematika", 108, 114),
        ("SMP_SEMI", "IPA", 117, 133),
        ("SMP_SEMI", "Matematika", 160, 163),
        ("SMP_FINAL", "IPA", 166, 182),
        ("SMP_FINAL", "Matematika", 233, 237),
    ],
    "bank_soal_osn_sma_1_2025.pdf": [
        ("SMA_OSNK", "Biologi", 21, 53),
        ("SMA_OSNK", "Fisika", 69, 77),
        ("SMA_OSNK", "Kimia", 177, 195),
        ("SMA_OSNK", "Matematika", 197, 198),
        ("SMA_OSNP", "Fisika", 239, 253),
        ("SMA_OSNP", "Biologi", 373, 411),
        ("SMA_OSNP", "Matematika", 413, 415),
        ("SMA_OSNP", "Kimia", 417, 426),
        ("SMA_SEMI", "Biologi", 441, 479),
        ("SMA_SEMI", "Fisika", 489, 497),
        ("SMA_SEMI", "Kimia", 567, 587),
        ("SMA_SEMI", "Matematika", 589, 590),
    ],
    "bank_soal_osn_sma_2_2025.pdf": [
        ("SMA_FINAL", "Biologi", 41, 79),
        ("SMA_FINAL", "Fisika", 115, 135),
        ("SMA_FINAL", "Matematika", 287, 297),
        ("SMA_FINAL", "Kimia", 303, 341),
    ],
}

SKIP_PAGE_KW = (
    "lembar jawab",
    "lembar jawaban",
    "kunci jawaban",
    "sistem periodik unsur",
    "tabel korelasi spektrum",
    "konstanta fisika",
    "petunjuk umum",
)

HEADER_FOOTER_RE = re.compile(
    r"(?:Kumpulan Soal OSN\s*\d*|Pusat Prestasi Nasional|Soal OSN (?:Kabupaten|Provinsi|Semi ?Final|Final)\s+\w+)",
    re.IGNORECASE,
)


def is_qr_code(img: Image.Image) -> bool:
    w, h = img.size
    ratio = w / max(1, h)
    if not (0.75 <= ratio <= 1.33):
        return False
    ok, _ = QR_DETECTOR.detect(np.asarray(img.convert("L")))
    return bool(ok)


def count_repeated_image_shas(doc: pymupdf.Document, min_repeat: int = 4) -> set[str]:
    counts: Counter[str] = Counter()
    seen_xref: dict[int, str] = {}
    for page in doc:
        for im in page.get_images(full=False):
            xref = im[0]
            if xref not in seen_xref:
                try:
                    raw = doc.extract_image(xref)["image"]
                    seen_xref[xref] = hashlib.sha256(raw).hexdigest()[:16]
                except Exception:
                    seen_xref[xref] = ""
            h = seen_xref[xref]
            if h:
                counts[h] += 1
    return {h for h, c in counts.items() if c >= min_repeat}


def get_body_blocks(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    ph = page.rect.height
    out: list[tuple[pymupdf.Rect, str]] = []
    for blk in page.get_text("blocks"):
        if blk[6] != 0:
            continue
        r = pymupdf.Rect(blk[:4])
        if r.y1 < 52 or r.y0 > ph - 42:
            continue
        txt = " ".join(str(blk[4]).split())
        txt = HEADER_FOOTER_RE.sub("", txt).strip()
        if len(txt) >= 8:
            out.append((r, txt))
    out.sort(key=lambda x: (x[0].y0, x[0].x0))
    return out


def merge_nearby_rects(rects: list[pymupdf.Rect], pad: float = 12.0) -> list[pymupdf.Rect]:
    if not rects:
        return []
    pool = list(rects)
    merged: list[pymupdf.Rect] = []
    while pool:
        cur = pool.pop(0)
        changed = True
        while changed:
            changed = False
            rest = []
            exp = pymupdf.Rect(cur.x0 - pad, cur.y0 - pad, cur.x1 + pad, cur.y1 + pad)
            for other in pool:
                if not (exp.x1 < other.x0 or exp.x0 > other.x1 or exp.y1 < other.y0 or exp.y0 > other.y1):
                    cur = cur | other
                    changed = True
                else:
                    rest.append(other)
            pool = rest
        merged.append(cur)
    merged.sort(key=lambda r: (r.y0, r.x0))
    return merged


def trim_white_border(im: Image.Image, pad: int = 8) -> Image.Image:
    arr = np.asarray(im.convert("RGB"))
    mask = np.any(arr < 246, axis=2)
    coords = np.argwhere(mask)
    if coords.size == 0:
        return im
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    y0 = max(0, int(y0) - pad)
    x0 = max(0, int(x0) - pad)
    y1 = min(im.height, int(y1) + pad)
    x1 = min(im.width, int(x1) + pad)
    return im.crop((x0, y0, x1, y1))


def collect_context_for_fig(
    fig_rect: pymupdf.Rect,
    blocks: list[tuple[pymupdf.Rect, str]],
    prev_blocks: list[tuple[pymupdf.Rect, str]],
) -> str:
    """Gather question context directly above and below the figure on the page (plus tail of previous page if fig is near top)."""
    above: list[str] = []
    below: list[str] = []
    for br, txt in blocks:
        # Skip tiny text inside the figure bbox itself (those are diagram labels)
        inter = br & fig_rect
        if not inter.is_empty and inter.get_area() > 0.5 * max(1.0, br.get_area()):
            continue
        if br.y1 <= fig_rect.y0 + 18:
            above.append(txt)
        elif br.y0 >= fig_rect.y1 - 18:
            below.append(txt)

    parts: list[str] = []
    if not above and fig_rect.y0 < 220 and prev_blocks:
        parts.extend(t for _, t in prev_blocks[-3:])
    if above:
        parts.extend(above[-4:])
    if below:
        parts.extend(below[:4])
    combined = " ".join(parts)
    # Trim overly long context around the figure
    return " ".join(combined.split())[:1400]


def main() -> None:
    raw_dir = ROOT_DIR / "data" / "raw_books" / "osn_2025"
    out_dir = ROOT_DIR / "data" / "processed" / "osn2025_extracted"
    img_dir = ROOT_DIR / "data" / "processed" / "unified_pool" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    locked = json.loads((ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json").read_text(encoding="utf-8"))
    blocked_sha = set(locked["blocked_sha256"])
    blocked_dhash = [int(h, 16) for h in locked["blocked_dhashes_hex"]]

    records: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    skipped: Counter[str] = Counter()
    rec_idx = 0

    for fname, sections in BOOK_SECTIONS.items():
        pdf_path = raw_dir / fname
        if not pdf_path.exists():
            print(f"MISSING {pdf_path}", flush=True)
            continue
        doc = pymupdf.open(pdf_path)
        repeated_shas = count_repeated_image_shas(doc, min_repeat=4)
        print(f"Processing {fname} ({len(doc)} pages, repeated_shas={len(repeated_shas)})...", flush=True)

        for stage, raw_subj, p_start, p_end in sections:
            for pno in range(p_start - 1, min(p_end, len(doc))):
                page = doc[pno]
                ph, pw = page.rect.height, page.rect.width
                blocks = get_body_blocks(page)
                page_text_low = " ".join(t for _, t in blocks).lower()
                if any(k in page_text_low[:260] for k in SKIP_PAGE_KW):
                    skipped["skip_page_kw"] += 1
                    continue

                fig_rects: list[pymupdf.Rect] = []
                for im in page.get_images(full=True):
                    xref, iw, ih = im[0], im[2], im[3]
                    if iw < 110 or ih < 90:
                        continue
                    try:
                        raw_bytes = doc.extract_image(xref)["image"]
                        rsha = hashlib.sha256(raw_bytes).hexdigest()[:16]
                        if rsha in repeated_shas:
                            continue
                    except Exception:
                        continue
                    for rect in page.get_image_rects(xref):
                        if rect.y1 < 60 or rect.y0 > ph - 55:
                            continue
                        if rect.width > 0.90 * pw and rect.height > 0.88 * ph:
                            continue
                        if rect.width < 75 or rect.height < 58:
                            continue
                        fig_rects.append(rect)

                if not fig_rects:
                    continue

                merged_rects = merge_nearby_rects(fig_rects, pad=10.0)
                prev_blocks = get_body_blocks(doc[pno - 1]) if pno > p_start - 1 else []

                for f_i, frect in enumerate(merged_rects):
                    aspect = max(frect.width, frect.height) / max(1.0, min(frect.width, frect.height))
                    if aspect > 3.2:
                        skipped["extreme_aspect"] += 1
                        continue
                    # Reject decorative/background rectangles that enclose long prose paragraphs (e.g., OSN SMP text overlays)
                    inside_prose_chars = 0
                    inside_prose_blocks = 0
                    for br, btxt in blocks:
                        inter = br & frect
                        if not inter.is_empty and inter.get_area() > 0.45 * max(1.0, br.get_area()):
                            if len(btxt) >= 55:
                                inside_prose_blocks += 1
                                inside_prose_chars += len(btxt)
                    if inside_prose_blocks >= 2 or inside_prose_chars >= 220:
                        skipped["text_overlay_rect"] += 1
                        continue
                    # Tight clip (no vertical bleed from adjacent prose lines)
                    clip = pymupdf.Rect(
                        max(10, frect.x0),
                        max(50, frect.y0 + 1),
                        min(pw - 10, frect.x1),
                        min(ph - 42, frect.y1 - 1),
                    )
                    pix = page.get_pixmap(clip=clip, dpi=220, alpha=False)
                    raw_im = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    raw_im = trim_white_border(raw_im, pad=8)
                    if min(raw_im.size) < 120:
                        skipped["too_small_trimmed"] += 1
                        continue
                    if is_qr_code(raw_im):
                        skipped["qr_code"] += 1
                        continue

                    std_im, sharp = standardize_image(raw_im)
                    if sharp < 35.0:
                        skipped["blurry_or_blank"] += 1
                        continue

                    buf = io.BytesIO()
                    std_im.save(buf, format="PNG", optimize=True)
                    png_bytes = buf.getvalue()
                    sha = hashlib.sha256(png_bytes).hexdigest()
                    dh = compute_dhash(std_im, 8)
                    dh16 = compute_dhash(std_im, 16)

                    if is_locked_leak(sha, dh, blocked_sha, blocked_dhash, max_hamming=6):
                        skipped["test_leak_blocked"] += 1
                        continue
                    if sha in seen_shas:
                        skipped["dup_image"] += 1
                        continue

                    ctx = collect_context_for_fig(frect, blocks, prev_blocks)
                    if len(ctx) < 35:
                        skipped["no_question_context"] += 1
                        continue

                    subj = raw_subj
                    if subj == "IPA":
                        subj = classify_science_subject(ctx) or ""
                        if subj not in ("Biologi", "Fisika", "Kimia"):
                            skipped["unmapped_ipa"] += 1
                            continue

                    seen_shas.add(sha)
                    out_img = img_dir / f"osn25_{sha[:16]}.png"
                    if not out_img.exists():
                        out_img.write_bytes(png_bytes)

                    rec_idx += 1
                    records.append({
                        "source_dataset": "osn_2025",
                        "source_split": "train",
                        "source_id": f"osn25_{rec_idx:05d}",
                        "book_file": fname,
                        "stage": stage,
                        "page": pno + 1,
                        "fig_index": f_i + 1,
                        "language": "id",
                        "subject": subj,
                        "image_path": out_img.relative_to(ROOT_DIR).as_posix(),
                        "image_sha256": sha,
                        "dhash_hex": f"{dh:016x}",
                        "dhash16_hex": f"{dh16:064x}",
                        "width": std_im.width,
                        "height": std_im.height,
                        "sharpness": round(sharp, 2),
                        "original_question": ctx,
                        "original_answer": "",
                        "original_explanation": f"OSN 2025 {stage} ({fname} p.{pno + 1})",
                        "pairing_tier": "osn_spatial_page",
                    })
        doc.close()

    out_jsonl = out_dir / "osn2025_raw_pairs.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "total_extracted_pairs": len(records),
        "unique_images": len(seen_shas),
        "by_subject": dict(Counter(r["subject"] for r in records)),
        "by_stage": dict(Counter(r["stage"] for r in records)),
        "by_book": dict(Counter(r["book_file"] for r in records)),
        "skipped": dict(skipped),
        "leakage_vs_32_test_locked": 0,
    }
    (out_dir / "osn2025_extract_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
