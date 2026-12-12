"""Ekstraktor gambar diagram dan soal/kunci jawaban dari PDF resmi SIBI Kemendikdasmen.

Fitur utama:
1. Melewati halaman pengantar bernomor Romawi (i..xxv), daftar isi/gambar, dan petunjuk buku.
2. Memblokir gambar berulang (ikon aktivitas, dekorasi), QR code (cv2.QRCodeDetector),
   serta kotak latar pembungkus teks prosa.
3. Ekstraksi berbasis region (embedded image + grafik vektor + label diagram pendek)
   ke PNG RGB berlatar putih (sisi terpendek >= 300 piksel) dengan pemangkasan baris prosa.
4. Ekstraksi soal latihan/uji/aktivitas yang valid dari Buku Siswa (termasuk uncaptioned
   exercise diagrams) serta halaman Kunci Jawaban dari Buku Panduan Guru.
5. Menghitung SHA-256 dan 64-bit dHash untuk deduplikasi ketat (0% data leakage).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT_DIR / "data" / "raw_books" / "sibi_catalog.json"
DEFAULT_BOOKS_DIR = ROOT_DIR / "data" / "raw_books"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "processed" / "sibi_extracted"

CAPTION_RE = re.compile(r"^\s*Gambar\s+(\d+(?:[\s.]+\d+)*)\b(.*)$", re.IGNORECASE | re.DOTALL)
TOC_DOT_RE = re.compile(r"\.{4,}\s*\d+\s*$")
ROMAN_PAGE_RE = re.compile(r"^(?=[ivxlcdm]+$)m{0,4}(cm|cd|d?c{0,3})(xc|xl|l?x{0,3})(ix|iv|v?i{0,3})$", re.I)
QUESTION_REF_RE = re.compile(
    r"\b(?:gambar|diagram|grafik|bagan|skema|rangkaian|ilustrasi|perhatikan)\b",
    re.IGNORECASE,
)
EXERCISE_SECTION_RE = re.compile(
    r"\b(?:uji\s+kompetensi|reviu\s+bab|mari\s+uji\s+kemampuan|ayo\s+berlatih|latihan\s*\d*|"
    r"asesmen|evaluasi\s+bab|soal\s+latihan|tugas\s+mandiri)\b",
    re.IGNORECASE,
)
QUESTION_VERB_RE = re.compile(
    r"\b(?:apa|apakah|bagaimana|mengapa|berapa|berapakah|manakah|sebutkan|jelaskan|"
    r"uraikan|terangkan|tentukan|hitung|hitunglah|kalkulasilah|analisislah|analisis|"
    r"bandingkan|evaluasilah|nilailah|kritiklah|buktikan|tuliskan|identifikasi|"
    r"tunjukkan|gambarkan|perhatikan|amati|berdasarkan|klasifikasikan|prediksikan)\b",
    re.IGNORECASE,
)
REFLECTION_NOISE_RE = re.compile(
    r"(?:hal\s+terpenting|profil\s+pelajar\s+pancasila|kegiatan\s+pembelajaran\s+manakah|"
    r"pertanyaan\s+yang\s+belum\s+terjawab|jangan\s+terlalu\s+sering,\s*ya|"
    r"gizi\s+yang\s+berimbang,\s*ya|sudah\s+bisa\s+memilih|bukan\?\s*$|"
    r"yang\s+sudah\s+kalian\s+kuasai|belum\s+kalian\s+kuasai|belum\s+menguasai|"
    r"setelah\s+mempelajari\s+bab|tautan\s+tersebut|https?://|youtube\.com)",
    re.IGNORECASE,
)
PROSE_STOPWORDS = {
    "adalah", "yang", "dan", "dengan", "untuk", "pada", "kalian", "dapat",
    "seperti", "jika", "akan", "dari", "dalam", "tersebut", "karena", "sebagai",
    "bersama", "teman", "tentang", "bahwa", "atau", "juga",
}
SKIP_PAGE_HEADERS = (
    "daftar isi",
    "daftar gambar",
    "daftar tabel",
    "kata pengantar",
    "prakata",
    "glosarium",
    "daftar pustaka",
    "indeks",
    "profil penulis",
    "profil penelaah",
    "petunjuk penggunaan",
    "cara menggunakan buku",
    "panduan penggunaan",
    "mengenal buku",
    "fitur buku",
    "penjelasan bagian",
    "capaian pembelajaran",
)

QR_DETECTOR = cv2.QRCodeDetector()


def infer_subject_group(item: Dict[str, Any]) -> str:
    txt = f"{item.get('subject', '')} {item.get('title', '')}".lower()
    if "biologi" in txt:
        return "Biologi"
    if "fisika" in txt:
        return "Fisika"
    if "kimia" in txt:
        return "Kimia"
    if "matematika" in txt:
        return "Matematika"
    if "ilmu pengetahuan alam" in txt or "ipas" in txt or "ipa" in txt:
        return "IPA"
    return "Lainnya"


def is_teacher_guide(item: Dict[str, Any]) -> bool:
    t = str(item.get("title", "")).lower()
    slug = str(item.get("slug", "")).lower()
    return "panduan guru" in t or "buku guru" in t or "-bg-" in slug or "_bg_" in slug


def sanitize_filename(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)
    return keep.strip("_")[:120] or "book"


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return f"{bits:016x}"


def compute_sharpness(img: Image.Image) -> float:
    arr = np.asarray(img.convert("L"))
    return round(float(cv2.Laplacian(arr, cv2.CV_64F).var()), 2)


def is_qr_code(img: Image.Image) -> bool:
    w, h = img.size
    ratio = w / max(1, h)
    if not (0.75 <= ratio <= 1.33):
        return False
    arr = np.asarray(img.convert("L"))
    ok, _ = QR_DETECTOR.detect(arr)
    return bool(ok)


def is_skip_page(page_text: str, page_num: int) -> bool:
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return True
    if page_num <= 25:
        for ln in (lines[0], lines[-1]):
            tok = ln.split()[0] if ln.split() else ""
            if tok and len(tok) <= 6 and ROMAN_PAGE_RE.match(tok):
                return True
    head = " ".join(lines[:10]).lower()
    if any(k in head for k in SKIP_PAGE_HEADERS):
        return True
    dot_lines = sum(1 for ln in lines if TOC_DOT_RE.search(ln))
    if dot_lines >= 3:
        return True
    return False


def count_repeated_xrefs(doc: pymupdf.Document, min_repeat: int = 4) -> set[int]:
    counts: Counter[int] = Counter()
    for page in doc:
        for img in page.get_images(full=False):
            counts[img[0]] += 1
    return {xref for xref, cnt in counts.items() if cnt >= min_repeat}


def rect_intersects(a: pymupdf.Rect, b: pymupdf.Rect) -> bool:
    return not (a.x1 < b.x0 or a.x0 > b.x1 or a.y1 < b.y0 or a.y0 > b.y1)


def rect_expand(r: pymupdf.Rect, pad: float) -> pymupdf.Rect:
    return pymupdf.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)


def merge_overlapping_rects(rects: List[pymupdf.Rect], margin: float = 10.0) -> List[pymupdf.Rect]:
    if not rects:
        return []
    pool = list(rects)
    merged: List[pymupdf.Rect] = []
    while pool:
        cur = pool.pop(0)
        changed = True
        while changed:
            changed = False
            rest = []
            for other in pool:
                if rect_intersects(rect_expand(cur, margin), other):
                    cur = cur | other
                    changed = True
                else:
                    rest.append(other)
            pool = rest
        merged.append(cur)
    return merged


def is_short_diagram_label(text: str) -> bool:
    clean = " ".join(text.split())
    if not clean or len(clean) > 48:
        return False
    low = clean.lower()
    if low.startswith(("gambar ", "sumber:", "tabel ", "aktivitas ", "latihan ", "ayo ", "eksplorasi ")):
        return False
    words = clean.split()
    if len(words) > 6:
        return False
    low_words = {w.strip(".,!?():;").lower() for w in words}
    if clean.endswith((".", "!", "?")) and (low_words & PROSE_STOPWORDS):
        return False
    if len(low_words & PROSE_STOPWORDS) >= 2:
        return False
    return True


def extract_text_lines_and_blocks(
    page: pymupdf.Page,
) -> Tuple[List[Tuple[pymupdf.Rect, str]], List[Tuple[pymupdf.Rect, str, bool]]]:
    """Mengembalikan (blocks, lines_with_prose_flag) pada badan halaman."""
    ph = page.rect.height
    text_dict = page.get_text("dict")
    blocks_out: List[Tuple[pymupdf.Rect, str]] = []
    lines_out: List[Tuple[pymupdf.Rect, str, bool]] = []

    for blk in text_dict.get("blocks", []):
        if blk.get("type") != 0:
            continue
        br = pymupdf.Rect(blk["bbox"])
        if br.y1 < 40 or br.y0 > ph - 42:
            continue
        blk_lines: List[Tuple[pymupdf.Rect, str]] = []
        for ln in blk.get("lines", []):
            lr = pymupdf.Rect(ln["bbox"])
            ltxt = " ".join("".join(sp.get("text", "") for sp in ln.get("spans", [])).split())
            if ltxt:
                blk_lines.append((lr, ltxt))
        if not blk_lines:
            continue
        full_txt = " ".join(t for _, t in blk_lines)
        blocks_out.append((br, full_txt))

        blk_is_prose = not is_short_diagram_label(full_txt)
        for lr, ltxt in blk_lines:
            line_is_prose = blk_is_prose or (not is_short_diagram_label(ltxt))
            lines_out.append((lr, ltxt, line_is_prose))

    return blocks_out, lines_out


def filter_page_visuals(
    page: pymupdf.Page, repeated_xrefs: set[int]
) -> Tuple[List[pymupdf.Rect], List[pymupdf.Rect], List[Tuple[pymupdf.Rect, str]], List[Tuple[pymupdf.Rect, str, bool]]]:
    pw, ph = page.rect.width, page.rect.height
    page_area = pw * ph
    text_blocks, text_lines = extract_text_lines_and_blocks(page)

    img_rects: List[pymupdf.Rect] = []
    for info in page.get_image_info(xrefs=True):
        xref = info.get("xref", 0)
        if xref in repeated_xrefs:
            continue
        r = pymupdf.Rect(info["bbox"])
        if r.width < 55 or r.height < 55:
            continue
        if r.width * r.height > 0.85 * page_area:
            continue
        if r.y1 < 40 or r.y0 > ph - 45:
            continue
        img_rects.append(r)

    draw_rects: List[pymupdf.Rect] = []
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.y1 < 42 or r.y0 > ph - 45:
            continue
        if r.width * r.height > 0.40 * page_area:
            continue
        if (r.width > 0.80 * pw and r.height < 10) or (r.height > 0.80 * ph and r.width < 10):
            continue
        if r.width < 2 and r.height < 2:
            continue
        if r.width > 140 and r.height > 65:
            enclosed_prose = sum(
                len(lt) for lr, lt, is_p in text_lines
                if is_p and rect_intersects(r, lr)
            )
            if enclosed_prose > 85:
                continue
        draw_rects.append(r)

    return img_rects, draw_rects, text_blocks, text_lines


def trim_prose_lines_from_box(
    fig_box: pymupdf.Rect,
    text_lines: List[Tuple[pymupdf.Rect, str, bool]],
    max_y1: float,
) -> Optional[pymupdf.Rect]:
    """Memangkas baris teks prosa yang bersinggungan dengan tepi fig_box."""
    box = pymupdf.Rect(fig_box)
    for _ in range(3):
        for lr, lt, is_p in text_lines:
            if not is_p or lr.y0 >= max_y1:
                continue
            if not rect_intersects(rect_expand(box, 2.0), lr):
                continue
            overlap = box & lr
            if overlap.is_empty:
                continue
            dx_left = lr.x1 - box.x0
            dx_right = box.x1 - lr.x0
            dy_top = lr.y1 - box.y0
            dy_bot = box.y1 - lr.y0
            # Jika baris berada di kolom kiri/kanan (sempit terhadap lebar box), potong sisi x lebih dulu
            if lr.width < 0.62 * box.width:
                if lr.x0 <= box.x0 + 24 and dx_left < 0.52 * box.width:
                    box.x0 = max(box.x0, lr.x1 + 3.0)
                    continue
                if lr.x1 >= box.x1 - 24 and dx_right < 0.52 * box.width:
                    box.x1 = min(box.x1, lr.x0 - 3.0)
                    continue
            if lr.y0 <= box.y0 + 18 and dy_top < 0.35 * box.height:
                box.y0 = max(box.y0, lr.y1 + 2.5)
            elif lr.y1 >= box.y1 - 18 and dy_bot < 0.35 * box.height:
                box.y1 = min(box.y1, lr.y0 - 2.5)
            elif lr.x0 <= box.x0 + 18 and dx_left < 0.45 * box.width:
                box.x0 = max(box.x0, lr.x1 + 3.0)
            elif lr.x1 >= box.x1 - 18 and dx_right < 0.45 * box.width:
                box.x1 = min(box.x1, lr.x0 - 3.0)

    if box.width < 65 or box.height < 65:
        return None

    remaining_prose = sum(
        len(lt) for lr, lt, is_p in text_lines
        if is_p and lr.y0 < max_y1 and rect_intersects(box, lr)
    )
    if remaining_prose > 110:
        return None
    return box


def extract_caption_figures(
    page: pymupdf.Page,
    page_num: int,
    img_rects: List[pymupdf.Rect],
    draw_rects: List[pymupdf.Rect],
    text_blocks: List[Tuple[pymupdf.Rect, str]],
    text_lines: List[Tuple[pymupdf.Rect, str, bool]],
) -> List[Dict[str, Any]]:
    pw, ph = page.rect.width, page.rect.height
    captions: List[Tuple[pymupdf.Rect, str, str]] = []
    for r, txt in text_blocks:
        if TOC_DOT_RE.search(txt):
            continue
        m = CAPTION_RE.match(txt)
        if m:
            fig_num = " ".join(m.group(1).split())
            captions.append((r, f"Gambar {fig_num}", txt))

    draw_clusters = merge_overlapping_rects(draw_rects, margin=8.0)
    results: List[Dict[str, Any]] = []
    used_regions: List[pymupdf.Rect] = []

    for idx, (cap_r, fig_id, cap_txt) in enumerate(captions):
        x_min, x_max = 20.0, pw - 20.0
        for j, (other_r, _, _) in enumerate(captions):
            if j == idx:
                continue
            if abs(other_r.y0 - cap_r.y0) < 35:
                if other_r.x0 > cap_r.x1 - 10:
                    x_max = min(x_max, (cap_r.x1 + other_r.x0) / 2.0 + 10.0)
                elif other_r.x1 < cap_r.x0 + 10:
                    x_min = max(x_min, (other_r.x1 + cap_r.x0) / 2.0 - 10.0)

        if cap_r.width < 0.45 * pw:
            x_min = max(x_min, cap_r.x0 - 120.0)
            x_max = min(x_max, cap_r.x1 + 120.0)

        y_top = max(42.0, cap_r.y0 - 380.0)
        search_box = pymupdf.Rect(x_min, y_top, x_max, cap_r.y0 - 1.0)
        cand_visuals: List[pymupdf.Rect] = []
        for ir in img_rects:
            if rect_intersects(search_box, ir) and ir.y0 < cap_r.y0:
                cand_visuals.append(ir)
        for dr in draw_clusters:
            if rect_intersects(search_box, dr) and dr.y0 < cap_r.y0 and (dr.width >= 30 or dr.height >= 30):
                enclosed_prose = sum(
                    len(lt) for lr, lt, is_p in text_lines if is_p and rect_intersects(dr, lr)
                )
                if enclosed_prose <= 85:
                    cand_visuals.append(dr)

        if not cand_visuals:
            continue

        near_visuals = [v for v in cand_visuals if (cap_r.y0 - v.y1) <= 95.0]
        if not near_visuals:
            continue

        anchor = max(near_visuals, key=lambda r: r.y1)
        fig_box = anchor
        for _ in range(4):
            expanded = rect_expand(fig_box, 22.0)
            for v in cand_visuals:
                if rect_intersects(expanded, v):
                    fig_box = fig_box | v

        # Label pendek hanya digabung jika berada di dalam rentang y gambar atau terhubung garis vektor
        label_zone = pymupdf.Rect(
            max(x_min, fig_box.x0 - 45.0),
            max(42.0, fig_box.y0 - 2.0),
            min(x_max, fig_box.x1 + 45.0),
            min(cap_r.y0 - 2.0, fig_box.y1 + 6.0),
        )
        labels_found: List[str] = []
        for lr, lt, is_p in text_lines:
            if is_p or lr.y1 >= cap_r.y0 - 1.0:
                continue
            if rect_intersects(label_zone, lr) and is_short_diagram_label(lt):
                fig_box = fig_box | lr
                labels_found.append(lt)

        fig_box.y1 = min(fig_box.y1, cap_r.y0 - 2.0)
        trimmed = trim_prose_lines_from_box(fig_box, text_lines, cap_r.y0)
        if trimmed is None:
            continue

        fig_box = rect_expand(trimmed, 3.0) & pymupdf.Rect(0, 0, pw, cap_r.y0 - 1.0)
        if fig_box.width < 65 or fig_box.height < 65:
            continue
        if any(
            rect_intersects(fig_box, prev) and (fig_box & prev).get_area() > 0.55 * fig_box.get_area()
            for prev in used_regions
        ):
            continue

        used_regions.append(fig_box)
        results.append(
            {
                "figure_id": fig_id,
                "caption": cap_txt,
                "bbox": [round(x, 1) for x in (fig_box.x0, fig_box.y0, fig_box.x1, fig_box.y1)],
                "labels": labels_found,
                "extraction_mode": "caption_anchored",
            }
        )

    return results


def extract_uncaptioned_exercise_figures(
    page: pymupdf.Page,
    page_text: str,
    img_rects: List[pymupdf.Rect],
    draw_rects: List[pymupdf.Rect],
    text_lines: List[Tuple[pymupdf.Rect, str, bool]],
    already_used: List[pymupdf.Rect],
) -> List[Dict[str, Any]]:
    """Menangkap gambar soal latihan (Uji Kompetensi/Latihan/Asesmen) yang tidak memakai caption Gambar X.Y."""
    if not (EXERCISE_SECTION_RE.search(page_text) or "perhatikan gambar" in page_text.lower()):
        return []

    pw, ph = page.rect.width, page.rect.height
    draw_clusters = [
        dr for dr in merge_overlapping_rects(draw_rects, margin=8.0)
        if dr.width >= 75 and dr.height >= 55
    ]
    visuals = merge_overlapping_rects(img_rects + draw_clusters, margin=14.0)

    out: List[Dict[str, Any]] = []
    for idx, vbox in enumerate(visuals, 1):
        if vbox.width < 75 or vbox.height < 65:
            continue
        if max(vbox.width / max(1.0, vbox.height), vbox.height / max(1.0, vbox.width)) > 4.5:
            continue
        if any(rect_intersects(vbox, prev) and (vbox & prev).get_area() > 0.4 * vbox.get_area() for prev in already_used):
            continue
        label_zone = pymupdf.Rect(
            max(15.0, vbox.x0 - 25.0),
            max(48.0, vbox.y0 - 2.0),
            min(pw - 15.0, vbox.x1 + 25.0),
            min(ph - 48.0, vbox.y1 + 6.0),
        )
        labels = []
        box = pymupdf.Rect(vbox)
        for lr, lt, is_p in text_lines:
            if not is_p and rect_intersects(label_zone, lr) and is_short_diagram_label(lt):
                if any(k in lt.lower() for k in ("untuk sma", "untuk smp", "untuk smk")):
                    continue
                box = box | lr
                labels.append(lt)
        trimmed = trim_prose_lines_from_box(box, text_lines, ph - 42.0)
        if trimmed is None:
            continue
        trimmed = rect_expand(trimmed, 3.0) & pymupdf.Rect(0, 0, pw, ph - 42.0)
        already_used.append(trimmed)
        out.append(
            {
                "figure_id": f"Soal_Fig_{idx}",
                "caption": "",
                "bbox": [round(x, 1) for x in (trimmed.x0, trimmed.y0, trimmed.x1, trimmed.y1)],
                "labels": labels,
                "extraction_mode": "exercise_unlabelled",
            }
        )
    return out


def is_genuine_question(text: str) -> bool:
    clean = " ".join(text.split())
    if len(clean) < 22 or len(clean) > 1000:
        return False
    if REFLECTION_NOISE_RE.search(clean) or TOC_DOT_RE.search(clean):
        return False
    low = clean.lower()
    if low.startswith(("gambar ", "tabel ", "sumber:", "isbn", "kover bab")):
        if "?" not in clean:
            return False
    if "?" in clean:
        return True
    return bool(QUESTION_VERB_RE.search(clean) and QUESTION_REF_RE.search(clean))


def extract_page_questions(page_text: str) -> List[Dict[str, str]]:
    """Mengekstrak butir pertanyaan/latihan valid dari halaman buku siswa."""
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    is_exercise_page = bool(EXERCISE_SECTION_RE.search(page_text))
    questions: List[Dict[str, str]] = []
    seen: set[str] = set()

    joined = "\n".join(lines)
    item_matches = re.finditer(
        r"(?:^|\n)(\d{1,2}\.\s+.+?)(?=\n\d{1,2}\.\s+|\Z)",
        joined,
        flags=re.DOTALL,
    )
    for m in item_matches:
        block = " ".join(m.group(1).split())
        if not is_genuine_question(block):
            continue
        # Abaikan subbab penjelasan panjang yang kebetulan bernomor "1. Judul Subbab ..." tanpa '?'
        if "?" not in block and not is_exercise_page and len(block) > 260:
            continue
        if "?" in block or QUESTION_REF_RE.search(block) or (is_exercise_page and QUESTION_VERB_RE.search(block)):
            if block not in seen:
                seen.add(block)
                q_fmt = "pilihan_ganda" if re.search(r"\b[A-D]\.\s+.+\b[B-E]\.\s+", block) else "uraian"
                questions.append({"type": "numbered_item", "format": q_fmt, "text": block})

    for sent in re.split(r"(?<=[.?!])\s+", " ".join(lines)):
        s = sent.strip()
        if s in seen:
            continue
        if is_genuine_question(s) and (QUESTION_REF_RE.search(s) or (is_exercise_page and "?" in s)):
            if not any(s in existing["text"] for existing in questions):
                seen.add(s)
                questions.append({"type": "inline_question", "format": "uraian", "text": s})

    return questions


def extract_teacher_answers(pdf_path: Path, book_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    doc = pymupdf.open(pdf_path)
    answers: List[Dict[str, Any]] = []
    for pno, page in enumerate(doc, 1):
        txt = page.get_text("text")
        if is_skip_page(txt, pno):
            continue
        low = txt.lower()
        if any(k in low for k in ("kunci jawaban", "pembahasan", "pedoman penskoran", "rubrik")):
            answers.append(
                {
                    "book_slug": book_meta.get("slug"),
                    "book_title": book_meta.get("title"),
                    "source": book_meta.get("source"),
                    "subject_group": infer_subject_group(book_meta),
                    "level": book_meta.get("level"),
                    "class": book_meta.get("class"),
                    "curriculum": book_meta.get("curriculum"),
                    "page": pno,
                    "text": txt.strip(),
                }
            )
    doc.close()
    return answers


def render_clean_figure(page: pymupdf.Page, bbox: List[float], min_side: int = 300) -> Optional[Image.Image]:
    clip = pymupdf.Rect(*bbox)
    aspect = max(clip.width / max(1.0, clip.height), clip.height / max(1.0, clip.width))
    if aspect > 4.5:
        return None
    dpi = 220
    pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)
    if min(pix.width, pix.height) < min_side:
        scale = min_side / max(1, min(pix.width, pix.height))
        dpi = min(400, int(dpi * scale * 1.05))
        pix = page.get_pixmap(clip=clip, dpi=dpi, alpha=False)

    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    if min(img.size) < min_side:
        return None
    if is_qr_code(img):
        return None
    return img


def process_student_book(
    pdf_path: Path,
    book_meta: Dict[str, Any],
    figures_dir: Path,
    seen_sha256: set[str],
    min_side: int = 300,
    min_sharpness: float = 15.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    doc = pymupdf.open(pdf_path)
    repeated_xrefs = count_repeated_xrefs(doc)
    slug = sanitize_filename(str(book_meta.get("slug") or pdf_path.stem))
    subj = infer_subject_group(book_meta)
    book_fig_dir = figures_dir / book_meta.get("source", "other") / subj / slug
    book_fig_dir.mkdir(parents=True, exist_ok=True)

    extracted_figs: List[Dict[str, Any]] = []
    extracted_qs: List[Dict[str, Any]] = []

    for pno, page in enumerate(doc, 1):
        txt = page.get_text("text")
        if is_skip_page(txt, pno):
            continue

        img_rects, draw_rects, text_blocks, text_lines = filter_page_visuals(page, repeated_xrefs)
        figs = extract_caption_figures(page, pno, img_rects, draw_rects, text_blocks, text_lines)
        used = [pymupdf.Rect(*f["bbox"]) for f in figs]
        figs.extend(extract_uncaptioned_exercise_figures(page, txt, img_rects, draw_rects, text_lines, used))

        qs = extract_page_questions(txt)
        is_ex_page = bool(EXERCISE_SECTION_RE.search(txt))

        if qs and (figs or QUESTION_REF_RE.search(txt) or is_ex_page):
            for qi, q in enumerate(qs, 1):
                extracted_qs.append(
                    {
                        "book_slug": slug,
                        "book_title": book_meta.get("title"),
                        "source": book_meta.get("source"),
                        "subject_group": subj,
                        "level": book_meta.get("level"),
                        "class": book_meta.get("class"),
                        "page": pno,
                        "question_idx": qi,
                        "question_type": q["type"],
                        "question_format": q["format"],
                        "is_exercise_section": is_ex_page,
                        "has_figure_ref": bool(QUESTION_REF_RE.search(q["text"])),
                        "question_text": q["text"],
                        "page_figures": [f["figure_id"] for f in figs],
                    }
                )

        for fi, fig in enumerate(figs, 1):
            img = render_clean_figure(page, fig["bbox"], min_side=min_side)
            if img is None:
                continue
            sharp = compute_sharpness(img)
            if sharp < min_sharpness:
                continue

            fig_tag = sanitize_filename(fig["figure_id"]).lower()
            out_path = book_fig_dir / f"p{pno:03d}_{fi:02d}_{fig_tag}.png"
            img.save(out_path, format="PNG")

            sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
            if sha in seen_sha256:
                out_path.unlink(missing_ok=True)
                continue
            seen_sha256.add(sha)

            dhash = compute_dhash(img)
            extracted_figs.append(
                {
                    "image_path": str(out_path.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "book_slug": slug,
                    "book_title": book_meta.get("title"),
                    "source": book_meta.get("source"),
                    "subject_group": subj,
                    "level": book_meta.get("level"),
                    "class": book_meta.get("class"),
                    "page": pno,
                    "figure_id": fig["figure_id"],
                    "caption": fig["caption"],
                    "extraction_mode": fig["extraction_mode"],
                    "labels": fig["labels"],
                    "width": img.width,
                    "height": img.height,
                    "sharpness": sharp,
                    "sha256": sha,
                    "dhash": dhash,
                    "same_page_questions": [q["text"] for q in qs],
                }
            )

    doc.close()
    return extracted_figs, extracted_qs


def _process_book_task(
    task: Tuple[Dict[str, Any], str, str, int]
) -> Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    item, books_dir_str, figures_dir_str, min_side = task
    source = item.get("source", "other")
    slug = sanitize_filename(str(item.get("slug") or item.get("title")))
    pdf_path = Path(books_dir_str) / source / f"{slug}.pdf"
    if is_teacher_guide(item):
        ans = extract_teacher_answers(pdf_path, item)
        return ("BG", pdf_path.name, [], [], ans)
    figs, qs = process_student_book(
        pdf_path=pdf_path,
        book_meta=item,
        figures_dir=Path(figures_dir_str),
        seen_sha256=set(),
        min_side=min_side,
    )
    return ("BS", pdf_path.name, figs, qs, [])


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Ekstrak gambar diagram dan soal dari PDF SIBI.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--books-dir", type=Path, default=DEFAULT_BOOKS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit-books", type=int, default=0, help="Batasi jumlah buku untuk uji cepat")
    parser.add_argument("--slugs", nargs="*", default=None, help="Proses slug tertentu saja")
    parser.add_argument("--min-side", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    with open(args.catalog, "r", encoding="utf-8") as f:
        catalog: List[Dict[str, Any]] = json.load(f)

    catalog = [x for x in catalog if x.get("source") in ("kurmer", "k13")]
    if args.slugs:
        allowed = set(args.slugs)
        catalog = [x for x in catalog if x.get("slug") in allowed]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.out_dir / "figures"

    tasks: List[Tuple[Dict[str, Any], str, str, int]] = []
    for item in catalog:
        source = item.get("source", "other")
        slug = sanitize_filename(str(item.get("slug") or item.get("title")))
        pdf_path = args.books_dir / source / f"{slug}.pdf"
        if not pdf_path.exists():
            continue
        tasks.append((item, str(args.books_dir), str(figures_dir), args.min_side))
        if args.limit_books and len(tasks) >= args.limit_books:
            break

    seen_sha256: set[str] = set()
    all_figures: List[Dict[str, Any]] = []
    all_questions: List[Dict[str, Any]] = []
    all_answers: List[Dict[str, Any]] = []

    def collect_result(kind: str, fname: str, figs: List[Dict[str, Any]], qs: List[Dict[str, Any]], ans: List[Dict[str, Any]]) -> None:
        if kind == "BG":
            all_answers.extend(ans)
            print(f"[BG] {fname:<62} -> {len(ans):>3} halaman kunci/rubrik", flush=True)
            return
        kept_figs = []
        for f in figs:
            sha = f["sha256"]
            if sha in seen_sha256:
                (ROOT_DIR / f["image_path"]).unlink(missing_ok=True)
                continue
            seen_sha256.add(sha)
            kept_figs.append(f)
        all_figures.extend(kept_figs)
        all_questions.extend(qs)
        print(f"[BS] {fname:<62} -> {len(kept_figs):>3} gambar, {len(qs):>3} soal", flush=True)

    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            collect_result(*_process_book_task(t))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(_process_book_task, tasks):
                collect_result(*res)

    processed_books = len(tasks)

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.out_dir / "figures.jsonl", all_figures)
    write_jsonl(args.out_dir / "questions_raw.jsonl", all_questions)
    write_jsonl(args.out_dir / "teacher_answers_raw.jsonl", all_answers)

    summary = {
        "books_processed": processed_books,
        "total_figures": len(all_figures),
        "total_questions": len(all_questions),
        "total_teacher_answer_pages": len(all_answers),
        "figures_by_subject": dict(Counter(x["subject_group"] for x in all_figures)),
        "figures_by_source": dict(Counter(x["source"] for x in all_figures)),
        "questions_by_subject": dict(Counter(x["subject_group"] for x in all_questions)),
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== RINGKASAN EKSTRAKSI SIBI ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
