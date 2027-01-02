"""Modul Ekstraksi Teks dan Notasi Diagram (Jalur A).
Menggunakan RapidOCR ONNX CPU (kamus Latin) dengan pembesaran 2x bicubic, tepi putih,
serta perapian angka-satuan konservatif sesuai Proposal Bab III dan Lampiran 3.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List

import cv2
import numpy as np

UNIT_SEPARATION_RE = re.compile(
    r"(?<=\d)(?=(?:cm|mm|km|dm|mg|kg|mL|L|Hz|kHz|MHz|kJ|J|kW|W|mV|kV|V|mA|A|ohm|mol|atm|Pa|kPa|N|m|s|g|K)\b)"
)
# Sesuai Lampiran 3 ("kamus Latin"): saring glif CJK/Kana/Hangul nyasar hasil salah baca garis/simbol RapidOCR
NON_LATIN_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]+")


def load_bgr_image(image_path: str) -> np.ndarray:
    """Membaca citra ke BGR uint8; PNG transparan (RGBA/BGRA) dikomposit di atas latar putih."""
    raw = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"Gagal membaca citra dengan OpenCV: {image_path}")
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    if raw.ndim == 2:
        return cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if raw.ndim == 3 and raw.shape[2] == 4:
        alpha = raw[:, :, 3:4].astype(np.float32) / 255.0
        bgr = raw[:, :, :3].astype(np.float32)
        return np.clip(bgr * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    return raw[:, :, :3]


def clean_ocr_text(text: str) -> str:
    """Rapikan spasi, saring noise CJK non-Latin, dan pisahkan angka dengan satuan umum."""
    cleaned = NON_LATIN_CJK_RE.sub(" ", str(text))
    normalized = " ".join(cleaned.split())
    return UNIT_SEPARATION_RE.sub(" ", normalized).strip()


def _is_mergeable_phrase_token(text: str) -> bool:
    """True hanya untuk fragmen kata/frasa teks (bukan angka, rumus, atau simbol sel tunggal)."""
    t = text.strip()
    if len(t) <= 3:
        return False
    if t[0].isdigit() or any(ch in t for ch in ("=", ":", "|", "/", "<", ">")):
        return False
    return any(ch.isalpha() for ch in t)


def merge_multiline_phrases(ocr_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Menggabungkan kotak OCR multi-baris yang rapat vertikal pada kolom sama menjadi frasa utuh."""
    if len(ocr_items) <= 1:
        return ocr_items

    ordered = sorted(ocr_items, key=lambda it: (it["bbox"][1], it["bbox"][0]))
    merged: List[Dict[str, Any]] = []
    line_counts: List[int] = []

    for item in ordered:
        bx1, by1, bx2, by2 = item["bbox"]
        bh = max(1, by2 - by1)
        bw = max(1, bx2 - bx1)
        bcx = 0.5 * (bx1 + bx2)

        best_idx = -1
        best_gap = float("inf")
        if _is_mergeable_phrase_token(item["text"]):
            for idx, prev in enumerate(merged):
                if line_counts[idx] >= 4:
                    continue
                if not _is_mergeable_phrase_token(prev["text"]):
                    continue
                px1, py1, px2, py2 = prev["bbox"]
                ph = max(1, (py2 - py1) / float(line_counts[idx]))
                pw = max(1, px2 - px1)
                pcx = 0.5 * (px1 + px2)

                v_gap = by1 - py2
                if v_gap < -0.25 * min(ph, bh) or v_gap > 0.55 * min(ph, bh):
                    continue
                h_ratio = bh / max(1.0, ph)
                if not (0.65 <= h_ratio <= 1.55):
                    continue

                h_overlap = min(px2, bx2) - max(px1, bx1)
                aligned = (
                    h_overlap >= 0.30 * min(pw, bw)
                    or abs(bx1 - px1) <= 0.60 * min(ph, bh)
                    or abs(bcx - pcx) <= 0.45 * max(pw, bw)
                )
                if aligned and v_gap < best_gap:
                    best_gap = v_gap
                    best_idx = idx

        if best_idx >= 0:
            prev = merged[best_idx]
            px1, py1, px2, py2 = prev["bbox"]
            n_prev = line_counts[best_idx]
            new_conf = round((prev["confidence"] * n_prev + item["confidence"]) / (n_prev + 1), 3)
            merged[best_idx] = {
                "bbox": [min(px1, bx1), min(py1, by1), max(px2, bx2), max(py2, by2)],
                "text": f"{prev['text']} {item['text']}".strip(),
                "confidence": new_conf,
                "uncertain": bool(prev["uncertain"] or item["uncertain"]),
            }
            line_counts[best_idx] = n_prev + 1
        else:
            merged.append(dict(item))
            line_counts.append(1)

    return merged


class DiagramOCRExtractor:
    """Ekstraktor teks diagram berbasis RapidOCR ONNX pada CPU."""

    def __init__(
        self,
        upscale_factor: float = 2.0,
        border_px: int = 20,
        conf_threshold: float = 0.45,
        max_upscaled_side: int = 1600,
    ):
        self.upscale_factor = upscale_factor
        self.border_px = border_px
        self.conf_threshold = conf_threshold
        self.max_upscaled_side = max_upscaled_side
        self.reader = None
        self._init_reader()

    def _init_reader(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            self.reader = RapidOCR()
        except Exception as exc:
            print(f"[OCRExtractor] Peringatan: Inisialisasi RapidOCR gagal ({exc}).")
            self.reader = None

    def extract_texts(self, image_path: str) -> List[Dict[str, Any]]:
        """Mengekstrak teks beserta kotak lokasi ternormalisasi ke piksel citra asli."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")
        if self.reader is None:
            return []

        img_bgr = load_bgr_image(image_path)

        orig_h, orig_w = img_bgr.shape[:2]
        # RapidOCR mengharapkan input numpy ndarray dalam format BGR (OpenCV).
        # Citra kecil/sedang di-upscale 2x bicubic (Lampiran 3); citra besar dibatasi max_upscaled_side agar efisien di CPU.
        eff_scale = self.upscale_factor
        if self.max_upscaled_side > 0 and max(orig_w, orig_h) > 0:
            eff_scale = max(1.0, min(eff_scale, self.max_upscaled_side / float(max(orig_w, orig_h))))

        if eff_scale > 1.0:
            img_proc = cv2.resize(
                img_bgr,
                None,
                fx=eff_scale,
                fy=eff_scale,
                interpolation=cv2.INTER_CUBIC,
            )
        else:
            img_proc = img_bgr

        pad = self.border_px
        if pad > 0:
            img_proc = cv2.copyMakeBorder(
                img_proc, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)
            )

        try:
            raw_ocr, _ = self.reader(img_proc)
        except Exception as exc:
            print(f"[OCRExtractor] Error eksekusi RapidOCR: {exc}")
            return []

        if not raw_ocr:
            return []

        results: List[Dict[str, Any]] = []
        scale = max(1e-6, eff_scale)
        for item in raw_ocr:
            bbox_poly, text_val, conf = item
            text_clean = clean_ocr_text(text_val)
            if not text_clean:
                continue
            xs = [(float(p[0]) - pad) / scale for p in bbox_poly]
            ys = [(float(p[1]) - pad) / scale for p in bbox_poly]
            x1 = max(0, min(orig_w, int(round(min(xs)))))
            y1 = max(0, min(orig_h, int(round(min(ys)))))
            x2 = max(x1 + 1, min(orig_w, int(round(max(xs)))))
            y2 = max(y1 + 1, min(orig_h, int(round(max(ys)))))
            conf_f = round(float(conf), 3)
            results.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "text": text_clean,
                    "confidence": conf_f,
                    "uncertain": conf_f < self.conf_threshold,
                }
            )
        return merge_multiline_phrases(results)
