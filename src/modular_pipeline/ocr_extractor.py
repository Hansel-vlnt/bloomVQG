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


def clean_ocr_text(text: str) -> str:
    """Rapikan spasi, saring noise CJK non-Latin, dan pisahkan angka dengan satuan umum."""
    cleaned = NON_LATIN_CJK_RE.sub(" ", str(text))
    normalized = " ".join(cleaned.split())
    return UNIT_SEPARATION_RE.sub(" ", normalized).strip()


class DiagramOCRExtractor:
    """Ekstraktor teks diagram berbasis RapidOCR ONNX pada CPU."""

    def __init__(
        self,
        upscale_factor: float = 2.0,
        border_px: int = 20,
        conf_threshold: float = 0.45,
    ):
        self.upscale_factor = upscale_factor
        self.border_px = border_px
        self.conf_threshold = conf_threshold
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

        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Gagal membaca citra dengan OpenCV: {image_path}")

        orig_h, orig_w = img_bgr.shape[:2]
        # RapidOCR mengharapkan input numpy ndarray dalam format BGR (OpenCV)
        if self.upscale_factor > 1.0:
            img_proc = cv2.resize(
                img_bgr,
                None,
                fx=self.upscale_factor,
                fy=self.upscale_factor,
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
        scale = max(1e-6, self.upscale_factor)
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
        return results
