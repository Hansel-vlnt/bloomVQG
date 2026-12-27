"""Modul Object Detection untuk Diagram Edukasi (Jalur A).
Mengombinasikan deteksi geometri OpenCV (text-masking OCR, threshold adaptif, segmentasi warna maks. 400 px)
dengan aktivasi YOLO bersyarat khusus mata pelajaran Fisika (letterbox 640x640).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def letterbox_padding(
    img_bgr: np.ndarray, size: int = 640, fill: Tuple[int, int, int] = (255, 255, 255)
) -> Tuple[np.ndarray, float, int, int]:
    """Menyesuaikan citra ke size x size tanpa mengubah rasio aspek memakai padding tepi putih."""
    h, w = img_bgr.shape[:2]
    scale = min(size / float(w), size / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


class DiagramObjectDetector:
    """Detektor entitas visual diagram dengan YOLO bersyarat Fisika dan fallback OpenCV."""

    def __init__(
        self,
        yolo_model_path: Optional[str] = None,
        yolo_conf_threshold: float = 0.50,
    ):
        self.yolo_model_path = yolo_model_path
        self.yolo_conf_threshold = yolo_conf_threshold
        self.yolo_model = None
        if yolo_model_path and os.path.exists(yolo_model_path):
            try:
                from ultralytics import YOLO

                self.yolo_model = YOLO(yolo_model_path)
            except Exception as exc:
                print(
                    f"[ObjectDetector] Peringatan: Gagal memuat YOLO ({exc}), beralih ke OpenCV."
                )

    @staticmethod
    def _is_physics_domain(subject_domain: str) -> bool:
        low = (subject_domain or "").lower()
        return ("fisika" in low) or ("physics" in low)

    @staticmethod
    def _apply_text_masking(
        gray: np.ndarray, text_boxes: Optional[List[List[int]]], pad: int = 2
    ) -> np.ndarray:
        """Menutupi kotak teks OCR dengan warna latar median agar huruf tidak terbaca sebagai kontur."""
        if not text_boxes:
            return gray
        masked = gray.copy()
        h, w = masked.shape[:2]
        bg_val = int(np.median(masked))
        for box in text_boxes:
            if len(box) != 4:
                continue
            x1 = max(0, int(box[0]) - pad)
            y1 = max(0, int(box[1]) - pad)
            x2 = min(w, int(box[2]) + pad)
            y2 = min(h, int(box[3]) + pad)
            if x2 > x1 and y2 > y1:
                masked[y1:y2, x1:x2] = bg_val
        return masked

    @staticmethod
    def _hue_to_color_name(hue: float) -> str:
        """Memetakan nilai Hue OpenCV [0..179] ke nama warna dasar Bahasa Indonesia."""
        if hue < 10 or hue >= 165:
            return "merah"
        if hue < 22:
            return "oranye"
        if hue < 36:
            return "kuning"
        if hue < 85:
            return "hijau"
        if hue < 130:
            return "biru"
        return "ungu"

    @staticmethod
    def _segment_color_regions(
        img_bgr: np.ndarray, max_side: int = 400, include_color_name: bool = True
    ) -> List[Dict[str, Any]]:
        """Segmentasi blok warna datar pada salinan citra bersisi maks. 400 piksel (mis. Biologi)."""
        h, w = img_bgr.shape[:2]
        scale = min(1.0, max_side / float(max(h, w)))
        small = (
            cv2.resize(img_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))))
            if scale < 1.0
            else img_bgr
        )
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        # Filter wilayah berwarna nyata (bukan latar putih/abu-abu/hitam netral)
        color_mask = cv2.inRange(hsv, np.array([0, 45, 45]), np.array([179, 255, 245]))
        if int(cv2.countNonZero(color_mask)) < (small.shape[0] * small.shape[1] * 0.02):
            return []
        kernel = np.ones((5, 5), np.uint8)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
        cnts, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = small.shape[0] * small.shape[1] * 0.015
        regions: List[Dict[str, Any]] = []
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            sx, sy, sbw, sbh = cv2.boundingRect(cnt)
            roi_mask = color_mask[sy : sy + sbh, sx : sx + sbw]
            roi_hue = hsv[sy : sy + sbh, sx : sx + sbw, 0][roi_mask > 0]
            color_tag = (
                f"wilayah_berwarna ({DiagramObjectDetector._hue_to_color_name(float(np.median(roi_hue)))})"
                if (include_color_name and roi_hue.size > 0)
                else "wilayah_berwarna"
            )
            x1, y1 = int(round(sx / scale)), int(round(sy / scale))
            x2, y2 = int(round((sx + sbw) / scale)), int(round((sy + sbh) / scale))
            regions.append(
                {
                    "bbox": [x1, y1, min(w, x2), min(h, y2)],
                    "label": color_tag,
                    "confidence": 0.7,
                    "source": "color_region",
                    "area": float(area / (scale * scale)),
                }
            )
        regions.sort(key=lambda o: o["area"], reverse=True)
        return regions[:8]

    def detect_entities(
        self,
        image_path: str,
        subject_domain: str = "Sains/Matematika",
        text_boxes: Optional[List[List[int]]] = None,
    ) -> List[Dict[str, Any]]:
        """Mendeteksi entitas visual dengan YOLO bersyarat Fisika dan fallback OpenCV."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")

        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError(f"Gagal membaca citra dengan OpenCV: {image_path}")
        orig_h, orig_w = img_bgr.shape[:2]

        # YOLO hanya diaktifkan jika mata pelajaran Fisika dan bobot tersedia
        if self.yolo_model is not None and self._is_physics_domain(subject_domain):
            padded, scale, pad_x, pad_y = letterbox_padding(img_bgr, size=640)
            # Ultralytics mengharapkan input numpy ndarray dalam format BGR (OpenCV)
            results = self.yolo_model(padded, conf=self.yolo_conf_threshold, verbose=False)
            boxes_out: List[Dict[str, Any]] = []
            for r in results:
                for box in r.boxes:
                    conf = float(box.conf[0].item())
                    if conf < self.yolo_conf_threshold:
                        continue
                    px1, py1, px2, py2 = box.xyxy[0].tolist()
                    x1 = max(0, min(orig_w, int(round((px1 - pad_x) / scale))))
                    y1 = max(0, min(orig_h, int(round((py1 - pad_y) / scale))))
                    x2 = max(x1 + 1, min(orig_w, int(round((px2 - pad_x) / scale))))
                    y2 = max(y1 + 1, min(orig_h, int(round((py2 - pad_y) / scale))))
                    cls_id = int(box.cls[0].item())
                    name = r.names.get(cls_id, f"obj_{cls_id}")
                    boxes_out.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "label": name,
                            "confidence": round(conf, 3),
                            "source": "yolo",
                        }
                    )
            if boxes_out:
                # Gate presisi rangkaian Fisika (kalibrasi pada val): cegah false trigger tunggal berkeyakinan rendah
                max_conf = max(b["confidence"] for b in boxes_out)
                is_valid_circuit = (len(boxes_out) >= 2 and max_conf >= 0.62) or (
                    len(boxes_out) == 1 and max_conf >= 0.75
                )
                if is_valid_circuit:
                    return boxes_out

        # Cabang OpenCV (grayscale -> blur -> text-masking -> threshold adaptif -> kontur)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        masked = self._apply_text_masking(blurred, text_boxes)
        binary = cv2.adaptiveThreshold(
            masked, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_objects: List[Dict[str, Any]] = []
        min_area = (orig_w * orig_h) * 0.005

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            num_vertices = len(approx)

            # Kontur pembungkus penuh (>=80% kanvas) pada non-Matematika adalah bingkai tabel/grafik, bukan bangun geometri tunggal
            is_math = "matematika" in (subject_domain or "").lower() or "math" in (subject_domain or "").lower()
            if (not is_math) and (bw >= 0.85 * orig_w and bh >= 0.85 * orig_h):
                shape_label = "bingkai_diagram"
            elif num_vertices == 2:
                shape_label = "garis/panah (line)"
            elif num_vertices == 3:
                shape_label = "segitiga (triangle)"
            elif num_vertices == 4:
                aspect_ratio = bw / float(max(1, bh))
                shape_label = "persegi (square)" if 0.9 <= aspect_ratio <= 1.1 else "persegi_panjang (rectangle)"
            elif num_vertices > 6:
                circularity = (4 * np.pi * area) / max(1e-6, peri * peri)
                shape_label = "lingkaran/elips" if circularity >= 0.45 else "kurva/bangun_kompleks"
            else:
                shape_label = "bangun_poligon/komponen_diagram"

            detected_objects.append(
                {
                    "bbox": [x, y, x + bw, y + bh],
                    "label": shape_label,
                    "confidence": 0.85,
                    "source": "opencv",
                    "area": float(area),
                }
            )

        # Gabungkan wilayah berwarna datar (maks. 400 px); nama warna dominan hanya untuk citra minim teks agar tidak mengalihkan grafik berlabel
        if "biologi" in (subject_domain or "").lower() or "kimia" in (subject_domain or "").lower() or not detected_objects:
            sparse_text = len(text_boxes or []) <= 4
            detected_objects.extend(
                self._segment_color_regions(img_bgr, max_side=400, include_color_name=sparse_text)
            )

        detected_objects.sort(key=lambda o: o.get("area", 0.0), reverse=True)
        detected_objects = detected_objects[:20]

        if not detected_objects:
            detected_objects.append(
                {
                    "bbox": [int(orig_w * 0.1), int(orig_h * 0.1), int(orig_w * 0.9), int(orig_h * 0.9)],
                    "label": "bidang_diagram_utama",
                    "confidence": 0.5,
                    "source": "fallback_canvas",
                }
            )

        return detected_objects
