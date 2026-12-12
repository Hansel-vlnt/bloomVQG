"""Modul Object Detection untuk Diagram Edukasi (Jalur A).
Mengombinasikan analisis kontur geometri OpenCV dengan wrapper Ultralytics YOLO jika tersedia.
"""

import os
from typing import Dict, List, Any, Optional
import cv2
import numpy as np


class DiagramObjectDetector:
    """Detektor entitas visual diagram menggunakan deteksi kontur dan geometri adaptif."""

    def __init__(self, yolo_model_path: Optional[str] = None):
        self.yolo_model = None
        if yolo_model_path and os.path.exists(yolo_model_path):
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(yolo_model_path)
            except Exception as e:
                print(f"[ObjectDetector] Peringatan: Gagal memuat YOLO ({e}), beralih ke detektor geometri OpenCV.")

    def detect_entities(self, image_path: str) -> List[Dict[str, Any]]:
        """Mendeteksi entitas visual dan bentuk geometri pada diagram."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")

        # Jika model YOLO tersedia
        if self.yolo_model is not None:
            results = self.yolo_model(image_path, verbose=False)
            boxes_out = []
            for r in results:
                for box in r.boxes:
                    coords = box.xyxy[0].tolist()
                    cls_id = int(box.cls[0].item())
                    name = r.names.get(cls_id, f"obj_{cls_id}")
                    conf = float(box.conf[0].item())
                    boxes_out.append({
                        "bbox": coords,
                        "label": name,
                        "confidence": conf
                    })
            if boxes_out:
                return boxes_out

        # Detektor Geometri & Kontur Diagram OpenCV (Robust Fallback)
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Gagal membaca citra dengan OpenCV: {image_path}")

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Threshold adaptif untuk memisahkan garis diagram dari latar belakang
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 30, 150)
        
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected_objects = []
        min_area = (w * h) * 0.005  # Abaikan noise titik kecil (< 0.5% luas)

        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            
            # Klasifikasi bentuk geometri sederhana
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            num_vertices = len(approx)

            if num_vertices == 3:
                shape_label = "segitiga (triangle)"
            elif num_vertices == 4:
                aspect_ratio = bw / float(bh)
                shape_label = "persegi (square)" if 0.9 <= aspect_ratio <= 1.1 else "persegi_panjang (rectangle)"
            elif num_vertices > 6:
                shape_label = "lingkaran/elips atau kurva tertutup"
            else:
                shape_label = "bangun_poligon/komponen_diagram"

            detected_objects.append({
                "bbox": [x, y, x + bw, y + bh],
                "label": shape_label,
                "confidence": 0.95,
                "area": area
            })

        # Urutkan berdasarkan area terbesar ke terkecil
        detected_objects.sort(key=lambda o: o.get("area", 0), reverse=True)

        # Jika tidak ada kontur signifikan (misal gambar bersih atau teks dominan), jadikan kanvas utama sebagai objek
        if not detected_objects:
            detected_objects.append({
                "bbox": [int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)],
                "label": "bidang_diagram_utama",
                "confidence": 1.0
            })

        return detected_objects
