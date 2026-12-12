"""Modul Ekstraksi Teks dan Notasi Diagram (OCR Extractor).
Menggunakan EasyOCR dengan deteksi kompatibilitas arsitektur perangkat untuk membaca label diagram.
"""

import os
from typing import Dict, List, Any, Optional
import torch


class DiagramOCRExtractor:
    """Ekstraktor teks pada diagram materi ajar edukatif."""

    def __init__(self, languages: Optional[List[str]] = None):
        self.languages = languages or ["id", "en"]
        self.reader = None
        self._init_reader()

    def _init_reader(self):
        """Inisialisasi engine OCR dengan fallback aman CPU/GPU."""
        try:
            import easyocr
            # Periksa apakah arsitektur GPU didukung oleh build PyTorch saat ini (SM <= 9)
            use_gpu = False
            if torch.cuda.is_available():
                try:
                    major_cc = torch.cuda.get_device_capability()[0]
                    if major_cc <= 9:
                        use_gpu = True
                except Exception:
                    use_gpu = False

            # Inisialisasi reader (CPU fallback menjamin 100% stabilitas jika GPU arsitektur lebih baru)
            self.reader = easyocr.Reader(self.languages, gpu=use_gpu, verbose=False)
        except Exception as e:
            print(f"[OCRExtractor] Peringatan: Inisialisasi EasyOCR gagal ({e}). Menggunakan mode fallback.")
            self.reader = None

    def extract_texts(self, image_path: str) -> List[Dict[str, Any]]:
        """Mengekstrak teks beserta koordinat kotak pembatas pada diagram."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")

        extracted_results = []

        if self.reader is not None:
            try:
                # Format EasyOCR: [([[x1,y1], [x2,y1], [x2,y2], [x1,y2]], 'teks', confidence), ...]
                raw_ocr = self.reader.readtext(image_path)
                for bbox_poly, text_val, conf in raw_ocr:
                    text_clean = str(text_val).strip()
                    if not text_clean:
                        continue

                    # Konversi poligon 4 titik ke [x_min, y_min, x_max, y_max]
                    xs = [p[0] for p in bbox_poly]
                    ys = [p[1] for p in bbox_poly]
                    x_min, x_max = min(xs), max(xs)
                    y_min, y_max = min(ys), max(ys)

                    extracted_results.append({
                        "bbox": [int(x_min), int(y_min), int(x_max), int(y_max)],
                        "text": text_clean,
                        "confidence": round(float(conf), 2)
                    })
            except Exception as e:
                print(f"[OCRExtractor] Error eksekusi OCR: {e}")

        return extracted_results
