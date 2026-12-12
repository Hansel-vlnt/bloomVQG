"""Modul Fact Fusion: Menyelaraskan luaran spasial Object Detection & OCR menjadi JSON Terstruktur.
Menghubungkan geometri 2D, teks label, dan relasi topologi diagram ke representasi simbolik eksplisit.
"""

import math
from typing import Dict, List, Any, Tuple, Optional


class FactFusionEngine:
    """Mesin penyelarasan spasial dan pembentukan fakta terstruktur dari elemen visual diagram."""

    def __init__(self, proximity_threshold: float = 250.0):
        # Threshold jarak Euclidean maksimum (dalam skala normalisasi 0-1000) untuk asosiasi label ke objek
        self.proximity_threshold = proximity_threshold

    @staticmethod
    def normalize_box(box: List[float], img_w: int, img_h: int) -> List[int]:
        """Menormalkan koordinat [x1, y1, x2, y2] ke skala integer [0, 1000]."""
        x1, y1, x2, y2 = box
        nx1 = max(0, min(1000, int(round((x1 / img_w) * 1000))))
        ny1 = max(0, min(1000, int(round((y1 / img_h) * 1000))))
        nx2 = max(0, min(1000, int(round((x2 / img_w) * 1000))))
        ny2 = max(0, min(1000, int(round((y2 / img_h) * 1000))))
        return [nx1, ny1, nx2, ny2]

    @staticmethod
    def get_centroid(box: List[int]) -> Tuple[int, int]:
        """Menghitung titik pusat (centroid) kotak pembatas [x1, y1, x2, y2]."""
        cx = (box[0] + box[2]) // 2
        cy = (box[1] + box[3]) // 2
        return cx, cy

    @staticmethod
    def is_contained(point: Tuple[int, int], box: List[int]) -> bool:
        """Memeriksa apakah sebuah titik berada di dalam kotak pembatas."""
        px, py = point
        return box[0] <= px <= box[2] and box[1] <= py <= box[3]

    @staticmethod
    def calculate_direction(p_from: Tuple[int, int], p_to: Tuple[int, int]) -> str:
        """Menghitung arah kardinal relatif dari p_to terhadap p_from."""
        dx = p_to[0] - p_from[0]
        dy = p_to[1] - p_from[1]
        
        if abs(dx) < 30 and abs(dy) < 30:
            return "di dalam / sangat dekat"
        
        angle = math.degrees(math.atan2(dy, dx))
        if -45 <= angle <= 45:
            return "sebelah kanan"
        elif 45 < angle <= 135:
            return "sebelah bawah"
        elif -135 <= angle < -45:
            return "sebelah atas"
        else:
            return "sebelah kiri"

    def fuse(
        self,
        image_width: int,
        image_height: int,
        detected_objects: List[Dict[str, Any]],
        extracted_texts: List[Dict[str, Any]],
        domain: str = "Sains/Matematika"
    ) -> Dict[str, Any]:
        """Menggabungkan entitas objek dan teks ke dalam skema JSON Fakta Visual."""
        normalized_objects = []
        for i, obj in enumerate(detected_objects):
            raw_box = obj.get("bbox", [0, 0, image_width, image_height])
            norm_box = self.normalize_box(raw_box, image_width, image_height)
            cx, cy = self.get_centroid(norm_box)
            normalized_objects.append({
                "id": f"obj_{i+1}",
                "label": obj.get("label", "entitas_visual"),
                "confidence": round(float(obj.get("confidence", 1.0)), 2),
                "bbox_norm_1000": norm_box,
                "centroid": [cx, cy],
                "associated_labels": []
            })

        normalized_texts = []
        for j, txt in enumerate(extracted_texts):
            raw_box = txt.get("bbox", [0, 0, 50, 50])
            norm_box = self.normalize_box(raw_box, image_width, image_height)
            cx, cy = self.get_centroid(norm_box)
            text_str = txt.get("text", "").strip()
            if text_str:
                normalized_texts.append({
                    "id": f"txt_{j+1}",
                    "text": text_str,
                    "bbox_norm_1000": norm_box,
                    "centroid": [cx, cy],
                    "target_object": None,
                    "relative_position": "tidak terikat"
                })

        # Penyelarasan Spasial: Menghubungkan Teks ke Objek
        for txt_entry in normalized_texts:
            t_center = tuple(txt_entry["centroid"])
            closest_obj = None
            min_dist = float("inf")
            inside_obj = None

            for obj_entry in normalized_objects:
                o_box = obj_entry["bbox_norm_1000"]
                o_center = tuple(obj_entry["centroid"])

                # Cek apakah teks berada di dalam kotak objek
                if self.is_contained(t_center, o_box):
                    inside_obj = obj_entry
                    break

                # Hitung jarak Euclidean antarpusat
                dist = math.hypot(t_center[0] - o_center[0], t_center[1] - o_center[1])
                if dist < min_dist:
                    min_dist = dist
                    closest_obj = obj_entry

            if inside_obj:
                txt_entry["target_object"] = inside_obj["id"]
                txt_entry["relative_position"] = "di dalam entitas"
                inside_obj["associated_labels"].append(txt_entry["text"])
            elif closest_obj and min_dist <= self.proximity_threshold:
                direction = self.calculate_direction(tuple(closest_obj["centroid"]), t_center)
                txt_entry["target_object"] = closest_obj["id"]
                txt_entry["relative_position"] = direction
                closest_obj["associated_labels"].append(f"{txt_entry['text']} ({direction})")

        # Sintesis Kalimat Fakta Eksplisit
        explicit_facts = []
        for obj in normalized_objects:
            labels_desc = ", ".join(obj["associated_labels"]) if obj["associated_labels"] else "tanpa label penjelas"
            fact = f"Entitas visual '{obj['label']}' terdeteksi pada posisi koordinat {obj['bbox_norm_1000']} dengan label: [{labels_desc}]."
            explicit_facts.append(fact)

        unassigned_texts = [t["text"] for t in normalized_texts if not t["target_object"]]
        if unassigned_texts:
            explicit_facts.append(f"Teks/keterangan tambahan pada diagram: {', '.join(unassigned_texts)}.")

        return {
            "metadata": {
                "domain": domain,
                "canvas_resolution": [image_width, image_height],
                "total_objects": len(normalized_objects),
                "total_text_labels": len(normalized_texts)
            },
            "visual_entities": normalized_objects,
            "text_annotations": normalized_texts,
            "explicit_facts": explicit_facts
        }

    def to_prompt_context(self, fusion_output: Dict[str, Any]) -> str:
        """Mengonversi hasil fusi fakta visual ke string terstruktur untuk prompt LLM."""
        lines = [
            "=== FAKTA VISUAL TERVERIFIKASI DARI DIAGRAM (GROUNDED FACTS) ===",
            f"Domain: {fusion_output['metadata']['domain']}",
            f"Jumlah Objek Visual: {fusion_output['metadata']['total_objects']}",
            "Rincian Fakta Teramati:"
        ]
        for fact in fusion_output["explicit_facts"]:
            lines.append(f"- {fact}")
        lines.append("Catatan: Jangan mengarang elemen visual atau teks yang tidak tercantum dalam fakta di atas.")
        return "\n".join(lines)
