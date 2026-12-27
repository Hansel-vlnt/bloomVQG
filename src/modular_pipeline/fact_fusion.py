"""Modul Fact Fusion: Menyelaraskan luaran spasial Object Detection & OCR menjadi JSON Terstruktur.
Menggunakan shapely untuk relasi poligon/jarak, networkx untuk graf keterhubungan spasial,
dan penandaan "unknown" pada bacaan berkepercayaan rendah sesuai Proposal Bab III & Lampiran 3.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import networkx as nx
from shapely.geometry import Point, box as shapely_box


class FactFusionEngine:
    """Mesin penyelarasan spasial dan pembentukan fakta terstruktur dari elemen visual diagram."""

    def __init__(self, proximity_threshold: float = 250.0, conf_threshold: float = 0.45):
        self.proximity_threshold = proximity_threshold
        self.conf_threshold = conf_threshold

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
        return (box[0] + box[2]) // 2, (box[1] + box[3]) // 2

    @staticmethod
    def is_contained(point: Tuple[int, int], box: List[int]) -> bool:
        """Memeriksa apakah sebuah titik berada di dalam kotak pembatas memakai shapely."""
        return shapely_box(*box).covers(Point(*point))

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
        if 45 < angle <= 135:
            return "sebelah bawah"
        if -135 <= angle < -45:
            return "sebelah atas"
        return "sebelah kiri"

    def fuse(
        self,
        image_width: int,
        image_height: int,
        detected_objects: List[Dict[str, Any]],
        extracted_texts: List[Dict[str, Any]],
        domain: str = "Sains/Matematika",
    ) -> Dict[str, Any]:
        """Menggabungkan entitas objek dan teks ke dalam skema JSON Fakta Visual dan graf topologi."""
        graph = nx.Graph()
        normalized_objects: List[Dict[str, Any]] = []
        obj_polys: List[Any] = []

        for i, obj in enumerate(detected_objects):
            raw_box = obj.get("bbox", [0, 0, image_width, image_height])
            norm_box = self.normalize_box(raw_box, image_width, image_height)
            cx, cy = self.get_centroid(norm_box)
            conf = round(float(obj.get("confidence", 1.0)), 3)
            label = obj.get("label", "entitas_visual") if conf >= self.conf_threshold else "unknown"
            oid = f"obj_{i + 1}"
            entry = {
                "id": oid,
                "label": label,
                "confidence": conf,
                "source": obj.get("source", "detector"),
                "bbox_norm_1000": norm_box,
                "centroid": [cx, cy],
                "associated_labels": [],
            }
            normalized_objects.append(entry)
            poly = shapely_box(*norm_box)
            obj_polys.append(poly)
            graph.add_node(oid, kind="object", label=label, conf=conf)

        # Tambah relasi kedekatan/irisan antar objek menggunakan shapely + networkx
        spatial_edges: List[Dict[str, Any]] = []
        for i in range(len(normalized_objects)):
            for j in range(i + 1, len(normalized_objects)):
                dist = float(obj_polys[i].distance(obj_polys[j]))
                if obj_polys[i].intersects(obj_polys[j]):
                    rel = "beririsan"
                elif dist <= 60.0:
                    rel = "berdekatan"
                else:
                    continue
                u, v = normalized_objects[i]["id"], normalized_objects[j]["id"]
                direction = self.calculate_direction(
                    tuple(normalized_objects[i]["centroid"]),
                    tuple(normalized_objects[j]["centroid"]),
                )
                graph.add_edge(u, v, relation=rel, direction=direction, distance=round(dist, 1))
                spatial_edges.append(
                    {"from": u, "to": v, "relation": rel, "direction": direction, "distance": round(dist, 1)}
                )

        normalized_texts: List[Dict[str, Any]] = []
        for j, txt in enumerate(extracted_texts):
            raw_text = str(txt.get("text", "")).strip()
            if not raw_text:
                continue
            raw_box = txt.get("bbox", [0, 0, 50, 50])
            norm_box = self.normalize_box(raw_box, image_width, image_height)
            cx, cy = self.get_centroid(norm_box)
            conf = round(float(txt.get("confidence", 1.0)), 3)
            uncertain = bool(txt.get("uncertain", False)) or (conf < self.conf_threshold)
            display_text = "unknown" if uncertain else raw_text
            tid = f"txt_{j + 1}"
            txt_entry = {
                "id": tid,
                "text": display_text,
                "raw_text": raw_text,
                "confidence": conf,
                "uncertain": uncertain,
                "bbox_norm_1000": norm_box,
                "centroid": [cx, cy],
                "target_object": None,
                "relative_position": "tidak terikat",
            }
            normalized_texts.append(txt_entry)
            graph.add_node(tid, kind="text", label=display_text, conf=conf)

        # Penyelarasan Spasial Teks -> Objek menggunakan shapely covers & polygon distance
        for txt_entry in normalized_texts:
            t_center = tuple(txt_entry["centroid"])
            t_pt = Point(*t_center)
            t_poly = shapely_box(*txt_entry["bbox_norm_1000"])
            inside_idx = None
            closest_idx = None
            min_dist = float("inf")

            for idx, (obj_entry, poly) in enumerate(zip(normalized_objects, obj_polys)):
                if poly.covers(t_pt):
                    inside_idx = idx
                    break
                dist = float(t_poly.distance(poly))
                if dist < min_dist:
                    min_dist = dist
                    closest_idx = idx

            if inside_idx is not None:
                target = normalized_objects[inside_idx]
                txt_entry["target_object"] = target["id"]
                txt_entry["relative_position"] = "di dalam entitas"
                target["associated_labels"].append(txt_entry["text"])
                graph.add_edge(txt_entry["id"], target["id"], relation="di_dalam", distance=0.0)
            elif closest_idx is not None and min_dist <= self.proximity_threshold:
                target = normalized_objects[closest_idx]
                direction = self.calculate_direction(tuple(target["centroid"]), t_center)
                txt_entry["target_object"] = target["id"]
                txt_entry["relative_position"] = direction
                target["associated_labels"].append(f"{txt_entry['text']} ({direction})")
                graph.add_edge(txt_entry["id"], target["id"], relation=direction, distance=round(min_dist, 1))

        explicit_facts: List[str] = []
        for obj in normalized_objects:
            labels_desc = ", ".join(obj["associated_labels"]) if obj["associated_labels"] else "unknown"
            zone = self._describe_zone(obj["centroid"])
            explicit_facts.append(
                f"Entitas visual '{obj['label']}' di area {zone} dengan label: [{labels_desc}]."
            )

        unassigned_texts = [t["text"] for t in normalized_texts if not t["target_object"]]
        if unassigned_texts:
            explicit_facts.append(f"Teks/keterangan tambahan pada diagram: {', '.join(unassigned_texts)}.")

        unknown_count = sum(1 for o in normalized_objects if o["label"] == "unknown") + sum(
            1 for t in normalized_texts if t["text"] == "unknown"
        )

        return {
            "metadata": {
                "domain": domain,
                "canvas_resolution": [image_width, image_height],
                "total_objects": len(normalized_objects),
                "total_text_labels": len(normalized_texts),
                "unknown_count": unknown_count,
                "spatial_graph_nodes": graph.number_of_nodes(),
                "spatial_graph_edges": graph.number_of_edges(),
            },
            "visual_entities": normalized_objects,
            "text_annotations": normalized_texts,
            "spatial_edges": spatial_edges,
            "explicit_facts": explicit_facts,
        }

    @staticmethod
    def _group_texts_by_rows(text_annotations: List[Dict[str, Any]], max_rows: int = 18) -> List[List[str]]:
        """Mengelompokkan teks OCR berdasarkan baris horizontal (atas->bawah, kiri->kanan) memakai bbox [0..1000]."""
        valid = [t for t in text_annotations if t.get("text") and t.get("bbox_norm_1000")]
        if len(valid) < 2:
            return []
        ordered = sorted(valid, key=lambda t: (t["centroid"][1], t["bbox_norm_1000"][0]))
        rows: List[List[Dict[str, Any]]] = []
        for item in ordered:
            cy = item["centroid"][1]
            ih = max(12, item["bbox_norm_1000"][3] - item["bbox_norm_1000"][1])
            placed = False
            for row in rows:
                row_cy = sum(r["centroid"][1] for r in row) / len(row)
                row_h = sum(max(12, r["bbox_norm_1000"][3] - r["bbox_norm_1000"][1]) for r in row) / len(row)
                tol = max(18.0, 0.65 * min(ih, row_h))
                if abs(cy - row_cy) <= tol:
                    row.append(item)
                    placed = True
                    break
            if not placed:
                rows.append([item])

        rows.sort(key=lambda row: sum(r["centroid"][1] for r in row) / len(row))
        formatted: List[List[str]] = []
        for row in rows[:max_rows]:
            row.sort(key=lambda r: r["bbox_norm_1000"][0])
            formatted.append([r["text"] for r in row])
        return formatted

    @staticmethod
    def _describe_zone(centroid: List[int]) -> str:
        """Memetakan centroid ternormalisasi [0..1000] ke zona posisi ringkas agar koordinat mentah tidak bocor ke soal."""
        cx, cy = centroid[0], centroid[1]
        col = "kiri" if cx < 333 else ("kanan" if cx > 666 else "tengah")
        row = "atas" if cy < 333 else ("bawah" if cy > 666 else "tengah")
        return "tengah" if (col == "tengah" and row == "tengah") else f"{col} {row}"

    @staticmethod
    def _format_entity_tag(obj: Dict[str, Any]) -> str:
        """Ringkasan label singkat entitas visual untuk relasi graf spasial."""
        lbl = obj.get("label", "entitas")
        assoc = obj.get("associated_labels") or []
        if assoc:
            head = ", ".join(a.split(" (")[0] for a in assoc[:2])
            return f"{lbl} [{head}]"
        return f"{lbl} ({FactFusionEngine._describe_zone(obj.get('centroid', [500, 500]))})"

    def to_prompt_context(self, fusion_output: Dict[str, Any]) -> str:
        """Mengonversi hasil fusi fakta visual ke string terstruktur untuk prompt LLM."""
        lines = [
            "=== FAKTA VISUAL TERVERIFIKASI DARI DIAGRAM (GROUNDED FACTS) ===",
            f"Domain: {fusion_output['metadata']['domain']}",
            f"Jumlah Objek Visual: {fusion_output['metadata']['total_objects']}",
            "Rincian Fakta Teramati:",
        ]
        for fact in fusion_output["explicit_facts"]:
            lines.append(f"- {fact}")

        # Tata letak baris ringkas (hanya untuk tabel/matriks/rangkaian 2..10 baris agar tidak menduplikasi teks panjang)
        text_ann = fusion_output.get("text_annotations", [])
        if 2 <= len(text_ann) <= 24:
            text_rows = self._group_texts_by_rows(text_ann, max_rows=10)
            if 2 <= len(text_rows) <= 10 and any(len(r) >= 2 for r in text_rows):
                lines.append("Tata Letak Baris Label:")
                for r_idx, row_vals in enumerate(text_rows, 1):
                    lines.append(f"- Baris {r_idx}: {' | '.join(row_vals)}")

        # Relasi spasial antar-objek dari graf shapely + networkx (khusus YOLO atau entitas berlabel agar bebas noise)
        entities_by_id = {o["id"]: o for o in fusion_output.get("visual_entities", [])}
        edge_lines: List[str] = []
        for edge in fusion_output.get("spatial_edges", []):
            u_obj = entities_by_id.get(edge.get("from"))
            v_obj = entities_by_id.get(edge.get("to"))
            if not u_obj or not v_obj:
                continue
            if u_obj.get("label") == "bingkai_diagram" or v_obj.get("label") == "bingkai_diagram":
                continue
            u_meaningful = (u_obj.get("source") == "yolo") or bool(u_obj.get("associated_labels"))
            v_meaningful = (v_obj.get("source") == "yolo") or bool(v_obj.get("associated_labels"))
            if not (u_meaningful and v_meaningful):
                continue
            rel = edge.get("relation", "berdekatan")
            direction = edge.get("direction")
            dir_str = f" ({direction})" if direction else ""
            edge_lines.append(
                f"- {self._format_entity_tag(u_obj)} {rel}{dir_str} dengan {self._format_entity_tag(v_obj)}."
            )
            if len(edge_lines) >= 6:
                break
        if edge_lines:
            lines.append("Relasi Spasial Antar-Entitas (Graf):")
            lines.extend(edge_lines)

        lines.append(
            "Catatan: Atribut 'unknown' berarti tidak terbaca/kepercayaan rendah. "
            "Jangan mengarang angka, label, atau elemen visual yang tidak tercantum di atas."
        )
        return "\n".join(lines)
