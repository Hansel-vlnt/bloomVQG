"""Build non-Kaggle YOLOv8 electrical schematic dataset from open-schematics-graph."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import random
import re
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

CLASSES = [
    "resistor",
    "capacitor",
    "inductor",
    "diode",
    "led",
    "switch",
    "fuse",
    "transistor",
    "transformer",
    "ground",
    "power_source",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}


def map_kicad_class(lib_id: str, ref: str, is_power: bool) -> str | None:
    """Map KiCad symbol metadata onto clean electrical schematic classes without non-component false positives."""
    lid = lib_id.strip()
    lid_low = lid.lower()
    ref_up = ref.strip().upper()

    # Explicitly reject logos, mechanical holes, test points, connectors, net flags.
    if any(bad in lid_low for bad in ("pwr_flag", "logo", "mechanical", "mounting", "testpoint", "conn", "graphic", "fiducial", "frame")):
        return None
    if is_power or lid_low.startswith("power:") or lid_low.startswith(("video_schlib:gnd", "olimex_power:gnd")):
        if any(g in lid_low for g in ("gnd", "vss", "earth")):
            return "ground"
        if any(p in lid_low for p in ("vcc", "vdd", "vbus", "+3", "+5", "+1", "+2", "+9", "+12", "+24", "vbat")):
            return "power_source"
        return None

    sym = lid.split(":", 1)[1].lower() if ":" in lid else lid_low
    lib_ns = lid.split(":", 1)[0].lower() if ":" in lid else ""

    if lib_ns == "switch" or re.match(r"^(sw_|dip_switch|rotary_switch)", sym):
        return "switch"
    if re.match(r"^(led|rgb_led)", sym) or (ref_up.startswith("D") and re.search(r"\bled\b", sym)):
        return "led"
    if re.match(r"^(d(_|$)|diode|schottky|zener|tvs)", sym) or (lib_ns in ("device", "diode") and re.match(r"^d\d+$", ref_up.lower())):
        return "diode"
    if re.match(r"^(r(_|$)|r_small|r_us|r_pot|potentiometer|thermistor|varistor)", sym):
        return "resistor"
    if re.match(r"^(c(_|$)|c_small|c_polarized|cp(_|$)|cp1)", sym):
        return "capacitor"
    if re.match(r"^(l(_|$)|l_small|ferrite|inductor)", sym) and "logo" not in lid_low:
        return "inductor"
    if sym.startswith(("fuse", "polyfuse")) or (lib_ns == "device" and re.match(r"^f\d+$", ref_up.lower())):
        return "fuse"
    if lib_ns.startswith("transistor") or re.match(r"^(q_|mmbt|2n|bss|irf|ao\d)", sym) or (lib_ns == "device" and re.match(r"^q\d+$", ref_up.lower())):
        return "transistor"
    if "transformer" in sym or (lib_ns == "transformer"):
        return "transformer"
    return None


def sample_sheet_crops(
    im: Image.Image,
    boxes: list[tuple[int, float, float, float, float]],
    crop_size: int = 640,
    max_crops: int = 5,
    rng: random.Random | None = None,
) -> list[tuple[Image.Image, list[tuple[int, float, float, float, float]]]]:
    """Slice sheet-level crops centered around component clusters with intact boxes."""
    if not boxes or im.width < 200 or im.height < 200:
        return []
    rng = rng or random.Random(42)
    # Prioritize non-power/ground components when centering windows.
    anchors = [b for b in boxes if b[0] < CLASS_TO_ID["ground"]]
    if len(anchors) < 2:
        anchors = boxes
    anchors = list(anchors)
    rng.shuffle(anchors)

    chosen: list[tuple[int, int, int, int]] = []
    outputs: list[tuple[Image.Image, list[tuple[int, float, float, float, float]]]] = []

    for cid, x1, y1, x2, y2 in anchors:
        if len(outputs) >= max_crops:
            break
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        cw = min(crop_size, im.width)
        ch = min(crop_size, im.height)
        rx = int(max(0, min(im.width - cw, cx - cw * rng.uniform(0.3, 0.7))))
        ry = int(max(0, min(im.height - ch, cy - ch * rng.uniform(0.3, 0.7))))
        rx2, ry2 = rx + cw, ry + ch

        # Skip nearly identical overlapping crops.
        if any(abs(rx - px) < cw * 0.45 and abs(ry - py) < ch * 0.45 for px, py, _, _ in chosen):
            continue

        kept_yolo: list[tuple[int, float, float, float, float]] = []
        non_pwr_count = 0
        for b_cid, bx1, by1, bx2, by2 in boxes:
            ix1, iy1 = max(rx, bx1), max(ry, by1)
            ix2, iy2 = min(rx2, bx2), min(ry2, by2)
            bw, bh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter_ratio = (iw * ih) / (bw * bh)
            if inter_ratio < 0.75:
                continue
            if iw < 6 or ih < 6:
                continue
            ncx = ((ix1 + ix2) / 2.0 - rx) / cw
            ncy = ((iy1 + iy2) / 2.0 - ry) / ch
            nw = iw / cw
            nh = ih / ch
            kept_yolo.append((b_cid, ncx, ncy, nw, nh))
            if b_cid < CLASS_TO_ID["ground"]:
                non_pwr_count += 1

        if len(kept_yolo) >= 3 and non_pwr_count >= 2:
            chosen.append((rx, ry, rx2, ry2))
            crop_im = im.crop((rx, ry, rx2, ry2)).convert("RGB")
            outputs.append((crop_im, kept_yolo))

    return outputs


def build_circuit_yolo(
    sheets_parquet: Path,
    components_parquet: Path,
    out_dir: Path,
    val_ratio: float = 0.15,
    max_crops_per_sheet: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Export sheet-disjoint YOLO train/val splits and write data.yaml."""
    rng = random.Random(seed)
    comp_df = pq.read_table(components_parquet).to_pandas()
    sheet_df = pq.read_table(sheets_parquet).to_pandas()

    by_sheet: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for row in comp_df.itertuples(index=False):
        if row.body_bbox_px is None:
            continue
        cls_name = map_kicad_class(str(row.lib_id), str(row.reference), bool(row.is_power))
        if cls_name is None:
            continue
        x1, y1, x2, y2 = [float(v) for v in row.body_bbox_px]
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        by_sheet[str(row.sheet_id)].append((CLASS_TO_ID[cls_name], x1, y1, x2, y2))

    sheet_ids = sorted(sheet_df["sheet_id"].astype(str).tolist())
    rng.shuffle(sheet_ids)
    n_val = max(1, int(round(len(sheet_ids) * val_ratio)))
    val_sheets = set(sheet_ids[:n_val])

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    stats = {"train_images": 0, "val_images": 0, "train_boxes": 0, "val_boxes": 0, "class_counts": Counter()}

    for row in sheet_df.itertuples(index=False):
        sid = str(row.sheet_id)
        boxes = by_sheet.get(sid, [])
        if len(boxes) < 3:
            continue
        img_bytes = row.image["bytes"] if isinstance(row.image, dict) else row.image
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        crops = sample_sheet_crops(im, boxes, crop_size=640, max_crops=max_crops_per_sheet, rng=rng)
        split = "val" if sid in val_sheets else "train"

        for idx, (crop_im, yboxes) in enumerate(crops):
            stem = f"{sid}__{idx:02d}".replace("/", "_")
            img_path = out_dir / "images" / split / f"{stem}.png"
            lbl_path = out_dir / "labels" / split / f"{stem}.txt"
            crop_im.save(img_path, format="PNG")
            lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in yboxes]
            lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats[f"{split}_images"] += 1
            stats[f"{split}_boxes"] += len(yboxes)
            for cid, *_ in yboxes:
                stats["class_counts"][CLASSES[cid]] += 1

    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASSES)}\n"
        f"names: {CLASSES}\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    report = {**stats, "class_counts": dict(stats["class_counts"]), "sheets_val": len(val_sheets), "sheets_total": len(sheet_ids)}
    (out_dir / "stats.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YOLOv8 electrical schematic dataset from open-schematics-graph.")
    parser.add_argument("--sheets", type=Path, default=Path("data/hf_raw/open_schematics_graph/sheets/train_00.parquet"))
    parser.add_argument("--components", type=Path, default=Path("data/hf_raw/open_schematics_graph/components/train_00.parquet"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/circuit_yolo"))
    args = parser.parse_args()
    report = build_circuit_yolo(args.sheets, args.components, args.out_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
