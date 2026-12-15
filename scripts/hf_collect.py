"""Download verified non-Kaggle STEM datasets from HuggingFace Parquet endpoints."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests

PARQUET_API = "https://huggingface.co/api/datasets/{repo}/parquet"

DEFAULT_TARGETS: dict[str, dict[str, Any]] = {
    "geometry3k": {
        "repo": "hiyouga/geometry3k",
        "configs": ["default"],
        "splits": ["train", "validation"],
        "max_shards": None,
    },
    "mmmu": {
        "repo": "MMMU/MMMU",
        "configs": ["Biology", "Chemistry", "Physics", "Math"],
        "splits": ["dev", "validation", "test"],
        "max_shards": None,
    },
    "scienceqa": {
        "repo": "lmms-lab/ScienceQA-IMG",
        "configs": ["default"],
        "splits": ["train", "validation", "test"],
        "max_shards": None,
    },
    "ai2d": {
        "repo": "lmms-lab-encoder/ai2d",
        "configs": ["default"],
        "splits": ["test"],
        "max_shards": None,
    },
    "olympiadbench": {
        "repo": "Hothan/OlympiadBench",
        "configs": [
            "OE_MM_physics_en_COMP",
            "OE_MM_maths_en_COMP",
            "TP_MM_maths_en_COMP",
            "TP_MM_physics_en_COMP",
        ],
        "splits": ["train"],
        "max_shards": None,
    },
    "geoqa": {
        "repo": "hz2475/geoQA",
        "configs": ["default"],
        "splits": ["train"],
        "max_shards": None,
    },
    "chartx": {
        "repo": "InternScience/ChartX",
        "configs": ["default"],
        "splits": ["validation"],
        "max_shards": None,
        "extra_files": [
            {
                "url": "https://huggingface.co/datasets/InternScience/ChartX/resolve/main/ChartX_png.zip",
                "filename": "ChartX_png.zip",
            }
        ],
    },
    "microvqa": {
        "repo": "jmhb/microvqa",
        "configs": ["default"],
        "splits": ["test"],
        "max_shards": None,
    },
    "open_schematics_graph": {
        "repo": "beibeifeng/open-schematics-graph",
        "configs": ["components", "nets", "sheets"],
        "splits": ["train"],
        # One sheet shard (~115 MB) paired with component annotations is enough for circuit symbol training.
        "max_shards": {"sheets": 1},
    },
}


def download_file(url: str, dest: Path, timeout: int = 120) -> tuple[Path, int, str]:
    """Stream a single Parquet shard atomically, skipping files already complete on disk."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest, dest.stat().st_size, "cached"

    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    fh.write(chunk)
    tmp.replace(dest)
    return dest, dest.stat().st_size, "downloaded"


def resolve_jobs(out_dir: Path, selected: list[str] | None = None) -> list[tuple[str, Path]]:
    """Query HuggingFace Parquet API to gather all target shard download paths."""
    jobs: list[tuple[str, Path]] = []
    for name, spec in DEFAULT_TARGETS.items():
        if selected and name not in selected:
            continue
        resp = requests.get(PARQUET_API.format(repo=spec["repo"]), timeout=30)
        resp.raise_for_status()
        meta = resp.json()
        max_map = spec.get("max_shards") or {}
        for cfg in spec["configs"]:
            splits = meta.get(cfg, {})
            for sp in spec["splits"]:
                urls = splits.get(sp, [])
                limit = max_map.get(cfg) if isinstance(max_map, dict) else max_map
                if limit:
                    urls = urls[:limit]
                for idx, url in enumerate(urls):
                    dest = out_dir / name / cfg / f"{sp}_{idx:02d}.parquet"
                    jobs.append((url, dest))
        for ef in spec.get("extra_files", []):
            jobs.append((ef["url"], out_dir / name / ef["filename"]))
    return jobs


def summarize_parquet_counts(out_dir: Path, selected: list[str] | None = None) -> dict[str, Any]:
    """Read Parquet footers/columns quickly to report row counts and STEM coverage."""
    summary: dict[str, Any] = {}
    for name in DEFAULT_TARGETS:
        if selected and name not in selected:
            continue
        ds_dir = out_dir / name
        if not ds_dir.exists():
            continue
        files = sorted(ds_dir.rglob("*.parquet"))
        total_rows = 0
        total_bytes = sum(f.stat().st_size for f in files)
        by_sub: dict[str, int] = {}
        cols: list[str] = []
        for f in files:
            pf = pq.ParquetFile(f)
            cols = pf.schema_arrow.names
            n = pf.metadata.num_rows
            total_rows += n
            key = f"{f.parent.name}/{f.stem.rsplit('_', 1)[0]}"
            by_sub[key] = by_sub.get(key, 0) + n
        summary[name] = {
            "files": len(files),
            "size_mb": round(total_bytes / (1024 * 1024), 2),
            "total_rows": total_rows,
            "breakdown": by_sub,
            "columns": cols,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Download verified non-Kaggle HuggingFace STEM Parquet files.")
    parser.add_argument("--out-dir", default="data/hf_raw", help="Destination root for Parquet downloads.")
    parser.add_argument("--datasets", nargs="*", choices=list(DEFAULT_TARGETS.keys()), help="Subset to download.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download threads.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    jobs = resolve_jobs(out_dir, args.datasets)
    print(f"Queued {len(jobs)} Parquet shards -> {out_dir}")

    results: list[tuple[str, int, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_file, url, dest): dest for url, dest in jobs}
        for fut in as_completed(futs):
            dest, nbytes, status = fut.result()
            results.append((dest.as_posix(), nbytes, status))
            print(f"  [{status:10s}] {dest.as_posix()} ({nbytes / (1024*1024):.1f} MB)")

    summary = summarize_parquet_counts(out_dir, args.datasets)
    manifest_path = out_dir / "hf_raw_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("\nSummary written to", manifest_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
