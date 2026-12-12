"""Unduh seluruh buku PDF STEM resmi dari katalog SIBI Kemendikdasmen.

Menggunakan katalog JSON hasil pengambilan dari API resmi SIBI
(`data/raw_books/sibi_catalog.json`) dan mengunduh secara paralel & idempoten.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT_DIR / "data" / "raw_books" / "sibi_catalog.json"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "raw_books"


def sanitize_filename(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)
    return keep.strip("_")[:120] or "book"


def is_valid_pdf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with open(path, "rb") as f:
            return f.read(5) == b"%PDF-"
    except OSError:
        return False


def download_one(item: Dict[str, Any], out_dir: Path, timeout: int = 120) -> Tuple[str, str, float]:
    source = item.get("source", "other")
    slug = sanitize_filename(str(item.get("slug") or item.get("title") or item.get("id")))
    target = out_dir / source / f"{slug}.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)

    if is_valid_pdf(target):
        mb = round(target.stat().st_size / (1024 * 1024), 2)
        return ("SKIP", target.name, mb)

    tmp = target.with_suffix(".pdf.part")
    url = item["pdf_url"]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        if not is_valid_pdf(tmp):
            tmp.unlink(missing_ok=True)
            return ("INVALID_PDF", target.name, 0.0)
        tmp.replace(target)
        mb = round(target.stat().st_size / (1024 * 1024), 2)
        return ("OK", target.name, mb)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return (f"ERR: {exc}", target.name, 0.0)


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Unduh seluruh PDF STEM dari katalog SIBI.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sources", nargs="*", default=None, help="Filter sumber: kurmer k13 nonteks_stem")
    args = parser.parse_args()

    with open(args.catalog, "r", encoding="utf-8") as f:
        items: List[Dict[str, Any]] = json.load(f)

    if args.sources:
        allowed = set(args.sources)
        items = [x for x in items if x.get("source") in allowed]

    print(f"Memulai unduhan {len(items)} PDF ke {args.out_dir} (workers={args.workers})...")
    start = time.time()
    ok = skip = err = 0
    total_mb = 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, item, args.out_dir) for item in items]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            status, fname, mb = fut.result()
            if status == "OK":
                ok += 1
                total_mb += mb
            elif status == "SKIP":
                skip += 1
                total_mb += mb
            else:
                err += 1
            print(f"[{idx:>2}/{len(items)}] {status:<10} | {mb:>6.2f} MB | {fname}", flush=True)

    elapsed = time.time() - start
    print(f"\nSelesai dalam {elapsed:.1f}s -> OK={ok}, SKIP={skip}, ERR={err}, Total={total_mb:.1f} MB")


if __name__ == "__main__":
    main()
