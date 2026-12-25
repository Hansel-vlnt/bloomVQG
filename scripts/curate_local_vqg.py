"""Kurasi dan normalisasi soal lokal Bahasa Indonesia (SIBI Kurikulum Merdeka & OSN 2025) berbasis Taksonomi Bloom (C1-C5).

Memakai qwen3-vl:4b-instruct lokal (Ollama) untuk verifikasi kesesuaian gambar-soal
dan normalisasi kalimat imperatif EYD V, lalu memvalidasi secara deterministik
menggunakan LexicalVerifier.verify() dengan 0% kebocoran terhadap 32 gambar uji terkunci.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import io
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from PIL import Image
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.kko_registry import KKO_REGISTRY
from src.cognitive_control.lexical_verifier import LexicalVerifier

ENGLISH_BLEED_RE = re.compile(
    r"\b(which of the following|what is the|what would happen|according to the|find x\b|calculate the|"
    r"determine the|how many|select the|circle the|true or false)\b",
    re.IGNORECASE,
)
BAD_REF_RE = re.compile(
    r"(?:\bgambar\s+\d+(?:\.\d+)?\b|\btabel\s+\d+(?:\.\d+)?\b|\bpada\s+no\.?\s*\d+\b|"
    r"\bnomor\s+\d+\s+dan\s+\d+\b|\bbab\s+[ivx\d]+\b|\bayo\s+ber|\btemanmu\b|"
    r"\bkalian\s+pernah\b|\bkamu\s+pernah\b|\bsudah\s+paham\b|\brefleksi\b|"
    r"\bpilihan\s+(?:a|b|c|d|e|berikut)\b|\bopsi\s+(?:a|b|c|d|e|berikut)\b|"
    r"\bsoal\s+sebelumnya\b|\baktivitas\s+\d+|\beksplorasi\s+\d+)",
    re.IGNORECASE,
)
VISUAL_REF_RE = re.compile(
    r"\b(gambar|grafik|diagram|skema|bagan|kurva|struktur|rangkaian|ilustrasi|spektrum|peta|tabel|pohon|lingkaran|segitiga|vektor|sel|molekul)\b",
    re.IGNORECASE,
)
EXPLICIT_ANSWER_RE = re.compile(r"\b(?:jawaban|kunci\s+jawaban)\s*:", re.IGNORECASE)


def encode_image_b64(img_path: Path, max_side: int = 640) -> str:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            rgb = rgb.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def build_kko_block() -> str:
    preferred_c2 = ["jelaskan", "uraikan", "terangkan", "klasifikasikan", "rangkumlah"]
    lines = []
    for lvl, sp in KKO_REGISTRY.items():
        verbs = preferred_c2 if lvl == "C2" else sp["allowed_verbs"][:5]
        lines.append(
            f"- {lvl} ({sp['nama']}): {sp['deskripsi_kognitif']} | KKO pembuka baku: {', '.join(verbs)}"
        )
    return "\n".join(lines)


def curate_one_item(
    rec: dict[str, Any],
    ollama_url: str,
    model: str,
    kko_block: str,
) -> dict[str, Any] | None:
    img_path = ROOT_DIR / rec["image_path"]
    if not img_path.exists():
        return None
    img_b64 = encode_image_b64(img_path, max_side=640)
    raw_q = " ".join(str(rec.get("original_question", "")).split())[:950]
    raw_exp = " ".join(str(rec.get("original_explanation", "")).split())[:220]
    subj = rec["subject"]
    src = rec["source_dataset"]

    base_prompt = f"""Anda kurator soal sains SMP/SMA Indonesia (Biologi, Fisika, Kimia, Matematika) yang ketat dan jujur.

TUGAS: Periksa GAMBAR yang dilampirkan bersama TEKS SOAL SUMBER ({src}, mapel {subj}).

1. TOLAK ("is_valid_visual_question": false) jika:
- Gambar hanya berisi paragraf teks soal/pilihan ganda tanpa diagram/grafik/skema/struktur/bangun geometri.
- Gambar adalah foto dekoratif/potret tokoh/sampul/ikon/media sosial tanpa konsep sains.
- Gambar tidak cocok dengan teks soal sumber atau terlalu terpotong.
- Teks sumber hanya refleksi diri ("apakah kamu pernah..."), instruksi diskusi kelompok, atau merujuk tabel/soal lain yang tidak tampil di gambar.

2. NORMALISASI (jika layak):
Susun SATU soal uraian mandiri yang RINGKAS (1 kalimat jelas, 40-260 karakter) dalam Bahasa Indonesia baku (EYD V) berbasis teks sumber dan gambar:
- WAJIB merujuk gambar (misal "berdasarkan gambar tersebut" / "pada grafik tersebut" / "pada diagram tersebut").
- HAPUS nomor soal ("1."), nomor gambar ("Gambar 2.8"), dan huruf opsi pilihan ganda (A/B/C/D/E).
- DILARANG mengarang data/fakta baru di luar gambar dan teks sumber.
- Pilih level Taksonomi Bloom ASLI (jangan semua C4!):
  * C1 bila meminta menyebut/mengidentifikasi label, bagian, atau nilai langsung dari gambar.
  * C2 bila meminta menjelaskan/menguraikan/mengklasifikasikan proses, fungsi, atau pola.
  * C3 bila meminta menghitung/menentukan nilai numerik, koordinat, rumus, atau konfigurasi.
  * C4 bila meminta menganalisis hubungan sebab-akibat, membandingkan dua grafik/objek, atau memprediksi dampak.
  * C5 bila meminta mengevaluasi, menilai benar/salah suatu pernyataan/grafik/kesimpulan, mengkritik, atau membuktikan (pakai 'Evaluasilah', 'Nilailah', 'Kritiklah', atau 'Buktikan', BUKAN 'Tentukan').
- WAJIB membuka kalimat dengan KKO baku dari daftar berikut tanpa Pseudo-HOTS:
{kko_block}
- "kunci_jawaban_singkat" WAJIB diisi "" (string kosong) agar tidak mengarang jawaban.

TEKS SOAL SUMBER: {raw_q}
KONTEKS: {raw_exp}

Balas HANYA JSON valid:
{{"is_valid_visual_question": true, "reject_reason": "", "bloom_level": "C1|C2|C3|C4|C5", "pertanyaan_bahasa_indonesia": "...", "kunci_jawaban_singkat": ""}}"""

    feedback = ""
    for _ in range(3):
        prompt = base_prompt + (f"\n\nPERBAIKAN WAJIB: {feedback}" if feedback else "")
        try:
            resp = requests.post(
                ollama_url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 260},
                },
                timeout=120,
            )
            resp.raise_for_status()
            raw_json = resp.json()["message"]["content"]
            parsed = json.loads(raw_json)
        except Exception as exc:
            feedback = f"Keluaran harus JSON valid ({exc})."
            continue

        if not parsed.get("is_valid_visual_question", False):
            return None

        lvl = str(parsed.get("bloom_level", "")).strip().upper()[:2]
        q_id = " ".join(str(parsed.get("pertanyaan_bahasa_indonesia", "")).split())
        q_id = re.sub(r"^\d+[\.\)]\s*", "", q_id).strip()

        # Never accept fabricated LLM answers when source has no explicit non-MCQ short answer
        a_id = ""
        if EXPLICIT_ANSWER_RE.search(raw_q):
            cand_a = " ".join(str(parsed.get("kunci_jawaban_singkat", "")).split())
            if cand_a and not re.match(r"^(?:[A-E]\.?|\([A-E]\))$", cand_a, re.IGNORECASE) and len(cand_a) <= 180:
                a_id = cand_a

        if lvl not in KKO_REGISTRY:
            feedback = "bloom_level wajib tepat satu dari: C1, C2, C3, C4, atau C5."
            continue
        if len(q_id) < 24 or len(q_id) > 320:
            feedback = "Pertanyaan harus 1 kalimat ringkas dan mandiri (24 sampai 300 karakter)."
            continue
        if ENGLISH_BLEED_RE.search(q_id):
            feedback = "Pertanyaan wajib 100% Bahasa Indonesia baku tanpa frasa bahasa Inggris."
            continue
        if BAD_REF_RE.search(q_id):
            feedback = (
                "Hapus rujukan nomor gambar/tabel/halaman/opsi/teman (seperti 'Gambar 2.8', 'Tabel 1', 'No. 3'). "
                "Gunakan frasa mandiri seperti 'berdasarkan gambar tersebut'."
            )
            continue
        if not VISUAL_REF_RE.search(q_id):
            feedback = "Pertanyaan wajib merujuk visual secara eksplisit (misal 'pada gambar tersebut' atau 'berdasarkan grafik tersebut')."
            continue

        ver = LexicalVerifier.verify(q_id, lvl)
        if not ver["is_valid"]:
            allowed = ", ".join(KKO_REGISTRY[lvl]["allowed_verbs"][:4])
            feedback = f"{ver['error_reason']} Wajib mulai kalimat dengan KKO level {lvl}: {allowed}."
            continue

        return {
            "id": rec["source_id"],
            "split": "train",
            "subject": subj,
            "bloom_level": lvl,
            "image_path": rec["image_path"],
            "image_sha256": rec["image_sha256"],
            "dhash_hex": rec["dhash_hex"],
            "dhash16_hex": rec.get("dhash16_hex", ""),
            "width": rec["width"],
            "height": rec["height"],
            "question": q_id,
            "answer": a_id,
            "matched_kko": ver["matched_kko"],
            "source_dataset": src,
            "original_question_en": rec["original_question"],
            "original_answer_en": rec.get("original_answer", ""),
        }
    return None


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Kurasi soal VQG lokal Bahasa Indonesia dengan Qwen3-VL + LexicalVerifier.")
    parser.add_argument("--source", choices=["sibi_kurmer", "osn_2025"], required=True)
    parser.add_argument("--model", default="qwen3-vl:4b-instruct")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/chat")
    parser.add_argument("--retry-nulls", action="store_true", help="Uji ulang entri null lama pada cache.")
    parser.add_argument("--limit", type=int, default=0, help="Batas jumlah item baru (0 = semua).")
    args = parser.parse_args()

    out_dir = ROOT_DIR / "data" / "datasets"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preflight Ollama health check so unreachable server never pollutes cache with nulls
    health_url = args.ollama_url.rsplit("/api/", 1)[0] + "/api/tags"
    h_resp = requests.get(health_url, timeout=10)
    h_resp.raise_for_status()

    locked = json.loads((ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json").read_text(encoding="utf-8"))
    blocked_sha = set(locked["blocked_sha256"])
    blocked_dh = [int(h, 16) for h in locked["blocked_dhashes_hex"]]

    if args.source == "sibi_kurmer":
        pool_path = ROOT_DIR / "data" / "processed" / "unified_pool" / "unified_raw_pool.jsonl"
        raw_items = [json.loads(ln) for ln in open(pool_path, encoding="utf-8")]
        candidates = [r for r in raw_items if r.get("source_dataset") == "sibi_kurmer"]
        cache_path = out_dir / "sibi_kurmer_cache.jsonl"
    else:
        pool_path = ROOT_DIR / "data" / "processed" / "osn2025_extracted" / "osn2025_raw_pairs.jsonl"
        raw_osn = [json.loads(ln) for ln in open(pool_path, encoding="utf-8")]
        # Exclude SMP rasterized text-block items; keep SMA diagram figures
        candidates = [r for r in raw_osn if not str(r.get("stage", "")).startswith("SMP_")]
        cache_path = out_dir / "osn_2025_cache.jsonl"

    # Zero-leakage pre-check on all candidates
    safe_candidates: list[dict[str, Any]] = []
    for c in candidates:
        sha = c["image_sha256"]
        dh = int(c["dhash_hex"], 16)
        if sha in blocked_sha or any((dh ^ bdh).bit_count() <= 6 for bdh in blocked_dh):
            continue
        safe_candidates.append(c)
    cand_by_id = {c["source_id"]: c for c in safe_candidates}

    existing: dict[str, dict[str, Any] | None] = {}
    if cache_path.exists():
        for ln in open(cache_path, encoding="utf-8"):
            row = json.loads(ln)
            existing[row["id"]] = row.get("record")

    todo: list[dict[str, Any]] = []
    kept_valid = 0
    for c in safe_candidates:
        sid = c["source_id"]
        if sid in existing:
            rec = existing[sid]
            if rec is not None:
                kept_valid += 1
                continue
            if args.retry_nulls:
                todo.append(c)
        else:
            todo.append(c)

    if args.limit > 0:
        todo = todo[: args.limit]

    print(
        f"[{args.source}] total_candidates={len(safe_candidates)}, kept_valid={kept_valid}, to_process={len(todo)}",
        flush=True,
    )

    kko_block = build_kko_block()
    t0 = time.time()
    new_valid = 0
    with open(cache_path, "a", encoding="utf-8") as fh:
        for i, rec in enumerate(todo, 1):
            res = curate_one_item(rec, args.ollama_url, args.model, kko_block)
            existing[rec["source_id"]] = res
            if res is not None:
                new_valid += 1
            fh.write(json.dumps({"id": rec["source_id"], "record": res}, ensure_ascii=False) + "\n")
            if i % 10 == 0 or i == len(todo):
                fh.flush()
                el = time.time() - t0
                rate = i / max(0.1, el)
                eta = (len(todo) - i) / max(0.01, rate) / 60.0
                print(
                    f"  [{i}/{len(todo)}] new_valid={new_valid}/{i} ({100*new_valid/i:.1f}%) | "
                    f"total_valid={kept_valid + new_valid} | {rate:.2f} it/s | ETA {eta:.1f}m",
                    flush=True,
                )

    compacted = []
    valid_records = []
    for sid in sorted(existing.keys()):
        rec = existing[sid]
        if rec is not None and sid in cand_by_id:
            c = cand_by_id[sid]
            for fld in ("image_path", "image_sha256", "dhash_hex", "dhash16_hex", "width", "height"):
                rec[fld] = c[fld]
            ver = LexicalVerifier.verify(rec["question"], rec["bloom_level"])
            if ver["is_valid"]:
                valid_records.append(rec)
                compacted.append({"id": sid, "record": rec})
            else:
                compacted.append({"id": sid, "record": None})
        else:
            compacted.append({"id": sid, "record": None})

    with open(cache_path, "w", encoding="utf-8") as fh:
        for item in compacted:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    summary = {
        "source": args.source,
        "cache_path": cache_path.relative_to(ROOT_DIR).as_posix(),
        "total_cached_ids": len(compacted),
        "total_valid": len(valid_records),
        "unique_images": len({r["image_sha256"] for r in valid_records}),
        "by_subject": dict(Counter(r["subject"] for r in valid_records)),
        "by_bloom": dict(Counter(r["bloom_level"] for r in valid_records)),
        "by_subject_bloom": {
            s: dict(Counter(r["bloom_level"] for r in valid_records if r["subject"] == s))
            for s in ("Biologi", "Fisika", "Kimia", "Matematika")
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
