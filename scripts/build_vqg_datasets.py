"""Curate image-disjoint Bahasa Indonesia STEM Bloom-VQG train/val splits from verified non-Kaggle sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.kko_registry import KKO_REGISTRY
from src.cognitive_control.lexical_verifier import LexicalVerifier

TRIVIA_RE = re.compile(
    r"same genus|scientific name|common name|identify the organism|which ecosystem|"
    r"describes the .* ecosystem|what kind of ecosystem|inherited|learned behavior|adaptation",
    re.IGNORECASE,
)
ENGLISH_BLEED_RE = re.compile(
    r"\b(which of the following|what is the|what would happen|according to the|find x\b|calculate the|"
    r"determine the|how many|select the|circle the|round to the nearest)\b",
    re.IGNORECASE,
)


def clean_latex_math(text: str) -> str:
    text = re.sub(r"\\overline\{([^}]+)\}", r"ruas garis \1", text)
    text = re.sub(r"\\widehat\{([^}]+)\}", r"busur \1", text)
    text = text.replace(r"\angle", "sudut ").replace(r"\odot", "lingkaran ").replace(r"\cong", "kongruen dengan ")
    return " ".join(text.split())


def skeleton(q: str) -> str:
    s = re.sub(r"\b(yellow|green|purple|red|blue|orange|brown|black|white|A|B)\b", "<X>", " ".join(q.lower().split()))
    return re.sub(r"\d+", "<N>", s)[:80]


def select_balanced_candidates(pool_path: Path, seed: int = 42) -> list[dict[str, Any]]:
    """Filter non-trivia verified-answer HF items and cap per subject prioritizing diverse non-SQA sources."""
    rng = random.Random(seed)
    pool = [json.loads(ln) for ln in open(pool_path, encoding="utf-8")]

    cnt = Counter()
    cleaned: list[dict[str, Any]] = []
    for r in pool:
        if r.get("language") != "en":
            continue
        ans = (r.get("original_answer") or "").strip()
        q = (r.get("original_question") or "").strip()
        if not ans or len(q) < 6:
            continue
        if r["source_dataset"] == "scienceqa" and TRIVIA_RE.search(q):
            continue
        cap = 25 if r["source_dataset"] == "geometry3k" else (12 if r["source_dataset"] == "scienceqa" else 999)
        sk = (r["source_dataset"], r["subject"], skeleton(q))
        if cnt[sk] >= cap:
            continue
        cnt[sk] += 1
        cleaned.append(r)

    # Partition unique image clusters deterministically into train vs val (avoid splitting same image across splits).
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cleaned:
        by_sha[r["image_sha256"]].append(r)

    selected: list[dict[str, Any]] = []
    targets = {"Fisika": 474, "Kimia": 573, "Biologi": 560, "Matematika": 560}
    for subj, limit in targets.items():
        sub_rows = [r for r in cleaned if r["subject"] == subj]
        if len(sub_rows) <= limit:
            chosen = sub_rows
        else:
            # Stratify nicely across sources (prioritize MMMU depth + AI2D causal + ScienceQA + Geometry3K variety)
            by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in sub_rows:
                by_src[r["source_dataset"]].append(r)
            for lst in by_src.values():
                rng.shuffle(lst)
            chosen = []
            if subj == "Biologi":
                chosen.extend(by_src["mmmu"][:314])
                # Prioritize causal/analysis AI2D questions alongside diagram labeling
                ai2d_causal = [x for x in by_src["ai2d"] if any(k in x["original_question"].lower() for k in ("happen", "decreas", "increas", "remov", "compar", "predict", "why"))]
                ai2d_other = [x for x in by_src["ai2d"] if x not in ai2d_causal]
                chosen.extend(ai2d_causal[:140])
                chosen.extend(ai2d_other[:60])
                chosen.extend(by_src["scienceqa"][:60])
            elif subj == "Matematika":
                chosen.extend(by_src["mmmu"][:300])
                chosen.extend(by_src["geometry3k"][:260])
            seen_ids = {x["source_id"] for x in chosen}
            rem = [x for x in sub_rows if x["source_id"] not in seen_ids]
            rng.shuffle(rem)
            chosen = (chosen + rem)[:limit]

        # Enforce image-SHA disjoint split assignment (~15% val, preferring native validation source items)
        shas = sorted({r["image_sha256"] for r in chosen})
        rng.shuffle(shas)
        val_shas = set()
        val_target = max(1, int(round(len(shas) * 0.15)))
        for s in shas:
            if any(r.get("source_split") == "val" for r in by_sha[s]):
                val_shas.add(s)
            if len(val_shas) >= val_target:
                break
        for s in shas:
            if len(val_shas) >= val_target:
                break
            val_shas.add(s)

        for r in chosen:
            r_copy = dict(r)
            r_copy["target_split"] = "val" if r["image_sha256"] in val_shas else "train"
            selected.append(r_copy)

    return selected


def build_kko_prompt_block() -> str:
    return "\n".join(
        f"- {lvl} ({sp['nama']}): {sp['deskripsi_kognitif']} | Pilih PERSIS satu kata pembuka/utama berikut (jangan tambah akhiran '-lah' bila tidak ada): {', '.join(sp['allowed_verbs'][:5])}"
        for lvl, sp in KKO_REGISTRY.items()
    )


def translate_and_verify_item(
    rec: dict[str, Any],
    ollama_url: str,
    model: str,
    kko_block: str,
) -> dict[str, Any] | None:
    """Translate faithfully to Bahasa Indonesia, tag true Bloom C1..C5, and validate deterministically."""
    q_en = clean_latex_math(rec["original_question"])
    a_en = clean_latex_math(rec["original_answer"])
    exp_en = clean_latex_math(rec.get("original_explanation", ""))[:260]

    base_prompt = f"""Anda ahli asesmen STEM Indonesia yang jujur dan presisi.
Tugas:
1. Tentukan level Taksonomi Bloom ASLI (pilih tepat satu: C1, C2, C3, C4, atau C5) sesuai tuntutan kognitif Pertanyaan Sumber. JANGAN memaksakan C1/C2/C3 menjadi C4/C5.
{kko_block}
2. Terjemahkan Pertanyaan Sumber ke kalimat Bahasa Indonesia baku (EYD V) berbentuk soal uraian mandiri yang merujuk pada diagram/gambar, menggunakan KKO baku sesuai level terpilih tanpa Pseudo-HOTS. Hapus frasa pilihan ganda seperti "which of the following".
3. Terjemahkan Jawaban Sumber ke Bahasa Indonesia secara ringkas dan SETIA. JANGAN mengarang fakta baru di luar Jawaban Sumber; pertahankan persis semua angka, pecahan, satuan, dan rumus kimia/matematika.

Contoh format JSON keluaran (gaya kalimat saja):
{{"bloom_level": "C3", "pertanyaan_bahasa_indonesia": "Hitunglah energi kalor yang dibutuhkan untuk memanaskan 2 kg logam tersebut!", "kunci_jawaban_bahasa_indonesia": "4.200 J"}}

Mapel: {rec['subject']} ({rec['source_dataset']})
Pertanyaan EN: {q_en}
Jawaban EN: {a_en}
Konteks EN: {exp_en}

Balas HANYA JSON valid:"""

    feedback = ""
    for attempt in range(3):
        prompt = base_prompt + (f"\n\nPERBAIKAN WAJIB: {feedback}" if feedback else "")
        try:
            resp = requests.post(
                ollama_url,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 600},
                },
                timeout=90,
            )
            resp.raise_for_status()
            raw_json = resp.json()["message"]["content"]
            parsed = json.loads(raw_json)
        except Exception as exc:
            feedback = f"Keluaran harus JSON lengkap dan valid ({exc})."
            continue

        lvl = str(parsed.get("bloom_level", "")).strip().upper()[:2]
        q_id = " ".join(str(parsed.get("pertanyaan_bahasa_indonesia", "")).split())
        a_id = " ".join(str(parsed.get("kunci_jawaban_bahasa_indonesia", "")).split())

        if lvl not in KKO_REGISTRY:
            feedback = "bloom_level wajib tepat satu dari: C1, C2, C3, C4, atau C5."
            continue
        if len(q_id) < 18 or not a_id:
            feedback = "Pertanyaan Bahasa Indonesia harus lengkap (>18 karakter) dan kunci jawaban tidak boleh kosong."
            continue
        if ENGLISH_BLEED_RE.search(q_id):
            feedback = "Masih terdapat frasa bahasa Inggris yang belum diterjemahkan ke Bahasa Indonesia."
            continue

        ver = LexicalVerifier.verify(q_id, lvl)
        if not ver["is_valid"]:
            allowed = ", ".join(KKO_REGISTRY[lvl]["allowed_verbs"][:4])
            feedback = f"{ver['error_reason']} Gunakan KKO persis dari daftar level {lvl}: {allowed}."
            continue

        # Answer number/fraction preservation guard for quantitative answers
        ans_nums = re.findall(r"\d+(?:[./]\d+)?", a_en)
        if ans_nums and all(ch.isdigit() or ch in "./-+xπ " for ch in a_en.replace("\\", "")) and not any(n in a_id for n in ans_nums):
            feedback = f"Angka/pecahan jawaban sumber ({', '.join(ans_nums)}) wajib muncul persis pada kunci_jawaban_bahasa_indonesia."
            continue

        return {
            "id": rec["source_id"],
            "split": rec["target_split"],
            "subject": rec["subject"],
            "bloom_level": lvl,
            "image_path": rec["image_path"],
            "image_sha256": rec["image_sha256"],
            "dhash_hex": rec["dhash_hex"],
            "width": rec["width"],
            "height": rec["height"],
            "question": q_id,
            "answer": a_id,
            "matched_kko": ver["matched_kko"],
            "source_dataset": rec["source_dataset"],
            "original_question_en": rec["original_question"],
            "original_answer_en": rec["original_answer"],
        }
    return None


ORPHAN_MCQ_RE = re.compile(
    r"^(?:[IVX]+(?:\s*(?:,|and|dan|atau)\s*[IVX]+)*|[A-E]|\([A-E]\)|semua pernyataan benar|keduanya benar|tidak ada yang benar)\.?$",
    re.IGNORECASE,
)
DIAGRAM_PTR_RE = re.compile(r"\b(?:point|letter|labeled|region|position|titik|bagian)\b", re.IGNORECASE)
POST_TAXONOMY_RE = re.compile(
    r"\bsame species\b|\bsame genus\b|\bscientific name\b|\bcommon name\b|\bwhich organism\b.*\binvertebrate\b",
    re.IGNORECASE,
)


def passes_post_quality_filter(row: dict[str, Any]) -> tuple[bool, str]:
    """Reject self-answering leaks, orphaned MCQ Roman/letter answers, and taxonomy flashcards."""
    q_low = row["question"].lower()
    a_raw = row["answer"].strip()
    a_low = a_raw.lower()
    en_low = row["original_question_en"].lower()

    if POST_TAXONOMY_RE.search(en_low):
        return False, "taxonomy_flashcard"
    if ORPHAN_MCQ_RE.match(a_raw) and "titik" not in a_low and not DIAGRAM_PTR_RE.search(en_low):
        return False, "orphan_mcq_answer"
    if len(a_low) >= 22 and a_low in q_low:
        return False, "answer_leaked_in_question"
    if "which of the following statements is true" in en_low and row["bloom_level"] == "C5":
        return False, "tautological_c5_stem"
    return True, "ok"


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Build verified Bahasa Indonesia Bloom-VQG train/val splits.")
    parser.add_argument("--pool", type=Path, default=ROOT_DIR / "data" / "processed" / "unified_pool" / "unified_raw_pool.jsonl")
    parser.add_argument("--lock-manifest", type=Path, default=ROOT_DIR / "data" / "test_locked" / "test_locked_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT_DIR / "data" / "datasets")
    parser.add_argument("--model", default="qwen3:4b-instruct")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/chat")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dry-run-select", action="store_true", help="Inspect candidate selection counts without calling Ollama.")
    args = parser.parse_args()

    candidates = select_balanced_candidates(args.pool)
    print(f"Selected {len(candidates)} balanced candidates ({dict(Counter((r['subject'], r['target_split']) for r in candidates))})", flush=True)
    if args.dry_run_select:
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "translated_cache.jsonl"
    done_by_id: dict[str, dict[str, Any] | None] = {}
    if cache_path.exists():
        for ln in open(cache_path, encoding="utf-8"):
            row = json.loads(ln)
            done_by_id[row["id"]] = row.get("record")

    todo = [r for r in candidates if r["source_id"] not in done_by_id]
    print(f"Resuming: cached={len(done_by_id)}, remaining={len(todo)}", flush=True)

    kko_block = build_kko_prompt_block()
    t0 = time.time()
    ok_new = 0
    with open(cache_path, "a", encoding="utf-8") as cfh:
        with ThreadPoolExecutor(max_workers=args.workers) as pool_ex:
            futs = {pool_ex.submit(translate_and_verify_item, r, args.ollama_url, args.model, kko_block): r["source_id"] for r in todo}
            for i, fut in enumerate(as_completed(futs), 1):
                sid = futs[fut]
                res = fut.result()
                done_by_id[sid] = res
                if res is not None:
                    ok_new += 1
                cfh.write(json.dumps({"id": sid, "record": res}, ensure_ascii=False) + "\n")
                if i % 25 == 0 or i == len(todo):
                    cfh.flush()
                    elapsed = time.time() - t0
                    rate = i / max(0.1, elapsed)
                    eta_m = (len(todo) - i) / max(0.01, rate) / 60.0
                    print(f"[{i}/{len(todo)}] valid_new={ok_new}/{i} ({100*ok_new/i:.1f}%) | {rate:.2f} it/s | ETA {eta_m:.1f}m", flush=True)

    raw_valid = [v for v in done_by_id.values() if v is not None]
    scrub_dropped = Counter()
    valid_rows: list[dict[str, Any]] = []
    for v in raw_valid:
        ok, reason = passes_post_quality_filter(v)
        if ok:
            valid_rows.append(v)
        else:
            scrub_dropped[reason] += 1

    # Assert strict zero leakage against test_locked and enforce global SHA/dHash<=6 disjointness between train and val
    locked = json.loads(args.lock_manifest.read_text(encoding="utf-8"))
    blocked_sha = set(locked["blocked_sha256"])
    blocked_dh = [int(h, 16) for h in locked["blocked_dhashes_hex"]]

    # Group rows by exact SHA first, then enforce split consistency across dHash <= 6 neighbors
    split_by_sha: dict[str, str] = {}
    for row in valid_rows:
        sha = row["image_sha256"]
        assert sha not in blocked_sha
        dh = int(row["dhash_hex"], 16)
        assert all((dh ^ bdh).bit_count() > 6 for bdh in blocked_dh)
        # If any cross-subject row assigned conflicting splits, deterministically pin the shared image to 'train'
        prev = split_by_sha.get(sha)
        split_by_sha[sha] = "train" if prev == "train" or row["split"] == "train" else "val"

    # Also unify any near-duplicate dHash <= 6 pair between val and train into 'train'
    train_dhs = [int(r["dhash_hex"], 16) for r in valid_rows if split_by_sha[r["image_sha256"]] == "train"]
    for row in valid_rows:
        sha = row["image_sha256"]
        if split_by_sha[sha] == "val":
            dh = int(row["dhash_hex"], 16)
            if any((dh ^ tdh).bit_count() <= 6 for tdh in train_dhs):
                split_by_sha[sha] = "train"

    for row in valid_rows:
        row["split"] = split_by_sha[row["image_sha256"]]

    train_shas = {r["image_sha256"] for r in valid_rows if r["split"] == "train"}
    val_shas = {r["image_sha256"] for r in valid_rows if r["split"] == "val"}
    assert train_shas.isdisjoint(val_shas), "Train/Val image overlap detected!"
    train_dhs_chk = [int(r["dhash_hex"], 16) for r in valid_rows if r["split"] == "train"]
    for r in valid_rows:
        if r["split"] == "val":
            dh = int(r["dhash_hex"], 16)
            assert all((dh ^ tdh).bit_count() > 6 for tdh in train_dhs_chk), "Train/Val near-dup dHash <= 6 overlap!"

    train_rows = [r for r in valid_rows if r["split"] == "train"]
    val_rows = [r for r in valid_rows if r["split"] == "val"]

    for fname, rows in [("train.jsonl", train_rows), ("val.jsonl", val_rows)]:
        with open(args.out_dir / fname, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "total_valid": len(valid_rows),
        "scrub_dropped": dict(scrub_dropped),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "train_unique_images": len(train_shas),
        "val_unique_images": len(val_shas),
        "train_by_subject": dict(Counter(r["subject"] for r in train_rows)),
        "val_by_subject": dict(Counter(r["subject"] for r in val_rows)),
        "train_by_subject_bloom": {s: dict(Counter(r["bloom_level"] for r in train_rows if r["subject"] == s)) for s in ("Biologi", "Fisika", "Kimia", "Matematika")},
        "val_by_subject_bloom": {s: dict(Counter(r["bloom_level"] for r in val_rows if r["subject"] == s)) for s in ("Biologi", "Fisika", "Kimia", "Matematika")},
        "train_by_source": dict(Counter(r["source_dataset"] for r in train_rows)),
        "leakage_vs_test_locked": 0,
        "train_val_image_overlap": 0,
    }
    (args.out_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
