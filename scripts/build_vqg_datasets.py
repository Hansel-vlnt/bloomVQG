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
ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def clean_latex_math(text: str) -> str:
    text = re.sub(r"\\overline\{([^}]+)\}", r"ruas garis \1", text)
    text = re.sub(r"\\widehat\{([^}]+)\}", r"busur \1", text)
    text = text.replace(r"\angle", "sudut ").replace(r"\odot", "lingkaran ").replace(r"\cong", "kongruen dengan ")
    return " ".join(text.split())


def skeleton(q: str) -> str:
    s = re.sub(r"\b(yellow|green|purple|red|blue|orange|brown|black|white|A|B)\b", "<X>", " ".join(q.lower().split()))
    return re.sub(r"\d+", "<N>", s)[:80]


EXCLUDED_PRE2022_SOURCES = {"ai2d", "geometry3k", "geoqa"}


def select_balanced_candidates(
    pool_path: Path,
    keep_cache: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Preserve already-translated valid items from 2022-2025 sources and add targeted gap fillers."""
    rng = random.Random(seed)
    pool = [json.loads(ln) for ln in open(pool_path, encoding="utf-8")]
    pool = [r for r in pool if r.get("source_dataset") not in EXCLUDED_PRE2022_SOURCES]
    pool_by_id = {r["source_id"]: r for r in pool}

    selected_map: dict[str, dict[str, Any]] = {}
    used_shas: set[str] = set()

    # 1. Preserve valid previously cached items whose source question hasn't changed (refreshes image paths/hashes).
    if keep_cache:
        for sid, cached in keep_cache.items():
            if not cached or sid not in pool_by_id:
                continue
            r = pool_by_id[sid]
            if r.get("language") not in ("en", "zh"):
                continue
            # Refresh ScienceQA Genetics items that now include essential trait-dominance hint context.
            if r.get("source_category") == "Genes to traits" and cached.get("original_question_en") != r.get("original_question"):
                continue
            selected_map[sid] = dict(r)
            used_shas.add(r["image_sha256"])

    # 2. Sample targeted Paket 2 additions from pool records not yet in selected_map.
    unpicked = [
        r for r in pool
        if r["source_id"] not in selected_map
        and r.get("language") in ("en", "zh")
        and (r.get("original_answer") or "").strip()
        and len((r.get("original_question") or "").strip()) >= 6
    ]

    def take_unique(rows: list[dict[str, Any]], limit: int, prefer_new_sha: bool = True) -> list[dict[str, Any]]:
        copied = list(rows)
        rng.shuffle(copied)
        out: list[dict[str, Any]] = []
        local_shas: set[str] = set()
        for r in copied:
            sha = r["image_sha256"]
            if prefer_new_sha and (sha in used_shas or sha in local_shas):
                continue
            local_shas.add(sha)
            out.append(r)
            if len(out) >= limit:
                break
        return out

    # 2a. Biologi C3 gap: ScienceQA Genes to traits (Punnett squares & genetic probability) across all splits.
    sqa_pun = [r for r in unpicked if r["source_dataset"] == "scienceqa" and r.get("source_category") == "Genes to traits"]
    for r in take_unique(sqa_pun, 160, prefer_new_sha=False):
        selected_map[r["source_id"]] = dict(r)
        used_shas.add(r["image_sha256"])

    # 2b. C2 gap across all 4 subjects: ChartX STEM figures (aim ~90 per subject).
    cx_rows = [r for r in unpicked if r["source_dataset"] == "chartx"]
    for subj in ("Biologi", "Fisika", "Kimia", "Matematika"):
        for r in take_unique([x for x in cx_rows if x["subject"] == subj], 90):
            selected_map[r["source_id"]] = dict(r)
            used_shas.add(r["image_sha256"])

    # 2c. Fisika/Matematika C4-C5 gap: OlympiadBench (all TP theorem proofs + diverse OE single-image problems).
    ob_rows = [r for r in unpicked if r["source_dataset"] == "olympiadbench"]
    ob_tp = [r for r in ob_rows if r.get("sibi_bloom_kko") == "C5"]
    ob_oe_phy = [r for r in ob_rows if r["subject"] == "Fisika" and r.get("sibi_bloom_kko") != "C5"]
    ob_oe_math = [r for r in ob_rows if r["subject"] == "Matematika" and r.get("sibi_bloom_kko") != "C5"]
    for r in ob_tp + take_unique(ob_oe_phy, 65) + take_unique(ob_oe_math, 55):
        selected_map[r["source_id"]] = dict(r)
        used_shas.add(r["image_sha256"])

    # 2d. Biologi microscopy C2/C4/C5 gap: MicroVQA (disjoint images between Q&A and hypothesis critique).
    mv_qa = [r for r in unpicked if r["source_dataset"] == "microvqa" and r["source_id"].startswith("mv_qa_")]
    mv_eval = [r for r in unpicked if r["source_dataset"] == "microvqa" and r["source_id"].startswith("mv_eval_")]
    for r in take_unique(mv_qa, 65):
        selected_map[r["source_id"]] = dict(r)
        used_shas.add(r["image_sha256"])
    for r in take_unique([x for x in mv_eval if x["image_sha256"] not in used_shas], 55):
        selected_map[r["source_id"]] = dict(r)
        used_shas.add(r["image_sha256"])

    # 3. Assign deterministic ~15% validation split stratified by (subject, source_dataset) on unique image SHAs.
    selected = list(selected_map.values())
    sha_group: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_sha_keys: set[str] = set()
    for r in selected:
        sha = r["image_sha256"]
        if sha not in seen_sha_keys:
            seen_sha_keys.add(sha)
            sha_group[(r["subject"], r["source_dataset"])].append(sha)

    val_shas: set[str] = set()
    for key, shas in sorted(sha_group.items()):
        shas_sorted = sorted(shas)
        rng.shuffle(shas_sorted)
        if len(shas_sorted) >= 4:
            k_val = max(1, int(round(len(shas_sorted) * 0.15)))
            val_shas.update(shas_sorted[:k_val])

    for r in selected:
        r["target_split"] = "val" if r["image_sha256"] in val_shas else "train"
    return selected


def build_kko_prompt_block() -> str:
    preferred_c2 = ["jelaskan", "uraikan", "terangkan", "rangkumlah", "apa fungsi"]
    lines = []
    for lvl, sp in KKO_REGISTRY.items():
        verbs = preferred_c2 if lvl == "C2" else sp["allowed_verbs"][:5]
        lines.append(
            f"- {lvl} ({sp['nama']}): {sp['deskripsi_kognitif']} | Pilih PERSIS satu kata pembuka/utama berikut (jangan tambah akhiran '-lah' bila tidak ada): {', '.join(verbs)}"
        )
    return "\n".join(lines)


def translate_and_verify_item(
    rec: dict[str, Any],
    ollama_url: str,
    model: str,
    kko_block: str,
) -> dict[str, Any] | None:
    """Translate faithfully to Bahasa Indonesia, tag true Bloom C1..C5, and validate deterministically."""
    q_en = clean_latex_math(rec["original_question"])
    a_en = clean_latex_math(rec["original_answer"])
    exp_en = clean_latex_math(rec.get("original_explanation", ""))[:1000 if rec["source_dataset"] == "olympiadbench" else 360]
    bloom_hint = rec.get("sibi_bloom_kko")
    src_lang = "Mandarin (ZH)" if rec.get("language") == "zh" else "Inggris (EN)"
    if bloom_hint == "C5" and rec["source_dataset"] == "olympiadbench":
        bloom_rule = "1. WAJIB gunakan level Taksonomi Bloom **C5** dan awali pertanyaan dengan kata kerja pembuka 'Buktikan' atau 'Evaluasilah'."
    elif bloom_hint in KKO_REGISTRY:
        bloom_rule = f"1. WAJIB gunakan level Taksonomi Bloom **{bloom_hint}** untuk item ini ({KKO_REGISTRY[bloom_hint]['nama']}). Pilih KKO pembuka yang alami dan sesuai persis untuk {bloom_hint} (hindari kalimat terpotong/canggung)."
    else:
        bloom_rule = "1. Tentukan level Taksonomi Bloom ASLI (pilih tepat satu: C1, C2, C3, C4, atau C5) sesuai tuntutan kognitif Pertanyaan Sumber. JANGAN memaksakan C1/C2/C3 menjadi C4/C5."

    base_prompt = f"""Anda ahli asesmen STEM Indonesia yang jujur dan presisi.
Tugas:
{bloom_rule}
{kko_block}
2. Terjemahkan Pertanyaan Sumber dari bahasa {src_lang} ke kalimat Bahasa Indonesia baku (EYD V) berbentuk soal uraian mandiri yang merujuk pada diagram/gambar, menggunakan KKO baku sesuai level terpilih tanpa Pseudo-HOTS. Hapus frasa pilihan ganda seperti "which of the following" atau huruf opsi A/B/C/D. Untuk genetika, sertakan ringkas informasi alel dominan/resesif dari soal agar mandiri. Untuk geometri, gunakan istilah baku ('lingkaran dalam', 'garis singgung'). Ejaan EYD V baku: dominan, resesif, homozigot, heterozigot, fenotipe, genotipe.
3. Terjemahkan atau ringkas Jawaban Sumber ke Bahasa Indonesia secara utuh (1-2 kalimat selesai, jangan terpotong tengah kalimat) dan SETIA. JANGAN mengarang fakta/bukti di luar Jawaban & Konteks Sumber; pertahankan persis semua angka, pecahan, rasio, satuan, dan rumus kimia/matematika. JANGAN menyisakan huruf Mandarin/Hanzi.

Contoh format JSON keluaran (gaya kalimat saja):
{{"bloom_level": "C3", "pertanyaan_bahasa_indonesia": "Hitunglah energi kalor yang dibutuhkan untuk memanaskan 2 kg logam tersebut!", "kunci_jawaban_bahasa_indonesia": "4.200 J"}}

Mapel: {rec['subject']} ({rec['source_dataset']})
Pertanyaan Sumber ({rec.get('language', 'en').upper()}): {q_en}
Jawaban Sumber: {a_en}
Konteks: {exp_en}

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
                    "options": {"temperature": 0.0, "num_predict": 1000},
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

        if lvl not in KKO_REGISTRY or (bloom_hint in KKO_REGISTRY and lvl != bloom_hint):
            feedback = f"bloom_level wajib tepat {bloom_hint}." if bloom_hint in KKO_REGISTRY else "bloom_level wajib tepat satu dari: C1, C2, C3, C4, atau C5."
            continue
        if len(q_id) < 18 or not a_id:
            feedback = "Pertanyaan Bahasa Indonesia harus lengkap (>18 karakter) dan kunci jawaban tidak boleh kosong."
            continue
        if ENGLISH_BLEED_RE.search(q_id) or ZH_CHAR_RE.search(q_id) or ZH_CHAR_RE.search(a_id):
            feedback = "Masih terdapat frasa bahasa Inggris atau aksara Mandarin/Hanzi yang belum diterjemahkan ke Bahasa Indonesia."
            continue

        ver = LexicalVerifier.verify(q_id, lvl)
        if not ver["is_valid"]:
            allowed = ", ".join(KKO_REGISTRY[lvl]["allowed_verbs"][:4])
            feedback = f"{ver['error_reason']} Gunakan KKO persis dari daftar level {lvl}: {allowed}."
            continue

        # Answer number/fraction preservation guard for quantitative answers
        ans_nums = re.findall(r"\d+(?:[./]\d+)?", a_en)
        if ans_nums and all(ch.isdigit() or ch in "./-+xπ°: " for ch in a_en.replace("\\", "")) and not any(n in a_id for n in ans_nums):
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
            "dhash16_hex": rec.get("dhash16_hex", ""),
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
    if ORPHAN_MCQ_RE.match(a_raw) and a_raw and "titik" not in a_low and not DIAGRAM_PTR_RE.search(en_low):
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
    parser.add_argument("--reuse-global-cache-only", action="store_true", help="Reuse cached global items only without translating new global rows.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "translated_cache.jsonl"
    done_by_id: dict[str, dict[str, Any] | None] = {}
    if cache_path.exists():
        for ln in open(cache_path, encoding="utf-8"):
            row = json.loads(ln)
            done_by_id[row["id"]] = row.get("record")

    candidates = select_balanced_candidates(args.pool, keep_cache=done_by_id)
    if args.reuse_global_cache_only:
        candidates = [r for r in candidates if done_by_id.get(r["source_id"]) is not None]
    cand_by_id = {r["source_id"]: r for r in candidates}
    print(f"Selected {len(candidates)} balanced candidates ({dict(Counter((r['subject'], r['source_dataset']) for r in candidates))})", flush=True)

    # Check which selected items already have matching cache vs need fresh Ollama translation
    todo: list[dict[str, Any]] = []
    cached_hits = 0
    for r in candidates:
        sid = r["source_id"]
        c = done_by_id.get(sid)
        if c and not (r.get("source_category") == "Genes to traits" and c.get("original_question_en") != r.get("original_question")):
            cached_hits += 1
        else:
            todo.append(r)

    if args.dry_run_select:
        print(f"Dry-run summary: cached_valid_reused={cached_hits}, new_to_translate={len(todo)}", flush=True)
        print("New by source & subject:", dict(Counter((r["source_dataset"], r["subject"]) for r in todo)), flush=True)
        return

    print(f"Resuming: cached_reused={cached_hits}, remaining_to_translate={len(todo)}", flush=True)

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

    # Assemble ONLY currently selected records and refresh image paths/hashes/splits from unified_raw_pool.
    raw_valid: list[dict[str, Any]] = []
    for sid, cand in cand_by_id.items():
        cached = done_by_id.get(sid)
        if not cached:
            continue
        rec = dict(cached)
        for fld in ("image_path", "image_sha256", "dhash_hex", "dhash16_hex", "width", "height"):
            rec[fld] = cand[fld]
        rec["split"] = cand["target_split"]
        raw_valid.append(rec)
    # Include verified local Indonesian sources (sibi_kurmer & osn_2025) with deterministic ~15% stratified val split.
    local_rng = random.Random(42)
    local_items: list[dict[str, Any]] = []
    for local_fname in ("sibi_kurmer_cache.jsonl", "osn_2025_cache.jsonl"):
        local_path = args.out_dir / local_fname
        if not local_path.exists():
            continue
        by_id_local: dict[str, dict[str, Any]] = {}
        for ln in open(local_path, encoding="utf-8"):
            row_l = json.loads(ln)
            item = row_l.get("record")
            if item:
                by_id_local[row_l["id"]] = dict(item)
            elif row_l.get("id") in by_id_local:
                by_id_local.pop(row_l["id"], None)
        local_items.extend(by_id_local.values())

    if local_items:
        l_sha_group: dict[tuple[str, str], list[str]] = defaultdict(list)
        l_seen_shas: set[str] = set()
        for r in local_items:
            sha = r["image_sha256"]
            if sha not in l_seen_shas:
                l_seen_shas.add(sha)
                l_sha_group[(r["subject"], r["source_dataset"])].append(sha)
        l_val_shas: set[str] = set()
        for _, shas in sorted(l_sha_group.items()):
            shas_s = sorted(shas)
            local_rng.shuffle(shas_s)
            if len(shas_s) >= 4:
                k_val = max(1, int(round(len(shas_s) * 0.15)))
                l_val_shas.update(shas_s[:k_val])
        for r in local_items:
            r["split"] = "val" if r["image_sha256"] in l_val_shas else "train"
            raw_valid.append(r)
    scrub_dropped = Counter()
    valid_rows: list[dict[str, Any]] = []
    for v in raw_valid:
        ok, reason = passes_post_quality_filter(v)
        if ok:
            valid_rows.append(v)
        else:
            scrub_dropped[reason] += 1

    # Assert strict zero leakage against test_locked and enforce SHA-256 + high-res dHash16<=12 disjointness between train and val
    locked = json.loads(args.lock_manifest.read_text(encoding="utf-8"))
    blocked_sha = set(locked["blocked_sha256"])
    blocked_dh = [int(h, 16) for h in locked["blocked_dhashes_hex"]]

    split_by_sha: dict[str, str] = {}
    for row in valid_rows:
        sha = row["image_sha256"]
        assert sha not in blocked_sha
        dh = int(row["dhash_hex"], 16)
        assert all((dh ^ bdh).bit_count() > 6 for bdh in blocked_dh)
        prev = split_by_sha.get(sha)
        split_by_sha[sha] = "train" if prev == "train" or row["split"] == "train" else "val"

    # Unify any high-res 16x16 dHash <= 12 near-duplicate pair between val and train into 'train' (preserves distinct Punnett grids)
    train_dh16s = [int(r["dhash16_hex"], 16) for r in valid_rows if split_by_sha[r["image_sha256"]] == "train" and r.get("dhash16_hex")]
    for row in valid_rows:
        sha = row["image_sha256"]
        if split_by_sha[sha] == "val" and row.get("dhash16_hex"):
            dh16 = int(row["dhash16_hex"], 16)
            if any((dh16 ^ tdh).bit_count() <= 12 for tdh in train_dh16s):
                split_by_sha[sha] = "train"

    for row in valid_rows:
        row["split"] = split_by_sha[row["image_sha256"]]

    train_shas = {r["image_sha256"] for r in valid_rows if r["split"] == "train"}
    val_shas = {r["image_sha256"] for r in valid_rows if r["split"] == "val"}
    assert train_shas.isdisjoint(val_shas), "Train/Val image overlap detected!"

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
        "val_by_source": dict(Counter(r["source_dataset"] for r in val_rows)),
        "leakage_vs_test_locked": 0,
        "train_val_image_overlap": 0,
    }
    (args.out_dir / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
