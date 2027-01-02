"""Normalisasi redaksi Bahasa Indonesia MIPA (SMP/SMA) secara deterministik pada train.jsonl & val.jsonl.

Menjaga 100% integritas proposal:
- Jumlah baris, ID, gambar, split train (2.627) / val (442), dan distribusi Bloom C1-C5 TIDAK berubah.
- TIDAK menyentuh data/test_locked/ sama sekali.
- Tidak mengarang fakta ilmiah atau kunci jawaban baru; hanya merapikan:
  1. Diksi C5 non-sains hasil terjemahan ('keabsahan', 'validitas', 'argumen kritis') menjadi
     gaya evaluasi sains Indonesia (Nilailah / Periksalah / Buktikan / Evaluasilah apakah...).
  2. Terjemahan keliru istilah MIPA ('solusi' -> 'larutan' pada Kimia konsentrasi partikel,
     'ratio' -> 'rasio', 'trend' -> 'tren').
  3. Kapitalisasi awal kalimat dan tanda baca penutup baku.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cognitive_control.lexical_verifier import LexicalVerifier

# Urutan aturan C5 dari paling spesifik ke paling umum (deterministik & anti-duplikasi kata 'benar')
C5_RULES: List[Tuple[re.Pattern[str], Any]] = [
    # 1. Pola "Evaluasilah keabsahan pernyataan: '...' Jelaskan apakah..."
    (
        re.compile(r"^Evaluasilah\s+keabsahan\s+pernyataan\s*:\s*", re.IGNORECASE),
        "Nilailah pernyataan berikut: ",
    ),
    # 2. Pola "Evaluasilah keabsahan pernyataan berikut..."
    (
        re.compile(r"^Evaluasilah\s+keabsahan\s+pernyataan\s+berikut\b", re.IGNORECASE),
        "Nilailah pernyataan berikut",
    ),
    # 3. Pola "Evaluasilah keabsahan argumen bahwa ..." (bukti matematika/fisika)
    (
        re.compile(r"^Evaluasilah\s+keabsahan\s+argumen\s+bahwa\s+", re.IGNORECASE),
        "Buktikan apakah ",
    ),
    # 4. Pola "Evaluasilah keabsahan hipotesis bahwa ..."
    (
        re.compile(r"^Evaluasilah\s+keabsahan\s+hipotesis\s+bahwa\s+", re.IGNORECASE),
        "Nilailah apakah dugaan bahwa ",
    ),
    # 5. Pola "Evaluasilah keabsahan observasi bahwa ..."
    (
        re.compile(r"^Evaluasilah\s+keabsahan\s+observasi\s+bahwa\s+", re.IGNORECASE),
        "Periksalah apakah pengamatan bahwa ",
    ),
    # 6. Pola "Evaluasilah (keabsahan|validitas) pernyataan bahwa ..."
    (
        re.compile(r"^Evaluasilah\s+(?:keabsahan|validitas)\s+pernyataan\s+bahwa\s+", re.IGNORECASE),
        "Evaluasilah apakah pernyataan bahwa ",
    ),
    # 7. Pola "Evaluasilah (keabsahan|validitas) (perbandingan|perhitungan|urutan|hukum|prosedur|nilai|reaksi|...)"
    (
        re.compile(r"^Evaluasilah\s+(?:keabsahan|validitas)\s+", re.IGNORECASE),
        "Periksalah ketepatan ",
    ),
    # 8. Frasa tengah/akhir kalimat yang memuat 'keabsahan' / 'validitas' / 'argumen kritis'
    (
        re.compile(r"\bbuktikan\s+keabsahan\s+(pernyataan|hipotesis|argumen)\b", re.IGNORECASE),
        r"buktikan kebenaran \1",
    ),
    (
        re.compile(r"\bkeabsahan\s+atau\s+ketidakabsahan\b", re.IGNORECASE),
        "benar atau salahnya",
    ),
    (
        re.compile(r"\bketidakabsahan\b", re.IGNORECASE),
        "kekeliruan",
    ),
    (
        re.compile(r"\bkeabsahan\b", re.IGNORECASE),
        "ketepatan",
    ),
    (
        re.compile(r"\bvaliditas\b", re.IGNORECASE),
        "ketepatan",
    ),
    (
        re.compile(r"\bberikan\s+argumen\s+kritis\s+untuk\s+mendukung\s+atau\s+menolak\b", re.IGNORECASE),
        "jelaskan alasan ilmiah untuk mendukung atau menyangkal",
    ),
    (
        re.compile(r"\bberikan\s+argumen\s+kritis\s+untuk\s+menunjukkan\b", re.IGNORECASE),
        "jelaskan alasan ilmiah untuk menunjukkan",
    ),
    (
        re.compile(r"\bberikan\s+argumen\s+kritisnya\b", re.IGNORECASE),
        "jelaskan alasan ilmiahnya",
    ),
    (
        re.compile(r"\bberikan\s+argumen\s+kritis\b", re.IGNORECASE),
        "jelaskan alasan ilmiah",
    ),
    (
        re.compile(r"\bberikan\s+alasan\s+kritis\b", re.IGNORECASE),
        "jelaskan alasan ilmiah",
    ),
    (
        re.compile(r"\bargumen\s+kritis(nya)?\b", re.IGNORECASE),
        r"alasan ilmiah\1",
    ),
    (
        re.compile(r"\bdengan\s+argumen\s+ilmiah\b", re.IGNORECASE),
        "dengan alasan ilmiah",
    ),
    (
        re.compile(r"\bmelalui\s+argumen\s+induktif\b", re.IGNORECASE),
        "dengan penalaran induktif",
    ),
    # 9. Rapikan 'konfigurasi' non-kimia (JANGAN sentuh 'konfigurasi elektron'!)
    (
        re.compile(r"\bkonfigurasi\s+gerak\b", re.IGNORECASE),
        "pola gerak",
    ),
    (
        re.compile(r"\bkonfigurasi\s+geometri\b", re.IGNORECASE),
        "susunan bangun geometri",
    ),
    (
        re.compile(r"\bkonfigurasi\s+refleksi\b", re.IGNORECASE),
        "lintasan pemantulan",
    ),
    (
        re.compile(r"\bkonfigurasi\s+sinar\b", re.IGNORECASE),
        "arah sinar",
    ),
]


def _ensure_apakah_predicate(q: str) -> str:
    """Jika kalimat dibuka 'Evaluasilah apakah pernyataan bahwa ...' atau 'Nilailah apakah dugaan bahwa ...'
    tanpa predikat kebenaran di akhir/klausa, tutup rapi dengan 'sudah tepat' agar gramatikal Bahasa Indonesia."""
    low = q.lower()
    if not re.match(r"^(?:evaluasilah|nilailah|periksalah)\s+apakah\s+(?:pernyataan|dugaan|pengamatan)\s+bahwa\b", low):
        return q
    # Jika sudah memuat kata evaluasi kebenaran (benar/salah/tepat/sesuai/valid/keliru), tidak perlu ditambah
    if re.search(r"\b(?:benar|salah|tepat|sesuai|keliru|valid|konsisten|jelaskan apakah)\b", low):
        return q
    # Sisipkan 'sudah tepat' sebelum klausa pendukung ('berdasarkan'/'dengan merujuk'/'dengan mempertimbangkan') atau akhir kalimat
    m_ctx = re.search(r"(?:,\s*|\s+)(?:berdasarkan|dengan\s+merujuk|dengan\s+mempertimbangkan)\b", q, re.IGNORECASE)
    if m_ctx:
        idx = m_ctx.start()
        return q[:idx].rstrip() + " sudah tepat" + q[idx:]
    m_end = re.search(r"([.!?]+)$", q)
    if m_end:
        return q[: m_end.start()].rstrip() + " sudah tepat" + m_end.group(1)
    return q.rstrip() + " sudah tepat!"


def normalize_row(row: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Kembalikan salinan baris yang dirapikan beserta daftar tag perubahan yang diterapkan."""
    out = dict(row)
    q = " ".join(str(out.get("question", "")).split()).strip()
    a = str(out.get("answer", "")).strip()
    tags: List[str] = []

    level = str(out.get("bloom_level", "")).upper().strip()
    subject = str(out.get("subject", "")).strip()

    # 1. Normalisasi gaya C5 sains Indonesia
    if level == "C5":
        q_before = q
        for rx, repl in C5_RULES:
            q = rx.sub(repl, q)
        q = _ensure_apakah_predicate(q)
        if q != q_before:
            tags.append("c5_style")

    # 2. Perbaikan terjemahan istilah MIPA baku (KBBI)
    q_term = q
    if subject == "Kimia" and re.search(r"\bsolusi\b", q, re.IGNORECASE) and "konsentrasi" in q.lower():
        q = re.sub(r"\bSolusi\b", "Larutan", q)
        q = re.sub(r"\bsolusi\b", "larutan", q)
        if re.match(r"^Solusi\s+[A-Z0-9]+$", a):
            a = re.sub(r"^Solusi\b", "Larutan", a)
            tags.append("kimia_larutan_ans")
        tags.append("kimia_larutan")

    if re.search(r"\bratio\b", q, re.IGNORECASE):
        q = re.sub(r"\bRatio\b", "Rasio", q)
        q = re.sub(r"\bratio\b", "rasio", q)
        tags.append("kbbi_rasio")

    if re.search(r"\btrend\b", q, re.IGNORECASE):
        q = re.sub(r"\bTrend\b", "Tren", q)
        q = re.sub(r"\btrend\b", "tren", q)
        tags.append("kbbi_tren")

    # 3. Kapitalisasi awal kalimat
    if q and q[0].islower():
        q = q[0].upper() + q[1:]
        tags.append("capitalize")

    # 4. Tanda baca penutup baku (kalimat perintah imperatif ditutup '!', kecuali memuat 'manakah')
    if q and re.search(r"[a-zA-Z0-9)\]]$", q):
        punct = "?" if re.search(r"\bmanakah\b", q.lower()) else "!"
        q = q + punct
        tags.append("punctuation")

    q = " ".join(q.split()).strip()
    out["question"] = q
    out["answer"] = a
    return out, tags


def process_file(path: Path, apply: bool) -> Dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    cleaned_rows: List[Dict[str, Any]] = []
    tag_counts: Dict[str, int] = {}
    changed_examples: List[Dict[str, str]] = []
    kko_regressions = 0

    for r in rows:
        old_v = LexicalVerifier.verify(r["question"], r["bloom_level"])["is_valid"]
        nr, tags = normalize_row(r)
        new_v = LexicalVerifier.verify(nr["question"], nr["bloom_level"])["is_valid"]
        if old_v and not new_v:
            kko_regressions += 1
            raise RuntimeError(f"KKO regression on {r['id']} ({r['bloom_level']}):\n  OLD: {r['question']}\n  NEW: {nr['question']}")
        cleaned_rows.append(nr)
        if tags:
            for t in tags:
                tag_counts[t] = tag_counts.get(t, 0) + 1
            if len(changed_examples) < 20:
                changed_examples.append(
                    {
                        "id": r["id"],
                        "subject": r["subject"],
                        "level": r["bloom_level"],
                        "tags": ",".join(tags),
                        "old_q": r["question"],
                        "new_q": nr["question"],
                    }
                )

    assert len(cleaned_rows) == len(rows), "Row count mismatch!"
    if apply:
        path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in cleaned_rows) + "\n",
            encoding="utf-8",
        )

    rem_keabsahan = sum(1 for r in cleaned_rows if re.search(r"keabsahan", r["question"], re.IGNORECASE))
    rem_validitas = sum(1 for r in cleaned_rows if re.search(r"\bvaliditas\b", r["question"], re.IGNORECASE))
    return {
        "file": str(path),
        "total_rows": len(rows),
        "modified_rows": sum(1 for a, b in zip(rows, cleaned_rows) if a != b),
        "tag_counts": tag_counts,
        "remaining_keabsahan": rem_keabsahan,
        "remaining_validitas": rem_validitas,
        "kko_regressions": kko_regressions,
        "examples": changed_examples,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Normalisasi redaksi Bahasa Indonesia MIPA pada train.jsonl & val.jsonl.")
    ap.add_argument("--apply", action="store_true", help="Tulis perubahan ke data/datasets/train.jsonl & val.jsonl.")
    args = ap.parse_args()

    for rel in ("data/datasets/train.jsonl", "data/datasets/val.jsonl"):
        rep = process_file(ROOT / rel, apply=args.apply)
        print(f"\n=== {rel} ({'APPLIED' if args.apply else 'DRY-RUN'}) ===")
        print(
            f"total={rep['total_rows']} | modified={rep['modified_rows']} | "
            f"remaining_keabsahan={rep['remaining_keabsahan']} | remaining_validitas={rep['remaining_validitas']} | "
            f"kko_regressions={rep['kko_regressions']}"
        )
        print("tags:", json.dumps(rep["tag_counts"], ensure_ascii=False))
        for ex in rep["examples"][:12]:
            print(f"  [{ex['id']} | {ex['subject']} {ex['level']} | {ex['tags']}]")
            print(f"    OLD: {ex['old_q'][:150]}")
            print(f"    NEW: {ex['new_q'][:150]}")


if __name__ == "__main__":
    main()
