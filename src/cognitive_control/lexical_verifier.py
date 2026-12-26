"""Modul Verifikasi Leksikal Deterministik Taksonomi Bloom (Layer 1 Verifier).
Menerapkan pencocokan frasa terpanjang lebih dahulu (longest-match first) pada posisi KKO
pertama, deteksi Pseudo-HOTS, penolakan kalimat tanya bebas, dan deteksi cognitive drift
sesuai Proposal Bab II 2.6, Bab III 3.3.5, dan Lampiran 4.
"""

import re
from typing import Dict, Any, List, Optional, Tuple
from .kko_registry import KKO_REGISTRY

INTERROGATIVE_START_RE = re.compile(r"^(?:mengapa|bagaimana|apa|apakah|siapa|kapan|berapakah)\b", re.IGNORECASE)


def _all_kko_entries() -> List[Tuple[str, str]]:
    """Kembalikan seluruh pasangan (kko, level) terurut dari frasa terpanjang ke terpendek."""
    pairs = [(kko.lower(), lvl) for lvl, spec in KKO_REGISTRY.items() for kko in spec["allowed_verbs"]]
    pairs.sort(key=lambda item: len(item[0]), reverse=True)
    return pairs


ALL_KKO_ENTRIES: List[Tuple[str, str]] = _all_kko_entries()


class LexicalVerifier:
    """Verifikator aturan leksikal untuk memastikan kepatuhan level Taksonomi Bloom."""

    @staticmethod
    def extract_question_text(raw_output: str) -> str:
        """Mengekstrak kalimat pertanyaan dari berbagai format teks luaran LLM/VLM."""
        if not raw_output:
            return ""

        text = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.IGNORECASE | re.DOTALL).strip()

        q_match = re.search(
            r"(?:\*\*|\#\#)?\s*Pertanyaan\s*(?:\*\*)?:\s*(.*?)(?=\n\s*(?:\*\*|\#\#)?\s*(?:Kunci Jawaban|Jawaban|Penjelasan|Kunci|\[Konsep|\[Bukti|\*\*Bukti)|$)",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if q_match:
            extracted = re.sub(r"^\*+|\*+$", "", q_match.group(1).strip()).strip()
            joined_q = " ".join(ln.strip() for ln in extracted.splitlines() if ln.strip())
            if joined_q:
                return joined_q

        json_q = re.search(r'"(?:question_stem|question)":\s*"([^"]+)"', text)
        if json_q:
            return json_q.group(1).strip()

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            clean_line = re.sub(r"^[\*\-\#\d\.\s]+", "", line).strip()
            if "?" in clean_line or any(
                clean_line.lower().startswith(v)
                for v in ("sebutkan", "jelaskan", "hitunglah", "analisislah", "evaluasilah", "tentukan", "bandingkan", "buktikan")
            ):
                return clean_line

        if lines:
            return re.sub(r"^[\*\-\#\d\.\s]+", "", lines[0]).strip()
        return text

    @staticmethod
    def _find_primary_kko(stem_lower: str) -> Optional[Tuple[int, str, str]]:
        """Cari KKO pada posisi paling awal; bila posisi sama, pilih frasa terpanjang (longest-match first)."""
        matches: List[Tuple[int, int, str, str]] = []
        for kko, lvl in ALL_KKO_ENTRIES:
            pattern = r"(?:\b|^)" + re.escape(kko) + r"(?:\b|$)"
            m = re.search(pattern, stem_lower)
            if m:
                # Prioritas: posisi paling awal, lalu frasa terpanjang (-len(kko))
                matches.append((m.start(), -len(kko), kko, lvl))
        if not matches:
            return None
        matches.sort()
        start, _, kko, lvl = matches[0]
        return start, kko, lvl

    @classmethod
    def verify(cls, raw_output: str, target_level: str) -> Dict[str, Any]:
        """Melakukan audit leksikal deterministik terhadap butir pertanyaan."""
        level = target_level.upper().strip()
        if level not in KKO_REGISTRY:
            raise ValueError(f"Level Bloom tidak valid: {level}")

        spec = KKO_REGISTRY[level]
        allowed_kkos = spec["allowed_verbs"]
        banned_pseudo = spec.get("banned_pseudo", [])

        question_stem = cls.extract_question_text(raw_output)
        stem_lower = question_stem.lower().strip()

        # 1. Cek Anomali Pseudo-HOTS
        for pseudo in banned_pseudo:
            if pseudo in stem_lower:
                reason = (
                    f"Terdeteksi Pseudo-HOTS: Pertanyaan memuat kombinasi frasa '{pseudo}' "
                    f"yang menurunkan esensi analitis/evaluatif menjadi hafalan visual biasa (C1)."
                )
                return {
                    "is_valid": False,
                    "question_stem": question_stem,
                    "matched_kko": None,
                    "detected_level": "C1 (Pseudo)",
                    "error_reason": reason,
                    "feedback_prompt": (
                        f"[REVISI KOGNITIF]: {reason} "
                        f"Fokuskan pertanyaan pada {spec['deskripsi_kognitif']}. "
                        f"Wajib membuka kalimat pertanyaan dengan KKO baku target: {', '.join(allowed_kkos[:3])}."
                    ),
                }

        # 2. Cek kalimat tanya bebas di awal tanpa KKO imperatif
        if INTERROGATIVE_START_RE.match(stem_lower):
            reason = (
                f"Pertanyaan berbentuk kalimat tanya bebas tanpa KKO imperatif pembuka target {level}: "
                f"'{question_stem}'."
            )
            return {
                "is_valid": False,
                "question_stem": question_stem,
                "matched_kko": None,
                "detected_level": "Kalimat Tanya Bebas",
                "error_reason": reason,
                "feedback_prompt": (
                    f"[REVISI KOGNITIF]: {reason} "
                    f"Wajib membuka kalimat pertanyaan dengan KKO baku target {level} ({spec['nama']}): "
                    f"{', '.join(allowed_kkos[:4])}."
                ),
            }

        # 3. Pencocokan KKO terpanjang pada posisi pertama (longest-match first)
        primary = cls._find_primary_kko(stem_lower)
        if primary is not None:
            _, matched_kko, detected_lvl = primary
            if detected_lvl == level:
                return {
                    "is_valid": True,
                    "question_stem": question_stem,
                    "matched_kko": matched_kko,
                    "detected_level": level,
                    "error_reason": "",
                    "feedback_prompt": "",
                }
            reason = (
                f"Penyimpangan Kognitif (Cognitive Drift): Pertanyaan terdeteksi menggunakan KKO '{matched_kko}' "
                f"yang merupakan ciri khas level {detected_lvl} ({KKO_REGISTRY[detected_lvl]['nama']}), "
                f"bukan level target {level} ({spec['nama']})."
            )
            detected_out = detected_lvl
        else:
            reason = (
                f"Kata Kerja Operasional (KKO) baku {level} tidak ditemukan dalam kalimat pertanyaan: '{question_stem}'."
            )
            detected_out = "Tidak Terklasifikasi"

        feedback_prompt = (
            f"[REVISI KOGNITIF]: {reason} "
            f"Wajib membuka kalimat pertanyaan dengan KKO baku target {level} ({spec['nama']}): "
            f"{', '.join(allowed_kkos[:4])}, serta menyesuaikan operasi kognitif ({spec['deskripsi_kognitif']})."
        )
        return {
            "is_valid": False,
            "question_stem": question_stem,
            "matched_kko": None,
            "detected_level": detected_out,
            "error_reason": reason,
            "feedback_prompt": feedback_prompt,
        }
