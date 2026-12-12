"""Modul Verifikasi Leksikal Deterministik Taksonomi Bloom (Layer 1 Verifier).
Memeriksa kehadiran Kata Kerja Operasional (KKO) pada klausul utama dan mendeteksi anomali Pseudo-HOTS.
"""

import re
from typing import Dict, Any, Optional, Tuple
from .kko_registry import KKO_REGISTRY, get_bloom_spec


class LexicalVerifier:
    """Verifikator aturan leksikal untuk memastikan kepatuhan level Taksonomi Bloom."""

    @staticmethod
    def extract_question_text(raw_output: str) -> str:
        """Mengekstrak kalimat pertanyaan dari berbagai format teks luaran LLM/VLM."""
        if not raw_output:
            return ""

        text = raw_output.strip()

        # Pola 1: Format 'Pertanyaan: ...' (mendukung markdown bold **, heading ##, dll)
        q_match = re.search(
            r"(?:\*\*|\#\#)?\s*Pertanyaan\s*(?:\*\*)?:\s*(.*?)(?=\n\s*(?:\*\*|\#\#)?\s*(?:Kunci Jawaban|Jawaban|Penjelasan|Kunci|\[Konsep|\[Bukti|\*\*Bukti)|$)",
            text,
            re.IGNORECASE | re.DOTALL
        )
        if q_match:
            extracted = q_match.group(1).strip()
            # Bersihkan asterisks pembungkus atau newline berulang
            extracted = re.sub(r"^\*+|\*+$", "", extracted).strip()
            # Ambil baris pertama dari blok pertanyaan
            first_q_line = extracted.splitlines()[0].strip() if extracted.splitlines() else extracted
            if first_q_line:
                return first_q_line

        # Pola 2: Format JSON teks bila ada kunci "question_stem" atau "question"
        json_q = re.search(r'"(?:question_stem|question)":\s*"([^"]+)"', text)
        if json_q:
            return json_q.group(1).strip()

        # Pola 3: Ambil baris pertama yang memuat tanda tanya '?' atau baris non-kosong pertama
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            clean_line = re.sub(r"^[\*\-\#\d\.\s]+", "", line).strip()
            if "?" in clean_line or any(clean_line.lower().startswith(v) for v in ["sebutkan", "jelaskan", "hitunglah", "analisislah", "evaluasilah"]):
                return clean_line

        if lines:
            return re.sub(r"^[\*\-\#\d\.\s]+", "", lines[0]).strip()

        return text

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
        stem_lower = question_stem.lower()

        # 1. Cek Anomali Pseudo-HOTS (misal: "Analisislah apa nama organ X")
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
                        f"[REVISI KOGNITIF - GAGAL]: {reason}\n"
                        f"Instruksi Wajib: Jangan menanyakan 'apa nama' atau fakta mentah. "
                        f"Fokuskan pertanyaan murni pada {spec['deskripsi_kognitif']}. "
                        f"Gunakan KKO baku pembuka seperti: {', '.join(allowed_kkos[:3])}."
                    )
                }

        # 2. Cek Keberadaan KKO Target pada Klausul Pertanyaan
        matched_kko = None
        for kko in allowed_kkos:
            pattern = r"(?:\b|^)" + re.escape(kko) + r"(?:\b|$)"
            if re.search(pattern, stem_lower):
                matched_kko = kko
                break

        # 3. Deteksi apakah pertanyaan justru menggunakan KKO level lain (Cognitive Drift)
        detected_other_level = None
        detected_other_kko = None
        for other_lvl, other_spec in KKO_REGISTRY.items():
            if other_lvl == level:
                continue
            for kko in other_spec["allowed_verbs"]:
                pattern = r"(?:\b|^)" + re.escape(kko) + r"(?:\b|$)"
                if re.search(pattern, stem_lower):
                    detected_other_level = other_lvl
                    detected_other_kko = kko
                    break
            if detected_other_level:
                break

        # Evaluasi Hasil
        if matched_kko:
            return {
                "is_valid": True,
                "question_stem": question_stem,
                "matched_kko": matched_kko,
                "detected_level": level,
                "error_reason": "",
                "feedback_prompt": ""
            }
        
        # Kasus Gagal: KKO Target Tidak Ditemukan
        if detected_other_level:
            reason = (
                f"Penyimpangan Kognitif (Cognitive Drift): Pertanyaan terdeteksi menggunakan KKO '{detected_other_kko}' "
                f"yang merupakan ciri khas level {detected_other_level} ({KKO_REGISTRY[detected_other_level]['nama']}), "
                f"bukan level target {level} ({spec['nama']})."
            )
        else:
            reason = (
                f"Kata Kerja Operasional (KKO) baku {level} tidak ditemukan dalam kalimat pertanyaan: '{question_stem}'."
            )

        feedback_prompt = (
            f"[REVISI KOGNITIF - KKO BELUM SESUAI]: {reason}\n"
            f"Ketentuan Wajib Regenerasi Level {level} ({spec['nama']}):\n"
            f"1. Anda WAJIB membuka kalimat pertanyaan persis dengan kata: '{allowed_kkos[0].capitalize()}' "
            f"atau salah satu dari: {', '.join(allowed_kkos[:4])}.\n"
            f"2. Pastikan tugas kognitif siswa adalah {spec['deskripsi_kognitif']}.\n"
            f"Rumuskan ulang satu butir pertanyaan yang benar sekarang!"
        )

        return {
            "is_valid": False,
            "question_stem": question_stem,
            "matched_kko": None,
            "detected_level": detected_other_level or "Tidak Terklasifikasi",
            "error_reason": reason,
            "feedback_prompt": feedback_prompt
        }
