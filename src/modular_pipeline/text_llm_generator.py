"""Generator Teks LLM untuk Jalur A (Modular Pipeline CV-LLM).
Menerima fakta visual JSON terverifikasi dari modul Fact Fusion dan merumuskan soal berbasis Taksonomi Bloom.
"""

import os
import time
import json
import urllib.request
import urllib.error
from typing import Dict, Any, Optional

from src.cognitive_control.kko_registry import KKO_REGISTRY, get_bloom_spec
from src.cognitive_control.closed_loop_engine import ClosedLoopEngine


class ModularTextLLMGenerator:
    """Pemanggil LLM lokal (Jalur A) yang mendasarkan penalaran pada fakta simbolik terverifikasi."""

    def __init__(
        self,
        model_name: str = "qwen3:4b-instruct",
        base_url: str = "http://localhost:11434",
        top_p: float = 0.9,
        seed: int = 42,
        num_predict: int = 512,
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.top_p = top_p
        self.seed = seed
        self.num_predict = num_predict
        self.generate_endpoint = f"{self.base_url}/api/generate"

    def build_modular_prompt(
        self,
        bloom_level: str,
        fact_context: str,
        subject_domain: str = "Sains/Matematika",
        feedback_critique: Optional[str] = None
    ) -> str:
        """Menyusun prompt teks terstruktur berdasarkan fakta JSON diagram."""
        level = bloom_level.upper().strip()
        spec = get_bloom_spec(level)
        # Lampiran 4 C3: untuk Biologi/Kimia non-numerik, utamakan 'tentukan'/'terapkan' tanpa memaksa 'hitunglah'
        if level == "C3" and any(tag in (subject_domain or "").lower() for tag in ("biologi", "kimia")):
            verbs = ["tentukan", "terapkan", "gunakan", "hitunglah"]
        else:
            verbs = spec["allowed_verbs"][:4]
        primary_kko = verbs[0].capitalize()
        kko_samples = ", ".join([f"'{k}'" for k in verbs])

        prompt_lines = [
            f"Anda adalah seorang pakar penyusun instrumen evaluasi pembelajaran materi {subject_domain} tingkat sekolah menengah.",
            "Tugas Anda adalah merumuskan SATU butir pertanyaan asesmen berbahasa Indonesia baku BERDASARKAN FAKTA VISUAL TERVERIFIKASI berikut.",
            "",
            fact_context,
            "",
            f"=== TARGET TINGKAT KOGNITIF: {level} - {spec['nama']} ({spec['ranah']}) ===",
            f"Definisi Kognitif: {spec['deskripsi_kognitif']}",
            f"INSTRUKSI WAJIB: Kalimat pertanyaan HARUS DIAWALI persis dengan kata '{primary_kko}' atau salah satu dari: {kko_samples}.",
            "",
            "=== BATASAN KETAT ===",
            "- Rumuskan soal HANYA dari entitas dan fakta yang terdaftar di atas. Jangan mengarang objek, penanda ('nomor 1'/'panah'), atau angka nilai yang tidak tertera di atas!",
            "- Gunakan bahasa soal IPA/Matematika sekolah Indonesia (SMP/SMA) yang lugas, singkat, dan komunikatif; hindari diksi kaku/non-sains seperti 'keabsahan', 'validitas', 'argumen kritis', atau 'konfigurasi'.",
            "- Istilah teknis detektor (seperti 'bingkai_diagram', 'kurva/bangun_kompleks', 'bangun_poligon/komponen_diagram', 'wilayah_berwarna', 'bidang_diagram_utama', 'persegi_panjang', atau angka koordinat bbox) hanyalah penanda kotak wilayah; JANGAN salin istilah teknis tersebut ke soal siswa dan jangan menganggap setiap diagram sebagai bangun geometri jika label teks menunjukkan topik lain (mis. genetika, grafik, tabel, atau skema proses).",
        ]

        if level == "C1":
            prompt_lines.append(
                "- Fokus C1: tanyakan langsung pengenalan atau penyebutan nama bagian/label nyata yang terdaftar di atas."
            )
        elif level == "C2":
            prompt_lines.append(
                "- Fokus C2: tanyakan fungsi bagian, arti simbol, tren grafik, atau fenomena sains berdasarkan fakta di atas."
            )
        elif level == "C3":
            prompt_lines.append(
                "- Fokus C3: jika terdapat angka besaran, terapkan rumus pada data tersebut; jika tanpa angka, tanyakan penerapan rumus/konsep secara simbolik atau kualitatif tanpa mengarang angka."
            )
        elif level == "C4":
            prompt_lines.append(
                f"- Fokus C4 (DILARANG Pseudo-HOTS): jangan gunakan '{primary_kko}' hanya untuk menanyakan nama objek (C1). "
                "Tuntut perbandingan dua elemen/kondisi nyata atau hubungan sebab-akibat jika salah satu komponen berubah."
            )
        elif level == "C5":
            prompt_lines.append(
                f"- Fokus C5 (Gaya Soal Sains Indonesia, DILARANG Pseudo-HOTS): jangan gunakan '{primary_kko}' hanya untuk menanyakan nama objek (C1). "
                "Soal C5 WAJIB utuh/mandiri (self-contained): tuliskan ISI klaim, dugaan siswa, rancangan alat, atau kesimpulan spesifik yang harus dinilai langsung di dalam kalimat soal "
                "(pola: 'Evaluasilah apakah [isi dugaan/klaim spesifik dari fakta di atas] sudah benar/tepat berdasarkan gambar!'). "
                "DILARANG menulis frasa kosong seperti 'pernyataan tentang ... tersebut' tanpa menuliskan isi klaimnya, dan jangan memakai kata 'keabsahan'."
            )

        if feedback_critique:
            prompt_lines.extend([
                "",
                "=== PERINGATAN REVISI (UMPAN BALIK PUTARAN SEBELUMNYA) ===",
                feedback_critique,
                f"Perbaiki butir pertanyaan Anda sekarang! WAJIB awali dengan '{primary_kko}'!",
            ])

        prompt_lines.extend([
            "",
            "=== FORMAT KELUARAN WAJIB ===",
            f"Pertanyaan:\n{primary_kko} [lanjutkan kalimat pertanyaan Anda di sini]\n\nKunci Jawaban Singkat:\n[Tuliskan poin jawaban benar di sini]"
        ])

        return "\n".join(prompt_lines)

    def generate_single_pass(
        self,
        fact_context: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/Matematika",
        feedback_critique: Optional[str] = None,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """Inferensi teks single forward-pass LLM lokal."""
        prompt = self.build_modular_prompt(
            bloom_level=bloom_level,
            fact_context=fact_context,
            subject_domain=subject_domain,
            feedback_critique=feedback_critique
        )

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": self.top_p,
                "seed": self.seed,
                "num_predict": self.num_predict,
            }
        }

        req = urllib.request.Request(
            self.generate_endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )

        start_time = time.time()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise ConnectionError(f"Gagal menghubungi Ollama di {self.base_url}: {e}")

        latency = time.time() - start_time
        response_text = result.get("response", "").strip()

        eval_count = result.get("eval_count", 0)
        eval_duration_ns = result.get("eval_duration", 0)
        tokens_per_second = round((eval_count / (eval_duration_ns / 1e9)), 2) if eval_duration_ns > 0 else 0.0

        return {
            "model": self.model_name,
            "bloom_level": bloom_level.upper(),
            "subject_domain": subject_domain,
            "output_text": response_text,
            "latency_seconds": round(latency, 3),
            "tokens_per_second": tokens_per_second,
            "total_tokens": eval_count
        }

    def generate_question(
        self,
        fact_context: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/Matematika",
        use_closed_loop: bool = True,
        max_iterations: int = 3,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """Membangkitkan butir soal berbasis fakta JSON dengan dukungan Closed-Loop Control."""
        if not use_closed_loop:
            res = self.generate_single_pass(
                fact_context=fact_context,
                bloom_level=bloom_level,
                subject_domain=subject_domain,
                temperature=temperature
            )
            res["mode"] = "open_loop"
            res["iterations"] = 1
            return res

        # Mode Closed-Loop
        closed_loop = ClosedLoopEngine(max_iterations=max_iterations)

        def generator_fn(feedback: Optional[str]) -> str:
            step_res = self.generate_single_pass(
                fact_context=fact_context,
                bloom_level=bloom_level,
                subject_domain=subject_domain,
                feedback_critique=feedback,
                temperature=temperature
            )
            return step_res["output_text"]

        cl_result = closed_loop.execute_closed_loop(
            generate_fn=generator_fn,
            target_level=bloom_level,
            subject_domain=subject_domain
        )

        cl_result["model"] = self.model_name
        cl_result["subject_domain"] = subject_domain
        cl_result["mode"] = "closed_loop"
        return cl_result
