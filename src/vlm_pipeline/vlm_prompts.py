"""Module prompt templates untuk kontrol kognitif Taksonomi Bloom (C1-C5) pada VLM.
Mengintegrasikan Cognitive Chain-of-Thought (Cog-CoT), KKO whitelisting, dan injeksi umpan balik korektif (Closed-Loop).
"""

from typing import Optional
from src.cognitive_control.kko_registry import KKO_REGISTRY, get_bloom_spec


def build_vlm_prompt(
    bloom_level: str,
    subject_domain: str = "Sains/Matematika",
    feedback_critique: Optional[str] = None,
    use_cog_cot: bool = True
) -> str:
    """Membangun instruksi prompt multimodal terstruktur untuk VLM lokal.
    
    Args:
        bloom_level: Tingkat Taksonomi Bloom (C1, C2, C3, C4, C5)
        subject_domain: Ranah materi ajar (misal: "Sains/IPA" atau "Matematika/Geometri")
        feedback_critique: Teks umpan balik galat saat regenerasi adaptif (Closed-Loop)
        use_cog_cot: Boolean apakah menggunakan Cognitive Chain-of-Thought buffer
    """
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
        f"Anda adalah seorang pakar penyusun instrumen evaluasi pembelajaran materi {subject_domain} tingkat sekolah menengah (SMP/SMA).",
        f"Tugas Anda adalah merumuskan SATU butir pertanyaan asesmen berkualitas tinggi berbahasa Indonesia baku berdasarkan citra diagram/gambar yang diberikan.",
        "",
        f"=== TARGET TINGKAT KOGNITIF: {level} - {spec['nama']} ({spec['ranah']}) ===",
        f"Definisi Operasional: {spec['deskripsi_kognitif']}",
        f"INSTRUKSI WAJIB: Kalimat pertanyaan HARUS DIAWALI persis dengan kata '{primary_kko}' atau salah satu dari: {kko_samples}.",
        "",
        "=== BATASAN KETAT (NEGATIVE CONSTRAINTS) ===",
        "- Pertanyaan HARUS berakar kuat pada konten visual gambar (wajib bergantung pada gambar, jangan menanyakan teori lepas yang bisa dijawab tanpa melihat gambar).",
        "- Gunakan bahasa soal IPA/Matematika sekolah Indonesia (SMP/SMA) yang lugas, singkat, dan komunikatif; hindari diksi kaku/non-sains seperti 'keabsahan', 'validitas', 'argumen kritis', atau 'konfigurasi'.",
        "- Rujuk HANYA objek, label, huruf, atau angka yang benar-benar tampak pada gambar. Jangan menyebut 'panah', 'nomor 1', atau 'huruf A' bila tidak tertera di gambar, dan jangan mengarang angka nilai pada kunci jawaban jika gambar tidak mencantumkan angka.",
    ]

    if level == "C1":
        prompt_lines.append(
            "- Fokus C1: tanyakan langsung nama bagian, organel, besaran, atau label yang tampak jelas di gambar (tanpa perhitungan, sebab-akibat, atau evaluasi)."
        )
    elif level == "C2":
        prompt_lines.append(
            "- Fokus C2: tanyakan fungsi bagian, arti simbol, tren grafik, atau sebab terjadinya fenomena sains yang tampak pada gambar."
        )
    elif level == "C3":
        prompt_lines.append(
            "- Fokus C3: jika gambar memuat angka besaran, terapkan rumus dengan data gambar; jika gambar tanpa angka, tanyakan penerapan rumus/konsep secara simbolik atau kualitatif tanpa mengarang angka."
        )
    elif level == "C4":
        prompt_lines.append(
            f"- Fokus C4 (DILARANG Pseudo-HOTS): jangan gunakan '{primary_kko}' hanya untuk menanyakan nama objek (C1). "
            "Tuntut perbandingan dua elemen/kondisi nyata pada gambar atau hubungan sebab-akibat jika salah satu komponen berubah."
        )
    elif level == "C5":
        prompt_lines.append(
            f"- Fokus C5 (Gaya Soal Sains Indonesia, DILARANG Pseudo-HOTS): jangan gunakan '{primary_kko}' hanya untuk menanyakan nama objek (C1). "
            "Soal C5 WAJIB utuh/mandiri (self-contained): tuliskan ISI klaim, dugaan siswa, rancangan alat, atau kesimpulan spesifik yang harus dinilai langsung di dalam kalimat soal "
            "(pola: 'Evaluasilah apakah [isi dugaan/klaim spesifik yang tampak pada gambar] sudah benar/tepat berdasarkan gambar!'). "
            "DILARANG menulis frasa kosong seperti 'pernyataan tentang ... tersebut' tanpa menuliskan isi klaimnya, dan jangan memakai kata 'keabsahan'."
        )

    # Injeksi Feedback Koreksi jika berada pada putaran Closed-Loop
    if feedback_critique:
        prompt_lines.extend([
            "",
            "=== UMPAN BALIK REVISI DARI PUTARAN SEBELUMNYA ===",
            feedback_critique,
            f"Perbaiki butir pertanyaan Anda sekarang! WAJIB awali dengan '{primary_kko}'!",
        ])

    if use_cog_cot:
        prompt_lines.extend([
            "",
            "=== PANDUAN PENALARAN KOGNITIF (Cog-CoT) ===",
            "Lakukan penalaran bertahap sebelum menuliskan soal akhir:",
            "1. Bukti Visual: Amati entitas, label huruf, nilai angka, atau susunan geometri pada gambar.",
            "2. Konsep Domain: Tentukan prinsip IPA atau teorema matematika yang relevan.",
            "3. Operasi Mental: Pastikan proses berpikir siswa tepat sesuai definisi level target.",
            "",
            "=== FORMAT KELUARAN WAJIB ===",
            "Tuliskan keluaran Anda persis dalam format berikut:",
            "[Bukti Visual]: <komponen visual kunci dari gambar>",
            "[Konsep]: <konsep/rumus yang mendasari>",
            f"Pertanyaan: {primary_kko} [lanjutkan kalimat pertanyaan Anda]",
            "Kunci Jawaban Singkat: <jawaban benar dan ringkas>"
        ])
    else:
        prompt_lines.extend([
            "",
            "=== FORMAT KELUARAN ===",
            f"Pertanyaan:\n{primary_kko} [lanjutkan kalimat pertanyaan Anda]\n\nKunci Jawaban Singkat:\n[Tuliskan poin jawaban benar di sini]"
        ])

    return "\n".join(prompt_lines)
