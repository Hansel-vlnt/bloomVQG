"""Kamus Resmi Kata Kerja Operasional (KKO) Taksonomi Bloom Revisi (Anderson & Krathwohl).
Diselaraskan persis dengan Proposal Lampiran 4 (kalimat perintah imperatif C1-C5 Bahasa Indonesia).
"""

from typing import Dict, List, Any

KKO_REGISTRY: Dict[str, Dict[str, Any]] = {
    "C1": {
        "nama": "Mengingat (Remembering)",
        "ranah": "LOTS",
        "allowed_verbs": [
            "sebutkan", "identifikasi", "tunjukkan", "daftarkan", "bacalah", "tuliskan"
        ],
        "banned_pseudo": [
            "analisislah apa nama", "evaluasilah apa nama", "jelaskan apa nama"
        ],
        "deskripsi_kognitif": (
            "Mengenali dan memanggil kembali informasi visual mentah, label abjad/angka, "
            "atau nama objek langsung dari diagram tanpa inferensi konseptual."
        ),
        "contoh_stem": "Sebutkan nama bagian organel yang ditunjukkan oleh label huruf A pada diagram sel!"
    },
    "C2": {
        "nama": "Memahami (Understanding)",
        "ranah": "LOTS",
        "allowed_verbs": [
            "jelaskan", "uraikan", "terangkan", "artikan", "rangkumlah", "klasifikasikan"
        ],
        "banned_pseudo": [
            "hitunglah fungsi", "analisislah apa fungsi"
        ],
        "deskripsi_kognitif": (
            "Mengonstruksi makna dan menjelaskan fungsi, alur siklus, atau arti simbolis "
            "dari komponen visual yang ada pada diagram."
        ),
        "contoh_stem": "Jelaskan fungsi kloroplas dalam proses fotosintesis berdasarkan skema tersebut!"
    },
    "C3": {
        "nama": "Menerapkan (Applying)",
        "ranah": "MOTS",
        "allowed_verbs": [
            "hitunglah", "hitung", "tentukan", "kalkulasilah", "terapkan", "pecahkan", "gunakan"
        ],
        "banned_pseudo": [
            "analisislah nilai", "evaluasilah berapa"
        ],
        "deskripsi_kognitif": (
            "Mengekstraksi parameter numerik atau konfigurasi spasial dari diagram "
            "lalu mengeksekusi rumus atau kaidah prosedural matematika/sains."
        ),
        "contoh_stem": "Berdasarkan panjang alas 12 cm dan tinggi 9 cm pada gambar segitiga, hitunglah luasnya!"
    },
    "C4": {
        "nama": "Menganalisis (Analyzing)",
        "ranah": "HOTS",
        "allowed_verbs": [
            "analisislah", "bandingkan", "bedakan", "prediksikan",
            "uraikan hubungan", "selidiki hubungan"
        ],
        "banned_pseudo": [
            "analisislah nama", "analisislah apa nama", "analisislah sebutkan"
        ],
        "deskripsi_kognitif": (
            "Mengurai hubungan sebab-akibat antar-komponen visual, membandingkan dua entitas, "
            "atau memprediksi perubahan sistem jika salah satu komponen diubah/dihilangkan (kontrafaktual)."
        ),
        "contoh_stem": "Analisislah apa yang akan terjadi pada lampu L1 jika sakelar S2 pada rangkaian dibuka!"
    },
    "C5": {
        "nama": "Mengevaluasi (Evaluating)",
        "ranah": "HOTS",
        "allowed_verbs": [
            "evaluasilah", "nilailah", "buktikan", "deteksilah kesalahan",
            "periksalah", "kritiklah", "ujilah keabsahan"
        ],
        "banned_pseudo": [
            "evaluasilah nama", "evaluasilah sebutkan"
        ],
        "deskripsi_kognitif": (
            "Menilai tepat atau kelirunya suatu kesimpulan, rancangan alat/percobaan, "
            "pembacaan grafik, atau langkah pembuktian berdasarkan bukti pada gambar, "
            "disertai alasan sains/matematika yang singkat dan perbaikan bila salah."
        ),
        "contoh_stem": "Evaluasilah apakah rangkaian alat ukur pada gambar sudah tepat untuk mengukur tegangan jepit, lalu jelaskan alasannya!"
    }
}


def get_kko_list(bloom_level: str) -> List[str]:
    """Mendapatkan daftar kata kerja operasional yang diizinkan untuk level tertentu."""
    level = bloom_level.upper().strip()
    if level in KKO_REGISTRY:
        return KKO_REGISTRY[level]["allowed_verbs"]
    return []


def get_bloom_spec(bloom_level: str) -> Dict[str, Any]:
    """Mengambil spesifikasi lengkap level Taksonomi Bloom."""
    level = bloom_level.upper().strip()
    if level not in KKO_REGISTRY:
        raise ValueError(f"Level Bloom tidak valid: {level}. Pilihan: {list(KKO_REGISTRY.keys())}")
    return KKO_REGISTRY[level]
