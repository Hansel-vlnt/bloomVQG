"""Modul Pengukuran Kepatuhan Kognitif Taksonomi Bloom dan Reliabilitas Antarpakar.
Menghitung CR_KKO percobaan pertama (sebelum revisi), CR_KKO akhir (sesudah revisi),
distribusi konvergensi closed-loop, serta kesepakatan mentah dan Cohen's Kappa (Pers. 2.4).
"""

from typing import List, Dict, Any, Sequence
from src.cognitive_control.lexical_verifier import LexicalVerifier


def evaluate_batch_compliance(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Menghitung metrik kepatuhan KKO iterasi 1, akhir, dan distribusi konvergensi."""
    total_samples = len(results)
    if total_samples == 0:
        return {
            "cr_kko_iter1_percent": 0.0,
            "cr_kko_percent": 0.0,
            "total_samples": 0,
            "valid_iter1_samples": 0,
            "valid_samples": 0,
            "fallback_count": 0,
        }

    valid_iter1_count = 0
    valid_count = 0
    level_stats: Dict[str, Dict[str, int]] = {
        f"C{i}": {"total": 0, "valid_iter1": 0, "valid": 0} for i in range(1, 6)
    }
    iteration_counts = {1: 0, 2: 0, 3: 0, "fallback": 0}

    for item in results:
        target_lvl = (item.get("bloom_level") or item.get("target_level", "C1")).upper()
        history = item.get("history") or []

        stem = item.get("question_stem") or item.get("output_text", "")
        verification = LexicalVerifier.verify(stem, target_lvl)
        is_valid = verification["is_valid"]

        if history and "is_valid" in history[0]:
            is_valid_iter1 = bool(history[0]["is_valid"])
        else:
            is_valid_iter1 = is_valid

        if is_valid_iter1:
            valid_iter1_count += 1
        if is_valid:
            valid_count += 1

        if target_lvl in level_stats:
            level_stats[target_lvl]["total"] += 1
            if is_valid_iter1:
                level_stats[target_lvl]["valid_iter1"] += 1
            if is_valid:
                level_stats[target_lvl]["valid"] += 1

        total_iter = item.get("total_iterations", 1)
        status = item.get("status", "CONVERGED_SUCCESS")
        if status == "FALLBACK_MAX_ITERATIONS":
            iteration_counts["fallback"] += 1
        elif total_iter in iteration_counts:
            iteration_counts[total_iter] += 1

    overall_cr_iter1 = round((valid_iter1_count / total_samples) * 100, 2)
    overall_cr = round((valid_count / total_samples) * 100, 2)

    level_breakdown = {}
    for lvl, st in level_stats.items():
        tot = st["total"]
        level_breakdown[lvl] = {
            "total": tot,
            "valid_iter1": st["valid_iter1"],
            "valid": st["valid"],
            "cr_iter1_percent": round((st["valid_iter1"] / tot * 100), 2) if tot > 0 else 0.0,
            "cr_percent": round((st["valid"] / tot * 100), 2) if tot > 0 else 0.0,
        }

    return {
        "cr_kko_iter1_percent": overall_cr_iter1,
        "cr_kko_percent": overall_cr,
        "total_samples": total_samples,
        "valid_iter1_samples": valid_iter1_count,
        "valid_samples": valid_count,
        "fallback_count": iteration_counts["fallback"],
        "level_breakdown": level_breakdown,
        "convergence_distribution": iteration_counts,
    }


def compute_cohens_kappa(
    ratings_a: Sequence[int],
    ratings_b: Sequence[int],
    pass_threshold: int = 4,
) -> Dict[str, float]:
    """Menghitung persentase kesepakatan mentah dan Cohen's Kappa biner (Layak >= 4 vs Belum Layak <= 3)."""
    if len(ratings_a) != len(ratings_b) or len(ratings_a) == 0:
        raise ValueError("Kedua daftar penilaian harus sama panjang dan tidak kosong.")
    n = len(ratings_a)
    bin_a = [1 if r >= pass_threshold else 0 for r in ratings_a]
    bin_b = [1 if r >= pass_threshold else 0 for r in ratings_b]

    agree = sum(1 for a, b in zip(bin_a, bin_b) if a == b)
    p_o = agree / n
    p_a1 = sum(bin_a) / n
    p_b1 = sum(bin_b) / n
    p_e = (p_a1 * p_b1) + ((1 - p_a1) * (1 - p_b1))
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 1e-12 else 1.0

    return {
        "raw_agreement_percent": round(p_o * 100, 2),
        "p_o": round(p_o, 4),
        "p_e": round(p_e, 4),
        "cohens_kappa": round(kappa, 4),
        "layak_a_percent": round(p_a1 * 100, 2),
        "layak_b_percent": round(p_b1 * 100, 2),
    }
