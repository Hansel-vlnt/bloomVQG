"""Modul Pengukuran Kepatuhan Kognitif Taksonomi Bloom (Compliance Metrics).
Menghitung Compliance Rate KKO (CR_KKO) dan distribusi konvergensi closed-loop.
"""

from typing import List, Dict, Any
from src.cognitive_control.lexical_verifier import LexicalVerifier


def evaluate_batch_compliance(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Menghitung metrik kepatuhan KKO agregat dan per-level Bloom."""
    total_samples = len(results)
    if total_samples == 0:
        return {"cr_kko_percent": 0.0, "total_samples": 0}

    valid_count = 0
    level_stats: Dict[str, Dict[str, int]] = {
        f"C{i}": {"total": 0, "valid": 0} for i in range(1, 6)
    }

    iteration_counts = {1: 0, 2: 0, 3: 0, "fallback": 0}

    for item in results:
        target_lvl = item.get("bloom_level") or item.get("target_level", "C1")
        target_lvl = target_lvl.upper()

        stem = item.get("question_stem") or item.get("output_text", "")
        verification = LexicalVerifier.verify(stem, target_lvl)

        is_valid = verification["is_valid"]
        if is_valid:
            valid_count += 1

        if target_lvl in level_stats:
            level_stats[target_lvl]["total"] += 1
            if is_valid:
                level_stats[target_lvl]["valid"] += 1

        # Cek iterasi closed loop jika ada
        total_iter = item.get("total_iterations", 1)
        status = item.get("status", "CONVERGED_SUCCESS")
        if status == "FALLBACK_MAX_ITERATIONS":
            iteration_counts["fallback"] += 1
        elif total_iter in iteration_counts:
            iteration_counts[total_iter] += 1

    overall_cr = round((valid_count / total_samples) * 100, 2)

    level_breakdown = {}
    for lvl, st in level_stats.items():
        rate = round((st["valid"] / st["total"] * 100), 2) if st["total"] > 0 else 0.0
        level_breakdown[lvl] = {
            "total": st["total"],
            "valid": st["valid"],
            "cr_percent": rate
        }

    return {
        "cr_kko_percent": overall_cr,
        "total_samples": total_samples,
        "valid_samples": valid_count,
        "level_breakdown": level_breakdown,
        "convergence_distribution": iteration_counts
    }
