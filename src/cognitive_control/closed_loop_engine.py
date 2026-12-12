"""Koordinator Pengendali Lingkar Tertutup (Closed-Loop Cognitive Control Engine).
Mengatur siklus iterasi (Generate -> Verify -> Feedback -> Regenerate) maksimal N iterasi (default: 3).
"""

import time
from typing import Dict, Any, Callable, List, Optional
from .lexical_verifier import LexicalVerifier


class ClosedLoopEngine:
    """Mesin kontrol lingkar tertutup dengan mekanisme umpan balik koreksi adaptif."""

    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations
        self.verifier = LexicalVerifier()

    def execute_closed_loop(
        self,
        generate_fn: Callable[[Optional[str]], str],
        target_level: str,
        subject_domain: str = "Sains/Matematika"
    ) -> Dict[str, Any]:
        """Menjalankan siklus kendali lingkar tertutup.
        
        Args:
            generate_fn: Fungsi pemanggil generator (menerima argumen string feedback/error prompt)
            target_level: Str level Bloom target (C1, C2, C3, C4, C5)
            subject_domain: Nama domain materi ajar
            
        Returns:
            Dict hasil inferensi terverifikasi lengkap dengan riwayat iterasi.
        """
        history: List[Dict[str, Any]] = []
        feedback_prompt: Optional[str] = None
        start_total_time = time.time()
        
        last_raw_output = ""
        last_verification: Dict[str, Any] = {}

        for iteration in range(1, self.max_iterations + 1):
            iter_start = time.time()
            
            # 1. Pembangkitan Soal (Aktuasi Model)
            try:
                raw_output = generate_fn(feedback_prompt)
            except Exception as e:
                raw_output = f"[ERROR GENERASI]: {str(e)}"
            
            iter_duration = time.time() - iter_start
            last_raw_output = raw_output

            # 2. Penginderaan & Verifikasi (Sensing & Verification)
            verification = self.verifier.verify(raw_output, target_level)
            last_verification = verification

            history_entry = {
                "iteration": iteration,
                "duration_seconds": round(iter_duration, 3),
                "is_valid": verification["is_valid"],
                "matched_kko": verification["matched_kko"],
                "detected_level": verification["detected_level"],
                "error_reason": verification["error_reason"],
                "question_stem": verification["question_stem"],
                "feedback_sent": feedback_prompt
            }
            history.append(history_entry)

            # 3. Gerbang Keputusan (Decision Gate)
            if verification["is_valid"]:
                total_duration = time.time() - start_total_time
                return {
                    "status": "CONVERGED_SUCCESS",
                    "target_level": target_level,
                    "total_iterations": iteration,
                    "total_duration_seconds": round(total_duration, 3),
                    "final_output": raw_output,
                    "question_stem": verification["question_stem"],
                    "matched_kko": verification["matched_kko"],
                    "history": history
                }

            # Siapkan umpan balik untuk iterasi berikutnya
            feedback_prompt = verification["feedback_prompt"]

        # 4. Fallback jika batas maksimum tercapai tanpa konvergensi sempurna
        total_duration = time.time() - start_total_time
        return {
            "status": "FALLBACK_MAX_ITERATIONS",
            "target_level": target_level,
            "total_iterations": self.max_iterations,
            "total_duration_seconds": round(total_duration, 3),
            "final_output": last_raw_output,
            "question_stem": last_verification.get("question_stem", ""),
            "matched_kko": last_verification.get("matched_kko"),
            "history": history
        }
