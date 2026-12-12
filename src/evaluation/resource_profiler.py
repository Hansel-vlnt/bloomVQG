"""Modul Resource Profiler: Pemantau Latensi Inferensi, Throughput Token, dan Konsumsi Memori (RAM & VRAM).
"""

import time
import psutil
import torch
from typing import Dict, Any, Callable


class ResourceProfiler:
    """Pemantau penggunaan sumber daya perangkat lokal (Edge-AI profiling)."""

    @staticmethod
    def get_system_ram_mb() -> float:
        """Mengambil penggunaan memori RAM proses saat ini (dalam Megabyte)."""
        process = psutil.Process()
        return round(process.memory_info().rss / (1024 * 1024), 2)

    @staticmethod
    def get_gpu_vram_mb() -> float:
        """Mengambil alokasi memori VRAM GPU yang terpakai (dalam Megabyte)."""
        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated() / (1024 * 1024), 2)
        return 0.0

    @classmethod
    def profile_execution(cls, func: Callable, *args, **kwargs) -> Dict[str, Any]:
        """Mengeksekusi fungsi sambil mencatat waktu latensi dan delta memori."""
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        ram_before = cls.get_system_ram_mb()
        vram_before = cls.get_gpu_vram_mb()
        
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        duration = time.perf_counter() - start_time

        ram_after = cls.get_system_ram_mb()
        vram_after = cls.get_gpu_vram_mb()

        peak_vram = 0.0
        if torch.cuda.is_available():
            peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

        return {
            "result": result,
            "duration_seconds": round(duration, 3),
            "ram_before_mb": ram_before,
            "ram_after_mb": ram_after,
            "vram_before_mb": vram_before,
            "vram_after_mb": vram_after,
            "peak_vram_mb": peak_vram
        }
