"""Modul Resource Profiler: Pemantau Latensi, RAM Proses, dan Puncak VRAM GPU nyata.
Menggunakan NVML (nvidia-ml-py / pynvml) dengan fallback CLI `nvidia-smi` sehingga
memori VRAM server Ollama eksternal maupun modul CV lokal tercatat utuh (Lampiran 3).
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.request
from typing import Any, Callable, Dict, List

import psutil


def _read_gpu_vram_nvml_or_smi() -> float:
    """Membaca total VRAM GPU terpakai (MB) sistem lewat NVML atau nvidia-smi."""
    try:
        import pynvml  # provided by nvidia-ml-py

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return round(info.used / (1024 * 1024), 2)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            first_line = out.stdout.strip().splitlines()[0].strip()
            return round(float(first_line), 2)
    except Exception:
        pass
    return 0.0


class ResourceProfiler:
    """Pemantau penggunaan sumber daya perangkat lokal (Edge-AI profiling)."""

    @staticmethod
    def get_system_ram_mb() -> float:
        """Mengambil penggunaan memori RAM proses saat ini (MB)."""
        process = psutil.Process()
        return round(process.memory_info().rss / (1024 * 1024), 2)

    @staticmethod
    def get_gpu_vram_mb() -> float:
        """Mengambil total VRAM GPU terpakai (MB) mencakup Ollama & proses lokal."""
        return _read_gpu_vram_nvml_or_smi()

    @staticmethod
    def unload_ollama_models(ollama_url: str = "http://localhost:11434", timeout_s: float = 10.0) -> List[str]:
        """Melepas seluruh model aktif di VRAM Ollama agar ukur cold-start dan puncak VRAM antar-skenario terisolasi."""
        base = ollama_url.rstrip("/")
        unloaded: List[str] = []
        try:
            with urllib.request.urlopen(f"{base}/api/ps", timeout=3) as resp:
                ps = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name") for m in ps.get("models", []) if m.get("name")]
            for name in models:
                req = urllib.request.Request(
                    f"{base}/api/generate",
                    data=json.dumps({"model": name, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=10):
                        pass
                    unloaded.append(name)
                except Exception:
                    pass
            if unloaded:
                deadline = time.perf_counter() + timeout_s
                while time.perf_counter() < deadline:
                    with urllib.request.urlopen(f"{base}/api/ps", timeout=3) as resp:
                        if not json.loads(resp.read().decode("utf-8")).get("models"):
                            break
                    time.sleep(0.25)
        except Exception:
            pass
        return unloaded

    @classmethod
    def profile_execution(
        cls, func: Callable, *args, sample_interval_s: float = 0.25, **kwargs
    ) -> Dict[str, Any]:
        """Mengeksekusi fungsi sambil memantau puncak VRAM GPU (thread sampling) & RAM."""
        ram_before = cls.get_system_ram_mb()
        vram_before = cls.get_gpu_vram_mb()
        samples: List[float] = [vram_before]
        stop_evt = threading.Event()

        def _sampler() -> None:
            while not stop_evt.wait(sample_interval_s):
                samples.append(cls.get_gpu_vram_mb())

        t = threading.Thread(target=_sampler, daemon=True)
        t.start()
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        finally:
            duration = time.perf_counter() - start_time
            stop_evt.set()
            t.join(timeout=1.0)

        ram_after = cls.get_system_ram_mb()
        vram_after = cls.get_gpu_vram_mb()
        samples.append(vram_after)
        peak_vram = max(samples) if samples else 0.0

        return {
            "result": result,
            "duration_seconds": round(duration, 3),
            "ram_before_mb": ram_before,
            "ram_after_mb": ram_after,
            "vram_before_mb": vram_before,
            "vram_after_mb": vram_after,
            "peak_vram_mb": round(peak_vram, 2),
        }
