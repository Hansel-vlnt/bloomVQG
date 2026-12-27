"""Client inferensi VLM lokal berbasis Ollama API untuk Visual Question Generation (VQG).
Mendukung eksekusi open-loop dan integrasi closed-loop dengan umpan balik kognitif.
"""

import os
import io
import math
import time
import base64
import json
import urllib.request
import urllib.error
from typing import Dict, Any, Optional
from PIL import Image

from .vlm_prompts import build_vlm_prompt
from src.cognitive_control.closed_loop_engine import ClosedLoopEngine


class OllamaVLMEngine:
    # Sesuai Lampiran 3 & notebook Stage 3: batas anggaran piksel dinamis <= 588 token visual (32x32)
    MAX_IMAGE_PIXELS = 588 * 32 * 32

    def __init__(
        self,
        model_name: str = "qwen3-vl:4b-instruct",
        base_url: str = "http://localhost:11434",
        top_p: float = 0.9,
        seed: int = 42,
        num_predict: int = 512,
        use_cog_cot: bool = True,
        max_image_pixels: int = MAX_IMAGE_PIXELS,
    ):
        """Inisialisasi engine Ollama VLM lokal."""
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.top_p = top_p
        self.seed = seed
        self.num_predict = num_predict
        self.use_cog_cot = use_cog_cot
        self.max_image_pixels = max_image_pixels
        self.generate_endpoint = f"{self.base_url}/api/generate"
        self.tags_endpoint = f"{self.base_url}/api/tags"

    def is_service_ready(self) -> bool:
        """Memeriksa apakah service Ollama lokal aktif."""
        try:
            req = urllib.request.Request(self.tags_endpoint)
            with urllib.request.urlopen(req, timeout=3) as resp:
                return resp.status == 200
        except Exception:
            return False

    def list_local_models(self) -> list:
        """Mendapatkan daftar model yang sudah terunduh di Ollama."""
        try:
            req = urllib.request.Request(self.tags_endpoint)
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m["name"] for m in data.get("models", [])]
        except Exception as e:
            print(f"[Ollama Engine] Gagal membaca daftar model: {e}")
            return []

    def _encode_image_to_base64(self, image_path: str) -> str:
        """Membaca citra, menjaga rasio aspek dalam batas piksel dinamis RGB, lalu encode Base64."""
        with Image.open(image_path) as img:
            w, h = img.size
            needs_resize = self.max_image_pixels > 0 and (w * h) > self.max_image_pixels
            needs_rgb = img.mode != "RGB"
            if not needs_resize and not needs_rgb:
                with open(image_path, "rb") as img_file:
                    return base64.b64encode(img_file.read()).decode("utf-8")

            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                rgb = bg
            else:
                rgb = img.convert("RGB")

            if needs_resize:
                scale = math.sqrt(self.max_image_pixels / float(w * h))
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("utf-8")

    def generate_single_pass(
        self,
        image_path: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/IPA",
        feedback_critique: Optional[str] = None,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """Inferensi single forward-pass VLM (satu kali putaran tanpa loop)."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan di: {image_path}")

        prompt_text = build_vlm_prompt(
            bloom_level=bloom_level,
            subject_domain=subject_domain,
            feedback_critique=feedback_critique,
            use_cog_cot=self.use_cog_cot
        )
        image_b64 = self._encode_image_to_base64(image_path)

        payload = {
            "model": self.model_name,
            "prompt": prompt_text,
            "images": [image_b64],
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
            raise ConnectionError(
                f"Gagal menghubungi Ollama di {self.base_url}. Pastikan server berjalan. Error: {e}"
            )
        
        latency = time.time() - start_time
        response_text = result.get("response", "").strip()

        eval_count = result.get("eval_count", 0)
        eval_duration_ns = result.get("eval_duration", 0)
        tokens_per_second = round((eval_count / (eval_duration_ns / 1e9)), 2) if eval_duration_ns > 0 else 0.0

        return {
            "model": self.model_name,
            "image_path": image_path,
            "bloom_level": bloom_level.upper(),
            "subject_domain": subject_domain,
            "output_text": response_text,
            "latency_seconds": round(latency, 3),
            "tokens_per_second": tokens_per_second,
            "total_tokens": eval_count
        }

    def generate_question(
        self,
        image_path: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/IPA",
        use_closed_loop: bool = True,
        max_iterations: int = 3,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """Membangkitkan butir soal evaluasi (dapat menggunakan closed-loop control)."""
        if not use_closed_loop:
            res = self.generate_single_pass(
                image_path=image_path,
                bloom_level=bloom_level,
                subject_domain=subject_domain,
                temperature=temperature
            )
            res["mode"] = "open_loop"
            res["iterations"] = 1
            return res

        # Mode Closed-Loop Control
        closed_loop = ClosedLoopEngine(max_iterations=max_iterations)
        
        def generator_fn(feedback: Optional[str]) -> str:
            step_result = self.generate_single_pass(
                image_path=image_path,
                bloom_level=bloom_level,
                subject_domain=subject_domain,
                feedback_critique=feedback,
                temperature=temperature
            )
            return step_result["output_text"]

        cl_result = closed_loop.execute_closed_loop(
            generate_fn=generator_fn,
            target_level=bloom_level,
            subject_domain=subject_domain
        )

        cl_result["model"] = self.model_name
        cl_result["image_path"] = image_path
        cl_result["subject_domain"] = subject_domain
        cl_result["mode"] = "closed_loop"
        return cl_result
