"""Pipeline Modular CV-LLM Terpadu (Jalur A).
Mengintegrasikan deteksi objek, ekstraksi OCR, Fact Fusion ke JSON, dan penalaran LLM lokal.
"""

import os
import time
from typing import Dict, Any, Optional
from PIL import Image

from .object_detector import DiagramObjectDetector
from .ocr_extractor import DiagramOCRExtractor
from .fact_fusion import FactFusionEngine
from .text_llm_generator import ModularTextLLMGenerator


class ModularCVLLMPipeline:
    """Orkestrator utama untuk Jalur A: Pipeline Modular Computer Vision - LLM."""

    def __init__(
        self,
        llm_model: str = "minicpm-v:latest",
        ollama_url: str = "http://localhost:11434"
    ):
        self.detector = DiagramObjectDetector()
        self.ocr = DiagramOCRExtractor()
        self.fusion = FactFusionEngine()
        self.llm = ModularTextLLMGenerator(model_name=llm_model, base_url=ollama_url)

    def extract_facts(self, image_path: str, domain: str = "Sains/Matematika") -> Dict[str, Any]:
        """Menjalankan ekstraksi visual ganda dan fusi fakta JSON."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File tidak ditemukan: {image_path}")

        # Dapatkan resolusi citra
        with Image.open(image_path) as img:
            w, h = img.size

        # 1. Deteksi Objek & Kontur
        objects = self.detector.detect_entities(image_path)

        # 2. Ekstraksi Teks OCR
        texts = self.ocr.extract_texts(image_path)

        # 3. Fusi Fakta
        fused_json = self.fusion.fuse(w, h, objects, texts, domain=domain)
        fact_prompt_text = self.fusion.to_prompt_context(fused_json)

        return {
            "fused_json": fused_json,
            "fact_prompt_text": fact_prompt_text,
            "raw_objects": objects,
            "raw_texts": texts
        }

    def generate_question(
        self,
        image_path: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/Matematika",
        use_closed_loop: bool = True,
        max_iterations: int = 3,
        temperature: float = 0.2
    ) -> Dict[str, Any]:
        """Membangkitkan butir soal evaluasi melalui Jalur A (Modular)."""
        start_time = time.time()

        # Ekstraksi dan fusi fakta visual
        fact_data = self.extract_facts(image_path, domain=subject_domain)
        fact_context = fact_data["fact_prompt_text"]

        # Penalaran LLM Lokal (Open-Loop atau Closed-Loop)
        llm_result = self.llm.generate_question(
            fact_context=fact_context,
            bloom_level=bloom_level,
            subject_domain=subject_domain,
            use_closed_loop=use_closed_loop,
            max_iterations=max_iterations,
            temperature=temperature
        )

        total_latency = time.time() - start_time
        llm_result["pipeline"] = "Jalur A (Modular CV-LLM)"
        llm_result["image_path"] = image_path
        llm_result["total_pipeline_latency_seconds"] = round(total_latency, 3)
        llm_result["fused_facts"] = fact_data["fused_json"]

        return llm_result
