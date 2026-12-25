"""Pipeline Modular CV-LLM Terpadu (Jalur A).
Mengintegrasikan RapidOCR CPU, deteksi OpenCV/YOLO bersyarat Fisika, Fact Fusion (shapely/networkx),
pencatatan latensi subtahap, dan penalaran Qwen3-4B-Instruct lokal sesuai Proposal Bab III.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

from PIL import Image

from .fact_fusion import FactFusionEngine
from .object_detector import DiagramObjectDetector
from .ocr_extractor import DiagramOCRExtractor
from .text_llm_generator import ModularTextLLMGenerator


class ModularCVLLMPipeline:
    """Orkestrator utama untuk Jalur A: Pipeline Modular Computer Vision - LLM."""

    def __init__(
        self,
        llm_model: str = "qwen3:4b-instruct",
        ollama_url: str = "http://localhost:11434",
        yolo_model_path: Optional[str] = "models/yolo_circuit_nano.pt",
        yolo_conf_threshold: float = 0.35,
        ocr_conf_threshold: float = 0.45,
        top_p: float = 0.9,
        seed: int = 42,
        num_predict: int = 512,
    ):
        self.ocr = DiagramOCRExtractor(conf_threshold=ocr_conf_threshold)
        self.detector = DiagramObjectDetector(
            yolo_model_path=yolo_model_path,
            yolo_conf_threshold=yolo_conf_threshold,
        )
        self.fusion = FactFusionEngine(conf_threshold=ocr_conf_threshold)
        self.llm = ModularTextLLMGenerator(
            model_name=llm_model,
            base_url=ollama_url,
            top_p=top_p,
            seed=seed,
            num_predict=num_predict,
        )

    def extract_facts(self, image_path: str, domain: str = "Sains/Matematika") -> Dict[str, Any]:
        """Menjalankan ekstraksi OCR, deteksi objek (dengan text-masking), dan fusi fakta JSON."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File tidak ditemukan: {image_path}")

        with Image.open(image_path) as img:
            w, h = img.size

        # 1. RapidOCR dahulu agar kotak teks bisa dipakai untuk text-masking OpenCV
        t_ocr = time.perf_counter()
        texts = self.ocr.extract_texts(image_path)
        ocr_seconds = time.perf_counter() - t_ocr
        text_boxes = [t["bbox"] for t in texts]

        # 2. Deteksi Objek & Kontur (YOLO bersyarat Fisika -> fallback OpenCV)
        t_det = time.perf_counter()
        objects = self.detector.detect_entities(
            image_path, subject_domain=domain, text_boxes=text_boxes
        )
        detector_seconds = time.perf_counter() - t_det
        detector_used = "yolo" if any(o.get("source") == "yolo" for o in objects) else "opencv"

        # 3. Fusi Fakta Spasial (shapely + networkx + penandaan "unknown")
        t_fus = time.perf_counter()
        fused_json = self.fusion.fuse(w, h, objects, texts, domain=domain)
        fact_prompt_text = self.fusion.to_prompt_context(fused_json)
        fusion_seconds = time.perf_counter() - t_fus

        return {
            "fused_json": fused_json,
            "fact_prompt_text": fact_prompt_text,
            "raw_objects": objects,
            "raw_texts": texts,
            "substage_latencies": {
                "ocr_seconds": round(ocr_seconds, 3),
                "detector_seconds": round(detector_seconds, 3),
                "fusion_seconds": round(fusion_seconds, 3),
                "detector_used": detector_used,
            },
        }

    def generate_question(
        self,
        image_path: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/Matematika",
        use_closed_loop: bool = True,
        max_iterations: int = 3,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """Membangkitkan butir soal evaluasi melalui Jalur A (Modular)."""
        start_time = time.perf_counter()

        fact_data = self.extract_facts(image_path, domain=subject_domain)
        fact_context = fact_data["fact_prompt_text"]

        t_llm = time.perf_counter()
        llm_result = self.llm.generate_question(
            fact_context=fact_context,
            bloom_level=bloom_level,
            subject_domain=subject_domain,
            use_closed_loop=use_closed_loop,
            max_iterations=max_iterations,
            temperature=temperature,
        )
        llm_seconds = time.perf_counter() - t_llm

        total_latency = time.perf_counter() - start_time
        latencies = dict(fact_data["substage_latencies"])
        latencies["llm_seconds"] = round(llm_seconds, 3)

        llm_result["pipeline"] = "Jalur A (Modular CV-LLM)"
        llm_result["image_path"] = image_path
        llm_result["total_pipeline_latency_seconds"] = round(total_latency, 3)
        llm_result["substage_latencies"] = latencies
        llm_result["fused_facts"] = fact_data["fused_json"]
        return llm_result
