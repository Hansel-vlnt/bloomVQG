"""Engine inferensi VLM berbasis Transformers (LEGACY / cadangan non-Ollama).
Untuk eksperimen utama Proposal Bab III (GGUF Q4_K_M lokal), gunakan `OllamaVLMEngine` di `ollama_vlm.py`.
"""

import os
import time
from typing import Dict, Any, Optional
from PIL import Image
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from .vlm_prompts import build_vlm_prompt

class LocalVLMEngine:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None
    ):
        """Inisialisasi model VLM lokal (default: Qwen2-VL-2B-Instruct)."""
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        if torch_dtype is None:
            if self.device == "cuda" and torch.cuda.is_bf16_supported():
                self.torch_dtype = torch.bfloat16
            else:
                self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            self.torch_dtype = torch_dtype

        print(f"[VLM Engine] Memuat model {model_id} pada device: {self.device} ({self.torch_dtype})...")
        
        start_load = time.time()
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=self.torch_dtype,
            device_map="auto" if self.device == "cuda" else None,
            low_cpu_mem_usage=True
        )
        if self.device == "cpu":
            self.model.to("cpu")
            
        self.processor = AutoProcessor.from_pretrained(model_id)
        load_time = time.time() - start_load
        print(f"[VLM Engine] Model berhasil dimuat dalam {load_time:.2f} detik.")

    def generate_question(
        self,
        image_path: str,
        bloom_level: str = "C1",
        subject_domain: str = "Sains/IPA",
        max_new_tokens: int = 256,
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """Membangkitkan butir soal evaluasi berbasis gambar dan tingkat kognitif Bloom."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"File citra tidak ditemukan di: {image_path}")

        prompt_text = build_vlm_prompt(bloom_level, subject_domain)
        
        # Format input pesan multimodal sesuai format Qwen2-VL
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image_path
                    },
                    {
                        "type": "text",
                        "text": prompt_text
                    }
                ]
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to(self.device)

        # Logging awal inferensi dan VRAM
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            vram_start = torch.cuda.memory_allocated() / (1024 ** 2)
        else:
            vram_start = 0.0

        start_time = time.time()
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.9 if temperature > 0.0 else None
            )

        latency = time.time() - start_time
        
        if self.device == "cuda":
            vram_peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            vram_peak = 0.0

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return {
            "image_path": image_path,
            "bloom_level": bloom_level.upper(),
            "subject_domain": subject_domain,
            "output_text": output_text.strip(),
            "latency_seconds": round(latency, 3),
            "vram_peak_mb": round(vram_peak, 2)
        }
