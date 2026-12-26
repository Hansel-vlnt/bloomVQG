"""Prototipe Aplikasi CLI Python Bloom-VQG (Proposal Bab III Subbab 3.3.6).
Menerima berkas gambar, mata pelajaran, dan jenjang Taksonomi Bloom (C1-C5), lalu
menjalankan Jalur A (Modular CV-LLM) dan/atau Jalur B (VLM Lokal) beserta pemeriksaan KKO.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.evaluation.resource_profiler import ResourceProfiler
from src.modular_pipeline.modular_pipeline import ModularCVLLMPipeline
from src.vlm_pipeline.ollama_vlm import OllamaVLMEngine


def load_config(config_path: str = "config.yaml") -> dict:
    p = Path(config_path)
    if not p.exists():
        p = ROOT_DIR / config_path
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def _print_result(title: str, profiled: dict) -> None:
    res = profiled["result"]
    print(f"\n=== {title} ===")
    print(f"Model        : {res.get('model')}")
    print(f"Mode         : {res.get('mode')} | Iterasi: {res.get('total_iterations', res.get('iterations', 1))} | Status: {res.get('status', 'OPEN_LOOP')}")
    print(f"KKO Cocok    : {res.get('matched_kko')}")
    print(f"Latensi      : {profiled['duration_seconds']:.3f} detik")
    if "substage_latencies" in res:
        sub = res["substage_latencies"]
        print(
            f"Subtahap A   : OCR={sub['ocr_seconds']}s, Detektor({sub['detector_used']})={sub['detector_seconds']}s, "
            f"Fusion={sub['fusion_seconds']}s, LLM={sub['llm_seconds']}s"
        )
    print(f"Puncak VRAM  : {profiled['peak_vram_mb']:.1f} MB ({profiled['peak_vram_mb'] / 1024:.2f} GB)")
    print("-" * 70)
    print(res.get("final_output") or res.get("output_text", ""))
    print("-" * 70)


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Bloom-VQG CLI: Modular CV-LLM (Jalur A) & VLM Lokal (Jalur B).")
    parser.add_argument("--image", required=True, help="Path berkas gambar diagram sains/matematika.")
    parser.add_argument("--subject", required=True, choices=["Biologi", "Fisika", "Kimia", "Matematika"], help="Mata pelajaran.")
    parser.add_argument("--level", required=True, choices=["C1", "C2", "C3", "C4", "C5"], help="Jenjang Taksonomi Bloom.")
    parser.add_argument("--path", default="both", choices=["A", "B", "both"], help="Pilih Jalur A, Jalur B, atau keduanya.")
    parser.add_argument("--mode", default="closed_loop", choices=["closed_loop", "open_loop"], help="Mode kendali KKO.")
    parser.add_argument("--model-a", default=None, help="Override nama model Ollama Jalur A.")
    parser.add_argument("--model-b", default=None, help="Override nama model Ollama Jalur B.")
    parser.add_argument("--config", default="config.yaml", help="Path konfigurasi YAML.")
    parser.add_argument("--json-out", default=None, help="Opsional: simpan keluaran JSON ke berkas.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg_a = cfg.get("path_a_modular", {})
    cfg_b = cfg.get("path_b_vlm", {})
    cfg_cc = cfg.get("cognitive_control", {})
    ollama_url = cfg.get("runtime", {}).get("ollama_base_url", "http://localhost:11434")
    use_cl = args.mode == "closed_loop"
    max_iter = int(cfg_cc.get("max_iterations", 3))
    out_records = {}

    if args.path in ("A", "both"):
        pipe_a = ModularCVLLMPipeline(
            llm_model=args.model_a or cfg_a.get("text_llm_model", "qwen3:4b-instruct"),
            ollama_url=ollama_url,
            yolo_model_path=cfg_a.get("yolo_weights", "models/yolo_circuit_nano.pt"),
            yolo_conf_threshold=float(cfg_a.get("yolo_conf_threshold", 0.50)),
            ocr_conf_threshold=float(cfg_a.get("ocr_conf_threshold", 0.45)),
            top_p=float(cfg_a.get("top_p", 0.9)),
            seed=int(cfg_a.get("seed", 42)),
            num_predict=int(cfg_a.get("num_predict", 512)),
        )
        prof_a = ResourceProfiler.profile_execution(
            pipe_a.generate_question,
            image_path=args.image,
            bloom_level=args.level,
            subject_domain=args.subject,
            use_closed_loop=use_cl,
            max_iterations=max_iter,
            temperature=float(cfg_a.get("temperature", 0.2)),
        )
        _print_result("JALUR A: MODULAR CV-LLM", prof_a)
        out_records["jalur_a"] = prof_a

    if args.path in ("B", "both"):
        if args.path == "both":
            ResourceProfiler.unload_ollama_models(ollama_url)
        pipe_b = OllamaVLMEngine(
            model_name=args.model_b or cfg_b.get("vlm_model", "qwen3-vl:4b-instruct"),
            base_url=ollama_url,
            top_p=float(cfg_b.get("top_p", 0.9)),
            seed=int(cfg_b.get("seed", 42)),
            num_predict=int(cfg_b.get("num_predict", 512)),
            use_cog_cot=bool(cfg_b.get("use_cog_cot", True)),
        )
        prof_b = ResourceProfiler.profile_execution(
            pipe_b.generate_question,
            image_path=args.image,
            bloom_level=args.level,
            subject_domain=args.subject,
            use_closed_loop=use_cl,
            max_iterations=max_iter,
            temperature=float(cfg_b.get("temperature", 0.2)),
        )
        _print_result("JALUR B: VLM LOKAL", prof_b)
        out_records["jalur_b"] = prof_b

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out_records, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nTersimpan ke: {out_p}")


if __name__ == "__main__":
    main()
