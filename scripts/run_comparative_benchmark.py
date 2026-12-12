"""Script Eksekusi Benchmark Komparatif: Jalur A (Modular CV-LLM) vs Jalur B (End-to-End VLM).
Menjalankan pengujian berjenjang C1-C5 dengan kontrol kognitif Taksonomi Bloom pada stimulus diagram.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Pastikan encoding console Windows mendukung UTF-8
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.modular_pipeline.modular_pipeline import ModularCVLLMPipeline
from src.vlm_pipeline.ollama_vlm import OllamaVLMEngine
from src.evaluation.nlp_metrics import compute_distinct
from src.evaluation.compliance_metrics import evaluate_batch_compliance


def load_config(config_path: str = "config.yaml") -> dict:
    candidate = Path(config_path)
    if not candidate.exists():
        candidate = ROOT_DIR / config_path
    if candidate.exists():
        with open(candidate, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def run_benchmark(
    image_path: str,
    subject_domain: str = "Matematika/Geometri",
    levels: list = None,
    output_dir: str = "outputs"
):
    if levels is None:
        levels = ["C1", "C2", "C3", "C4", "C5"]

    if not os.path.exists(image_path):
        print(f"[Error] File gambar tidak ditemukan: {image_path}")
        return

    os.makedirs(output_dir, exist_ok=True)
    cfg = load_config()

    print("=" * 75)
    print("[START] MEMULAI BENCHMARK KOMPARATIF: BLOOM-VQG")
    print(f"Citra Uji : {image_path}")
    print(f"Domain    : {subject_domain}")
    print(f"Level Uji : {', '.join(levels)}")
    print("=" * 75)

    # Inisialisasi Model
    print("\n[Inisialisasi Model Pipeline]")
    print("--> Memuat Jalur A: Modular CV-LLM Pipeline (OpenCV + EasyOCR + Fact Fusion + Ollama)...")
    pipeline_a = ModularCVLLMPipeline(
        llm_model=cfg.get("path_a_modular", {}).get("text_llm_model", "minicpm-v:latest")
    )

    print("--> Memuat Jalur B: End-to-End VLM Pipeline (Ollama VLM + Cog-CoT)...")
    pipeline_b = OllamaVLMEngine(
        model_name=cfg.get("path_b_vlm", {}).get("vlm_model", "minicpm-v:latest")
    )

    results_a = []
    results_b = []

    print("\n" + "-" * 75)
    print("1. EKSEKUSI JALUR A (MODULAR CV-LLM PIPELINE)")
    print("-" * 75)

    for lvl in levels:
        print(f"\n[Jalur A] Menjalankan Level {lvl} (Closed-Loop N=3)...")
        res_a = pipeline_a.generate_question(
            image_path=image_path,
            bloom_level=lvl,
            subject_domain=subject_domain,
            use_closed_loop=True,
            max_iterations=3
        )
        print(f"  Status       : {res_a['status']} (Iterasi: {res_a['total_iterations']})")
        print(f"  KKO Terdeteksi: {res_a['matched_kko']}")
        print(f"  Latensi Total: {res_a.get('total_pipeline_latency_seconds', 0)} detik")
        print(f"  Pertanyaan   : {res_a['question_stem']}")
        results_a.append(res_a)

    print("\n" + "-" * 75)
    print("2. EKSEKUSI JALUR B (END-TO-END VLM PIPELINE)")
    print("-" * 75)

    for lvl in levels:
        print(f"\n[Jalur B] Menjalankan Level {lvl} (Closed-Loop N=3)...")
        res_b = pipeline_b.generate_question(
            image_path=image_path,
            bloom_level=lvl,
            subject_domain=subject_domain,
            use_closed_loop=True,
            max_iterations=3
        )
        print(f"  Status       : {res_b['status']} (Iterasi: {res_b['total_iterations']})")
        print(f"  KKO Terdeteksi: {res_b['matched_kko']}")
        print(f"  Latensi Total: {res_b.get('total_duration_seconds', 0)} detik")
        print(f"  Pertanyaan   : {res_b['question_stem']}")
        results_b.append(res_b)

    # Evaluasi Agregat
    comp_a = evaluate_batch_compliance(results_a)
    comp_b = evaluate_batch_compliance(results_b)

    texts_a = [r["question_stem"] for r in results_a]
    texts_b = [r["question_stem"] for r in results_b]

    dist_a = compute_distinct(texts_a)
    dist_b = compute_distinct(texts_b)

    summary_report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_path": image_path,
        "subject_domain": subject_domain,
        "levels_tested": levels,
        "summary": {
            "jalur_a_modular": {
                "cr_kko_percent": comp_a["cr_kko_percent"],
                "distinct_1": dist_a["distinct_1"],
                "distinct_2": dist_a["distinct_2"],
                "mean_latency_seconds": round(sum(r.get("total_pipeline_latency_seconds", 0) for r in results_a) / len(results_a), 2)
            },
            "jalur_b_vlm": {
                "cr_kko_percent": comp_b["cr_kko_percent"],
                "distinct_1": dist_b["distinct_1"],
                "distinct_2": dist_b["distinct_2"],
                "mean_latency_seconds": round(sum(r.get("total_duration_seconds", 0) for r in results_b) / len(results_b), 2)
            }
        },
        "details_jalur_a": results_a,
        "details_jalur_b": results_b
    }

    out_file = os.path.join(output_dir, "comparative_benchmark_results.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("[REKAP] HASIL KOMPARASI AKHIR")
    print("=" * 75)
    print(f"{'Metrik':<30} | {'Jalur A (Modular)':<18} | {'Jalur B (Local VLM)':<18}")
    print("-" * 75)
    print(f"{'Kepatuhan KKO (CR_KKO)':<30} | {comp_a['cr_kko_percent']:>16}% | {comp_b['cr_kko_percent']:>16}%")
    print(f"{'Keragaman Unigram (Distinct-1)':<30} | {dist_a['distinct_1']:>17} | {dist_b['distinct_1']:>17}")
    print(f"{'Keragaman Bigram (Distinct-2)':<30} | {dist_a['distinct_2']:>17} | {dist_b['distinct_2']:>17}")
    print(f"{'Rerata Latensi Total':<30} | {summary_report['summary']['jalur_a_modular']['mean_latency_seconds']:>15}s | {summary_report['summary']['jalur_b_vlm']['mean_latency_seconds']:>15}s")
    print("=" * 75)
    print(f"\n[Selesai] Laporan detail tersimpan di: {out_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan Benchmark Komparatif Bloom-VQG")
    parser.add_argument("--image", default="data/sample_test/geometri_segitiga.png", help="Path ke citra diagram materi ajar")
    parser.add_argument("--domain", default="Matematika/Geometri", help="Ranah materi ajar")
    parser.add_argument("--levels", default="C1,C2,C3,C4,C5", help="Daftar level Taksonomi Bloom dipisah koma")
    args = parser.parse_args()

    levels_list = [l.strip().upper() for l in args.levels.split(",") if l.strip()]
    run_benchmark(image_path=args.image, subject_domain=args.domain, levels=levels_list)
