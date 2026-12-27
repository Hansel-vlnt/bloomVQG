"""Harness Pengujian Komparatif 8 Skenario (Proposal Bab III Subbab 3.3.7 & 3.3.8).

Menjalankan evaluasi luring atas 160 kasus uji terkunci (32 gambar BSE x C1-C5) untuk:
  - Jalur A dasar / terlatih x (open_loop, closed_loop maks. 3x)
  - Jalur B dasar / terlatih x (open_loop, closed_loop maks. 3x)
dengan 1x warm-up (terpisah sebagai cold start), 3x ulangan kondisi warm (seed=42),
pencatatan latensi subtahap Jalur A, puncak VRAM via NVML/nvidia-smi, ROUGE-L,
BERTScore (LazarusNLP/NusaBERT-large), Distinct-1/2, CR_KKO iter1 vs akhir,
serta ekspor 40 soal tertutup (blind review) bagi dua guru MIPA.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any, Dict, List
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.lexical_verifier import LexicalVerifier
from src.evaluation.compliance_metrics import evaluate_batch_compliance
from src.evaluation.nlp_metrics import (
    DEFAULT_BERTSCORE_MODEL,
    compute_bertscore,
    compute_distinct,
    compute_rouge_l,
)
from src.evaluation.resource_profiler import ResourceProfiler
from src.modular_pipeline.modular_pipeline import ModularCVLLMPipeline
from src.vlm_pipeline.ollama_vlm import OllamaVLMEngine


def load_config(config_path: str = "config.yaml") -> dict:
    p = Path(config_path)
    if not p.exists():
        p = ROOT_DIR / config_path
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def build_scenarios(
    model_a_base: str,
    model_a_tuned: str | None,
    model_b_base: str,
    model_b_tuned: str | None,
) -> List[Dict[str, Any]]:
    specs = [
        {"name": "A_base_open", "path": "A", "model": model_a_base, "closed_loop": False},
        {"name": "A_base_closed", "path": "A", "model": model_a_base, "closed_loop": True},
        {"name": "B_base_open", "path": "B", "model": model_b_base, "closed_loop": False},
        {"name": "B_base_closed", "path": "B", "model": model_b_base, "closed_loop": True},
    ]
    if model_a_tuned:
        specs.extend([
            {"name": "A_tuned_open", "path": "A", "model": model_a_tuned, "closed_loop": False},
            {"name": "A_tuned_closed", "path": "A", "model": model_a_tuned, "closed_loop": True},
        ])
    if model_b_tuned:
        # Stage 3 QLoRA dilatih jujur tanpa CoT sintetis (use_cog_cot=False); selaraskan prompt inferensi B_tuned
        specs.extend([
            {"name": "B_tuned_open", "path": "B", "model": model_b_tuned, "closed_loop": False, "use_cog_cot": False},
            {"name": "B_tuned_closed", "path": "B", "model": model_b_tuned, "closed_loop": True, "use_cog_cot": False},
        ])
    return specs


def verify_models_available(ollama_url: str, needed_models: List[str]) -> None:
    """Fail closed jika tag model yang diminta belum tersedia di Ollama (tanpa fallback diam-diam)."""
    helper = OllamaVLMEngine(base_url=ollama_url)
    available = set(helper.list_local_models())
    missing = [m for m in sorted(set(needed_models)) if m not in available]
    if missing:
        raise RuntimeError(
            f"Model Ollama berikut belum tersedia: {missing}. Tersedia: {sorted(available)}. "
            "Pastikan server Ollama aktif dan model sudah dimuat (ollama create / pull)."
        )


def run_scenario(
    spec: Dict[str, Any],
    cases: List[Dict[str, Any]],
    cfg: dict,
    repeats: int,
    skip_bertscore: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    ollama_url = cfg.get("runtime", {}).get("ollama_base_url", "http://localhost:11434")
    cfg_a = cfg.get("path_a_modular", {})
    cfg_b = cfg.get("path_b_vlm", {})
    max_iter = int(cfg.get("cognitive_control", {}).get("max_iterations", 3))
    bs_model = cfg.get("evaluation", {}).get("bertscore_model", DEFAULT_BERTSCORE_MODEL)

    if spec["path"] == "A":
        engine = ModularCVLLMPipeline(
            llm_model=spec["model"],
            ollama_url=ollama_url,
            yolo_model_path=cfg_a.get("yolo_weights", "models/yolo_circuit_nano.pt"),
            yolo_conf_threshold=float(cfg_a.get("yolo_conf_threshold", 0.50)),
            ocr_conf_threshold=float(cfg_a.get("ocr_conf_threshold", 0.45)),
            top_p=float(cfg_a.get("top_p", 0.9)),
            seed=int(cfg_a.get("seed", 42)),
            num_predict=int(cfg_a.get("num_predict", 512)),
        )
        temp = float(cfg_a.get("temperature", 0.2))
    else:
        use_cog_cot = (
            bool(cfg_b.get("use_cog_cot", True))
            if spec.get("use_cog_cot") is None
            else bool(spec["use_cog_cot"])
        )
        engine = OllamaVLMEngine(
            model_name=spec["model"],
            base_url=ollama_url,
            top_p=float(cfg_b.get("top_p", 0.9)),
            seed=int(cfg_b.get("seed", 42)),
            num_predict=int(cfg_b.get("num_predict", 512)),
            use_cog_cot=use_cog_cot,
        )
        temp = float(cfg_b.get("temperature", 0.2))

    # Lepas model Ollama dari skenario sebelumnya agar cold-start & puncak VRAM murni milik skenario ini
    unloaded = ResourceProfiler.unload_ollama_models(ollama_url)
    if unloaded:
        print(f"[{spec['name']}] unloaded previous Ollama models: {unloaded}", flush=True)

    # 1x warm-up (dicatat terpisah sebagai cold start, tidak masuk rata-rata warm)
    first = cases[0]
    first_img = str(ROOT_DIR / first["image_path"])
    warm_prof = ResourceProfiler.profile_execution(
        engine.generate_question,
        image_path=first_img,
        bloom_level=first["bloom_level"],
        subject_domain=first["subject"],
        use_closed_loop=False,
        max_iterations=1,
        temperature=temp,
    )
    cold_start_s = warm_prof["duration_seconds"]
    print(f"[{spec['name']}] cold_start={cold_start_s:.2f}s | peak_vram_warmup={warm_prof['peak_vram_mb']:.1f} MB", flush=True)

    case_results: List[Dict[str, Any]] = []
    warm_latencies: List[float] = []
    peak_vrams: List[float] = []

    for idx, case in enumerate(cases, 1):
        img_abs = str(ROOT_DIR / case["image_path"])
        run_latencies = []
        last_res = None
        max_vram_case = 0.0
        for rep in range(repeats):
            prof = ResourceProfiler.profile_execution(
                engine.generate_question,
                image_path=img_abs,
                bloom_level=case["bloom_level"],
                subject_domain=case["subject"],
                use_closed_loop=spec["closed_loop"],
                max_iterations=max_iter,
                temperature=temp,
            )
            run_latencies.append(prof["duration_seconds"])
            max_vram_case = max(max_vram_case, prof["peak_vram_mb"])
            last_res = prof["result"]

        raw_out = last_res.get("final_output") or last_res.get("output_text", "")
        ver = LexicalVerifier.verify(raw_out, case["bloom_level"])
        stem = last_res.get("question_stem") or ver["question_stem"]
        rouge = compute_rouge_l(stem, case["question"])

        entry = {
            "id": case["id"],
            "sample_id": case["sample_id"],
            "subject": case["subject"],
            "bloom_level": case["bloom_level"],
            "reference_question": case["question"],
            "reference_answer": case["answer"],
            "question_stem": stem,
            "final_output": raw_out,
            "matched_kko": ver["matched_kko"],
            "is_valid_final": ver["is_valid"],
            "total_iterations": last_res.get("total_iterations", last_res.get("iterations", 1)),
            "status": last_res.get("status", "CONVERGED_SUCCESS" if ver["is_valid"] else "OPEN_LOOP_FAIL"),
            "history": last_res.get("history", [{"iteration": 1, "is_valid": ver["is_valid"]}]),
            "rouge_l_f1": rouge["rouge_l_f1"],
            "warm_latencies_s": run_latencies,
            "mean_warm_latency_s": round(statistics.mean(run_latencies), 3),
            "peak_vram_mb": round(max_vram_case, 2),
        }
        if "substage_latencies" in last_res:
            entry["substage_latencies"] = last_res["substage_latencies"]
        case_results.append(entry)
        warm_latencies.append(entry["mean_warm_latency_s"])
        peak_vrams.append(entry["peak_vram_mb"])

        if idx % 10 == 0 or idx == len(cases):
            print(f"  [{spec['name']}] {idx}/{len(cases)} | avg_warm={statistics.mean(warm_latencies):.2f}s | max_vram={max(peak_vrams):.1f} MB", flush=True)

    comp = evaluate_batch_compliance(case_results)
    stems = [r["question_stem"] for r in case_results]
    refs = [r["reference_question"] for r in case_results]
    dist = compute_distinct(stems)
    mean_rouge = round(statistics.mean(r["rouge_l_f1"] for r in case_results), 4)
    bs = (
        {"bertscore_f1": None, "model_type": bs_model, "skipped": True}
        if skip_bertscore
        else compute_bertscore(stems, refs, model_type=bs_model)
    )

    summary = {
        "scenario": spec["name"],
        "path": spec["path"],
        "model": spec["model"],
        "closed_loop": spec["closed_loop"],
        **({"use_cog_cot": use_cog_cot} if spec["path"] == "B" else {}),
        "n_cases": len(cases),
        "repeats": repeats,
        "cold_start_seconds": cold_start_s,
        "mean_warm_latency_seconds": round(statistics.mean(warm_latencies), 3),
        "peak_vram_mb": round(max(peak_vrams), 2),
        "rouge_l_f1": mean_rouge,
        "bertscore": bs,
        "distinct_1": dist["distinct_1"],
        "distinct_2": dist["distinct_2"],
        "cr_kko_iter1_percent": comp["cr_kko_iter1_percent"],
        "cr_kko_final_percent": comp["cr_kko_percent"],
        "fallback_count": comp["fallback_count"],
        "compliance_detail": comp,
    }

    (out_dir / f"{spec['name']}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in case_results) + "\n", encoding="utf-8"
    )
    return summary


def export_blind_review(
    out_dir: Path,
    blind_sample_ids: List[str],
    seed: int = 42,
) -> None:
    """Ekspor 40 soal tertutup (20 Jalur A terlatih closed + 20 Jalur B terlatih closed) bagi 2 guru MIPA."""
    pa = out_dir / "A_tuned_closed.jsonl"
    pb = out_dir / "B_tuned_closed.jsonl"
    if not (pa.exists() and pb.exists()):
        print("[Blind Export] Lewati: A_tuned_closed.jsonl atau B_tuned_closed.jsonl belum tersedia.")
        return
    rows = []
    for tag, fp in [("A_tuned_closed", pa), ("B_tuned_closed", pb)]:
        for ln in open(fp, encoding="utf-8"):
            r = json.loads(ln)
            if r["sample_id"] in blind_sample_ids:
                rows.append((tag, r))
    rng = random.Random(seed)
    rng.shuffle(rows)
    key = []
    with open(out_dir / "blind_review_40.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["blind_id", "sample_id", "subject", "bloom_level", "generated_output", "skor_gambar_1_5", "skor_bloom_1_5", "skor_konsep_1_5", "skor_bahasa_1_5", "catatan"])
        for i, (tag, r) in enumerate(rows, 1):
            bid = f"BR_{i:02d}"
            w.writerow([bid, r["sample_id"], r["subject"], r["bloom_level"], r["final_output"], "", "", "", "", ""])
            key.append({"blind_id": bid, "source_scenario": tag, "case_id": r["id"]})
    (out_dir / "blind_review_key.json").write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"[Blind Export] Tersimpan {len(rows)} butir -> {out_dir / 'blind_review_40.csv'}")


def main() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Benchmark Komparatif 8 Skenario Bloom-VQG (Proposal 3.3.7).")
    parser.add_argument("--reference", default="data/test_locked/test_reference_160.jsonl")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--out-dir", default="outputs/benchmark_8_scenarios")
    parser.add_argument("--model-a-base", default=None)
    parser.add_argument("--model-a-tuned", default=None, help="Nama model Ollama Jalur A hasil QLoRA.")
    parser.add_argument("--model-b-base", default=None)
    parser.add_argument("--model-b-tuned", default=None, help="Nama model Ollama Jalur B hasil QLoRA.")
    parser.add_argument("--scenarios", nargs="*", help="Filter nama skenario tertentu.")
    parser.add_argument("--limit", type=int, default=0, help="Batasi N kasus pertama untuk smoke-test (0 = semua 160).")
    parser.add_argument("--repeats", type=int, default=None, help="Override jumlah ulangan warm (default config: 3).")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--blind-ids", default="BIO_01,FIS_01,KIM_01,MAT_01")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ollama_url = cfg.get("runtime", {}).get("ollama_base_url", "http://localhost:11434")
    m_a_base = args.model_a_base or cfg.get("path_a_modular", {}).get("text_llm_model", "qwen3:4b-instruct")
    m_b_base = args.model_b_base or cfg.get("path_b_vlm", {}).get("vlm_model", "qwen3-vl:4b-instruct")
    repeats = args.repeats or int(cfg.get("evaluation", {}).get("warm_repeats", 3))

    scenarios = build_scenarios(m_a_base, args.model_a_tuned, m_b_base, args.model_b_tuned)
    if args.scenarios:
        scenarios = [s for s in scenarios if s["name"] in args.scenarios]
    if not scenarios:
        raise ValueError("Tidak ada skenario terpilih.")

    verify_models_available(ollama_url, [s["model"] for s in scenarios])

    with open(ROOT_DIR / args.reference, encoding="utf-8") as fh:
        cases = [json.loads(ln) for ln in fh]
    if args.limit > 0:
        cases = cases[: args.limit]

    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for spec in scenarios:
        summaries.append(run_scenario(spec, cases, cfg, repeats, args.skip_bertscore, out_dir))

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "reference_file": args.reference,
        "cases_per_scenario": len(cases),
        "repeats": repeats,
        "summaries": summaries,
    }
    (out_dir / "summary_8_scenarios.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    blind_ids = [x.strip() for x in args.blind_ids.split(",") if x.strip()]
    export_blind_review(out_dir, blind_ids)
    print("\nSelesai. Ringkasan tersimpan di:", out_dir / "summary_8_scenarios.json")


if __name__ == "__main__":
    main()
