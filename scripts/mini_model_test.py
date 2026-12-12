"""Mini workflow uji komparatif model lokal (Qwen 2.5 vs Qwen 3 vs baseline) secara jujur.
Mengukur VRAM aktual (/api/ps & nvidia-smi), spill CPU, latensi, kepatuhan open-loop vs closed-loop,
kebocoran bahasa/format, dan menyimpan seluruh keluaran mentah tanpa penyaringan.
"""

import argparse
import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from rapidocr_onnxruntime import RapidOCR
from src.cognitive_control.kko_registry import KKO_REGISTRY, get_bloom_spec
from src.cognitive_control.lexical_verifier import LexicalVerifier
from src.evaluation.nlp_metrics import compute_distinct
from src.modular_pipeline.fact_fusion import FactFusionEngine
from src.modular_pipeline.object_detector import DiagramObjectDetector
from src.vlm_pipeline.vlm_prompts import build_vlm_prompt

OLLAMA_URL = "http://127.0.0.1:11434"
LEVELS = ["C1", "C2", "C3", "C4", "C5"]

TEST_CASES = [
    {
        "id": "geometri_segitiga",
        "image_path": "data/sample_test/geometri_segitiga.png",
        "domain": "Matematika/Geometri",
    },
    {
        "id": "sains_fotosintesis",
        "image_path": "data/sample_test/sains_fotosintesis.png",
        "domain": "Biologi/IPA",
    },
]

CROSS_LEVEL_PSEUDO_PATTERNS = {
    "C4": [
        r"\b(?:hitunglah|hitung|berapakah|kalkulasilah)\b",
        r"\b(?:sebutkan\s+nama|apa\s+nama|tunjukkan\s+nama)\b",
    ],
    "C5": [
        r"\b(?:evaluasilah|nilailah|kritiklah)\s*[:\-]?\s*(?:hitung|hitunglah|berapa|berapakah|sebutkan|tulis|tuliskan|jelaskan|apa\s+nama)\b",
        r"\b(?:sebutkan\s+nama|apa\s+nama)\b",
    ],
}

ENGLISH_LEAK_RE = re.compile(
    r"\b(?:the|what|which|calculate|explain|therefore|because|triangle|hypotenuse|photosynthesis|answer|question|is\s+the)\b",
    re.IGNORECASE,
)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
TEMPLATE_LEAK_RE = re.compile(
    r"\[lanjutkan|\[tuliskan|<komponen|<konsep|<jawaban", re.IGNORECASE
)


def http_json(path: str, payload: Optional[dict] = None, timeout: int = 180) -> dict:
    url = f"{OLLAMA_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_nvidia_smi_vram_mb() -> Dict[str, int]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used, total = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"used_mb": used, "total_mb": total}
    except Exception:
        return {"used_mb": -1, "total_mb": -1}


def get_ollama_ps_for_model(model_name: str) -> Dict[str, Any]:
    try:
        data = http_json("/api/ps", timeout=5)
        for m in data.get("models", []):
            if m.get("name") == model_name or m.get("model") == model_name:
                size = m.get("size", 0)
                vram = m.get("size_vram", 0)
                gpu_pct = round((vram / size) * 100.0, 1) if size > 0 else 0.0
                return {
                    "loaded": True,
                    "size_gb": round(size / 1e9, 3),
                    "size_vram_gb": round(vram / 1e9, 3),
                    "ram_spill_gb": round(max(0, size - vram) / 1e9, 3),
                    "gpu_pct": gpu_pct,
                    "context_length": m.get("context_length"),
                }
    except Exception as e:
        return {"loaded": False, "error": str(e)}
    return {"loaded": False}


def unload_model(model_name: str) -> None:
    try:
        http_json("/api/generate", {"model": model_name, "keep_alive": 0}, timeout=15)
        time.sleep(1.0)
    except Exception:
        pass


def normalize_ocr_conservative(text: str) -> str:
    # Hanya perbaiki spasi angka+satuan dan aksara rusak pasti; jangan menebak angka/simbol hilang
    t = text.replace("ı", "i").strip()
    t = re.sub(r"(\d)(cm|mm|m|kg|V|A|W|Hz)\b", r"\1 \2", t)
    t = re.sub(r"\s*=\s*", " = ", t)
    return re.sub(r"\s+", " ", t).strip()


def extract_jalur_a_facts(
    image_path: str, domain: str, ocr_engine: RapidOCR
) -> Dict[str, Any]:
    """Ekstraksi visual nyata menggunakan RapidOCR CPU (2x RGB) + OpenCV kontur."""
    t0 = time.perf_counter()
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    # Upscale 2x bicubic RGB agar teks kecil diagram terbaca RapidOCR
    img2x = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    t_ocr = time.perf_counter()
    ocr_raw, _ = ocr_engine(img2x)
    ocr_s = round(time.perf_counter() - t_ocr, 3)

    texts = []
    if ocr_raw:
        for box, txt, conf in ocr_raw:
            xs = [p[0] / 2.0 for p in box]
            ys = [p[1] / 2.0 for p in box]
            clean = normalize_ocr_conservative(str(txt))
            if clean:
                texts.append(
                    {
                        "bbox": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                        "text": clean,
                        "confidence": round(float(conf), 3),
                    }
                )

    t_geo = time.perf_counter()
    detector = DiagramObjectDetector()
    objects = detector.detect_entities(image_path)
    geo_s = round(time.perf_counter() - t_geo, 3)

    t_fus = time.perf_counter()
    fusion = FactFusionEngine()
    fused = fusion.fuse(w, h, objects, texts, domain=domain)
    prompt_ctx = fusion.to_prompt_context(fused)
    fus_s = round(time.perf_counter() - t_fus, 3)

    return {
        "fused_json": fused,
        "fact_prompt_text": prompt_ctx,
        "ocr_texts": texts,
        "timings_s": {
            "ocr_s": ocr_s,
            "geometry_s": geo_s,
            "fusion_s": fus_s,
            "cv_total_s": round(time.perf_counter() - t0, 3),
        },
    }


def build_jalur_a_prompt(
    bloom_level: str,
    fact_context: str,
    subject_domain: str,
    feedback_critique: Optional[str] = None,
) -> str:
    level = bloom_level.upper().strip()
    spec = get_bloom_spec(level)
    primary_kko = spec["allowed_verbs"][0].capitalize()
    kko_samples = ", ".join([f"'{k}'" for k in spec["allowed_verbs"][:4]])

    lines = [
        f"Anda adalah pakar penyusun instrumen evaluasi pembelajaran materi {subject_domain} tingkat sekolah menengah.",
        "Tugas Anda adalah merumuskan SATU butir pertanyaan asesmen berbahasa Indonesia baku BERDASARKAN FAKTA VISUAL TERVERIFIKASI berikut.",
        "",
        fact_context,
        "",
        f"=== TARGET TINGKAT KOGNITIF: {level} - {spec['nama']} ({spec['ranah']}) ===",
        f"Definisi Kognitif: {spec['deskripsi_kognitif']}",
        f"INSTRUKSI WAJIB: Kalimat pertanyaan HARUS DIAWALI persis dengan kata '{primary_kko}' atau salah satu dari: {kko_samples}.",
        "",
        "=== BATASAN KETAT ===",
        "- Rumuskan soal HANYA dari entitas dan fakta yang terdaftar di atas. Jangan mengarang objek baru.",
        "- Gunakan 100% Bahasa Indonesia baku (dilarang mencampur kalimat bahasa Inggris atau Mandarin).",
    ]
    if level in ("C4", "C5"):
        lines.append(
            f"- DILARANG Pseudo-HOTS: Jangan gabungkan '{primary_kko}' dengan perintah hafalan ('apa nama', 'sebutkan') "
            "atau perintah hitung rutin ('hitunglah'). Tuntut penalaran sebab-akibat, perbandingan, atau evaluasi kritis."
        )
    elif level == "C1":
        lines.append(
            "- Cukup tanyakan pengenalan atau penyebutan nama elemen visual secara langsung."
        )

    if feedback_critique:
        lines.extend(
            [
                "",
                "=== PERINGATAN REVISI (UMPAN BALIK PUTARAN SEBELUMNYA) ===",
                feedback_critique,
                f"Perbaiki butir pertanyaan Anda sekarang! WAJIB awali dengan '{primary_kko}'!",
            ]
        )

    lines.extend(
        [
            "",
            "=== FORMAT KELUARAN WAJIB ===",
            f"Pertanyaan: {primary_kko} [tulis satu kalimat pertanyaan lengkap di sini]",
            "Kunci Jawaban Singkat: [tulis jawaban benar dan ringkas di sini]",
        ]
    )
    return "\n".join(lines)


def extract_answer_key(raw_output: str) -> str:
    if not raw_output:
        return ""
    m = re.search(
        r"(?:\*\*|\#\#)?\s*(?:Kunci Jawaban Singkat|Kunci Jawaban|Jawaban)\s*(?:\*\*)?:\s*(.*)",
        raw_output,
        re.IGNORECASE | re.DOTALL,
    )
    return m.group(1).strip() if m else ""


def strict_audit(raw_output: str, target_level: str) -> Dict[str, Any]:
    """Audit jujur dan ketat: menggabungkan LexicalVerifier + deteksi pseudo-HOTS lintas level + kebocoran bahasa/templat."""
    level = target_level.upper().strip()
    base = LexicalVerifier.verify(raw_output, level)
    stem = base["question_stem"]
    answer = extract_answer_key(raw_output)

    issues: List[str] = []
    if not base["is_valid"]:
        issues.append(base["error_reason"])

    # Cek pseudo-HOTS lintas level yang lolos dari verifier lama
    for pat in CROSS_LEVEL_PSEUDO_PATTERNS.get(level, []):
        if re.search(pat, stem, re.IGNORECASE):
            issues.append(f"Pseudo-HOTS lintas level pada {level}: cocok pola '{pat}'")
            break

    # Cek kebocoran templat atau <think>
    if TEMPLATE_LEAK_RE.search(raw_output):
        issues.append("Kebocoran placeholder templat prompt")
    if "<think>" in raw_output.lower() or "</think>" in raw_output.lower():
        issues.append("Kebocoran tag <think> ke keluaran akhir")

    # Cek kebocoran bahasa asing
    if CJK_RE.search(raw_output):
        issues.append("Kebocoran aksara CJK/Mandarin")
    en_hits = ENGLISH_LEAK_RE.findall(stem + " " + answer)
    if len(en_hits) >= 2:
        issues.append(f"Kebocoran kata Inggris ({', '.join(en_hits[:4])})")

    if not answer or len(answer) < 1:
        issues.append("Kunci Jawaban Singkat kosong atau tidak sesuai format")

    if len(stem) < 15:
        issues.append("Kalimat pertanyaan terlalu pendek/terpotong")

    strict_valid = len(issues) == 0
    feedback = base["feedback_prompt"]
    if not strict_valid and not feedback:
        spec = get_bloom_spec(level)
        feedback = (
            f"[REVISI KETAT]: {'; '.join(issues)}. "
            f"Gunakan 100% Bahasa Indonesia baku, awali dengan '{spec['allowed_verbs'][0].capitalize()}', "
            "hindari pseudo-HOTS, dan sertakan 'Kunci Jawaban Singkat:'."
        )

    return {
        "legacy_valid": base["is_valid"],
        "strict_valid": strict_valid,
        "question_stem": stem,
        "answer_key": answer,
        "matched_kko": base["matched_kko"],
        "detected_level": base["detected_level"],
        "issues": issues,
        "feedback_prompt": feedback,
    }


def call_ollama(
    model_name: str,
    prompt: str,
    image_b64: Optional[str] = None,
    temperature: float = 0.2,
    num_predict: int = 380,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": num_predict,
        },
    }
    if image_b64 is not None:
        payload["images"] = [image_b64]

    t0 = time.perf_counter()
    res = http_json("/api/generate", payload, timeout=240)
    wall_s = round(time.perf_counter() - t0, 3)

    eval_count = res.get("eval_count", 0)
    eval_ns = res.get("eval_duration", 0)
    load_ns = res.get("load_duration", 0)
    tps = round(eval_count / (eval_ns / 1e9), 2) if eval_ns > 0 else 0.0

    return {
        "response": res.get("response", "").strip(),
        "thinking": res.get("thinking", "").strip(),
        "wall_s": wall_s,
        "load_s": round(load_ns / 1e9, 3),
        "eval_tokens": eval_count,
        "tokens_per_s": tps,
    }


def run_single_model_pathway(
    model_name: str,
    pathway: str,
    facts_cache: Dict[str, Dict[str, Any]],
    max_iterations: int = 3,
    num_predict: int = 512,
) -> Dict[str, Any]:
    """Menjalankan uji 2 diagram x 5 level (10 kasus) untuk satu model pada satu jalur."""
    print(f"\n>>> [{pathway}] Model: {model_name}")
    unload_model(model_name)
    vram_before = get_nvidia_smi_vram_mb()

    cases_out = []
    ps_snapshot: Dict[str, Any] = {}
    vram_peak_mb = vram_before.get("used_mb", -1)

    for tc in TEST_CASES:
        tc_id = tc["id"]
        img_path = tc["image_path"]
        domain = tc["domain"]

        img_b64 = None
        if pathway == "Jalur B (VLM)":
            with open(img_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")

        for lvl in LEVELS:
            feedback: Optional[str] = None
            history = []
            final_audit: Dict[str, Any] = {}
            final_raw = ""
            total_gen_s = 0.0

            for it in range(1, max_iterations + 1):
                if pathway == "Jalur A (Text-LLM)":
                    prompt = build_jalur_a_prompt(
                        bloom_level=lvl,
                        fact_context=facts_cache[tc_id]["fact_prompt_text"],
                        subject_domain=domain,
                        feedback_critique=feedback,
                    )
                else:
                    prompt = build_vlm_prompt(
                        bloom_level=lvl,
                        subject_domain=domain,
                        feedback_critique=feedback,
                        use_cog_cot=True,
                    )

                call_res = call_ollama(model_name, prompt, image_b64=img_b64, num_predict=num_predict)
                total_gen_s += call_res["wall_s"]

                # Ambil snapshot VRAM aktual saat model aktif di memori
                if not ps_snapshot or not ps_snapshot.get("loaded"):
                    ps_snapshot = get_ollama_ps_for_model(model_name)
                cur_smi = get_nvidia_smi_vram_mb()
                if cur_smi.get("used_mb", -1) > vram_peak_mb:
                    vram_peak_mb = cur_smi["used_mb"]

                audit = strict_audit(call_res["response"], lvl)
                history.append(
                    {
                        "iteration": it,
                        "wall_s": call_res["wall_s"],
                        "load_s": call_res["load_s"],
                        "eval_tokens": call_res["eval_tokens"],
                        "tokens_per_s": call_res["tokens_per_s"],
                        "raw_response": call_res["response"],
                        "thinking_len": len(call_res["thinking"]),
                        "audit": audit,
                    }
                )
                final_audit = audit
                final_raw = call_res["response"]

                if audit["strict_valid"]:
                    break
                feedback = audit["feedback_prompt"]

            first_pass = history[0]["audit"]
            status_tag = "PASS" if final_audit["strict_valid"] else "FAIL"
            print(
                f"  [{tc_id:18s} | {lvl}] {status_tag} (it={len(history)}, "
                f"1st={'OK' if first_pass['strict_valid'] else 'NO'}, "
                f"{round(total_gen_s,2):5.2f}s, {history[0]['tokens_per_s']:5.1f} tok/s) "
                f"Q: {final_audit['question_stem'][:95]}"
            )
            if final_audit["issues"]:
                print(f"      ISSUES: {final_audit['issues']}")

            cases_out.append(
                {
                    "case_id": tc_id,
                    "domain": domain,
                    "bloom_level": lvl,
                    "first_pass_legacy_valid": first_pass["legacy_valid"],
                    "first_pass_strict_valid": first_pass["strict_valid"],
                    "final_legacy_valid": final_audit["legacy_valid"],
                    "final_strict_valid": final_audit["strict_valid"],
                    "iterations": len(history),
                    "total_llm_s": round(total_gen_s, 3),
                    "first_pass_wall_s": history[0]["wall_s"],
                    "first_pass_load_s": history[0]["load_s"],
                    "first_pass_tps": history[0]["tokens_per_s"],
                    "question_stem": final_audit["question_stem"],
                    "answer_key": final_audit["answer_key"],
                    "final_issues": final_audit["issues"],
                    "final_raw": final_raw,
                    "history": history,
                }
            )

    unload_model(model_name)

    n = len(cases_out)
    warm_latencies = [c["first_pass_wall_s"] for c in cases_out[1:]] if n > 1 else [cases_out[0]["first_pass_wall_s"]]
    warm_tps = [c["first_pass_tps"] for c in cases_out if c["first_pass_tps"] > 0]
    dist = compute_distinct([c["question_stem"] for c in cases_out])

    summary = {
        "model": model_name,
        "pathway": pathway,
        "n_cases": n,
        "open_loop_legacy_cr_pct": round(sum(c["first_pass_legacy_valid"] for c in cases_out) / n * 100, 1),
        "open_loop_strict_cr_pct": round(sum(c["first_pass_strict_valid"] for c in cases_out) / n * 100, 1),
        "closed_loop_legacy_cr_pct": round(sum(c["final_legacy_valid"] for c in cases_out) / n * 100, 1),
        "closed_loop_strict_cr_pct": round(sum(c["final_strict_valid"] for c in cases_out) / n * 100, 1),
        "mean_iterations": round(sum(c["iterations"] for c in cases_out) / n, 2),
        "cold_load_s": cases_out[0]["first_pass_load_s"],
        "mean_warm_pass_s": round(sum(warm_latencies) / len(warm_latencies), 2),
        "mean_closed_loop_s": round(sum(c["total_llm_s"] for c in cases_out) / n, 2),
        "mean_tokens_per_s": round(sum(warm_tps) / len(warm_tps), 1) if warm_tps else 0.0,
        "distinct_1": dist["distinct_1"],
        "distinct_2": dist["distinct_2"],
        "ollama_ps": ps_snapshot,
        "nvidia_smi_before_mb": vram_before.get("used_mb", -1),
        "nvidia_smi_peak_mb": vram_peak_mb,
        "nvidia_smi_total_mb": vram_before.get("total_mb", -1),
    }

    return {"summary": summary, "cases": cases_out}


def main():
    parser = argparse.ArgumentParser(description="Honest mini model benchmark (Qwen 2.5 vs Qwen 3)")
    parser.add_argument(
        "--pairs",
        nargs="+",
        default=[
            "qwen3-4b=qwen3:4b-instruct|qwen3-vl:4b",
            "qwen2.5-7b=qwen2.5:7b|qwen2.5vl:7b",
            "minicpm-v=minicpm-v:latest|minicpm-v:latest",
        ],
        help="Format: label=jalur_a_model|jalur_b_model",
    )
    parser.add_argument("--out", default="outputs/mini_model_test_results.json")
    parser.add_argument("--num-predict", type=int, default=512)
    args = parser.parse_args()

    # Cek model yang terpasang di Ollama
    tags = http_json("/api/tags", timeout=10)
    installed = {m["name"] for m in tags.get("models", [])}
    print(f"Model terpasang di Ollama: {sorted(installed)}")

    # Jalankan ekstraksi visual Jalur A sekali per gambar (identik untuk semua LLM Jalur A)
    print("\n[Ekstraksi Visual Jalur A - RapidOCR CPU 2x RGB + OpenCV]")
    ocr_engine = RapidOCR()
    facts_cache: Dict[str, Dict[str, Any]] = {}
    for tc in TEST_CASES:
        facts = extract_jalur_a_facts(tc["image_path"], tc["domain"], ocr_engine)
        facts_cache[tc["id"]] = facts
        print(f"  {tc['id']}: {facts['timings_s']} | OCR={len(facts['ocr_texts'])} teks")
        for f_line in facts["fused_json"]["explicit_facts"]:
            print(f"    -> {f_line}")

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware_initial": get_nvidia_smi_vram_mb(),
        "jalur_a_extracted_facts": {
            k: {
                "timings_s": v["timings_s"],
                "ocr_texts": v["ocr_texts"],
                "explicit_facts": v["fused_json"]["explicit_facts"],
            }
            for k, v in facts_cache.items()
        },
        "results": {},
    }

    for spec in args.pairs:
        label, models_part = spec.split("=", 1)
        m_a, m_b = models_part.split("|", 1)
        if (m_a != "-" and m_a not in installed) or (m_b != "-" and m_b not in installed):
            print(f"\n[SKIP] {label}: model belum terpasang ({m_a}, {m_b})")
            continue

        res_a = run_single_model_pathway(m_a, "Jalur A (Text-LLM)", facts_cache, num_predict=args.num_predict) if m_a != "-" else None
        res_b = run_single_model_pathway(m_b, "Jalur B (VLM)", facts_cache, num_predict=args.num_predict) if m_b != "-" else None
        report["results"][label] = {}
        if res_a:
            report["results"][label]["jalur_a"] = res_a
        if res_b:
            report["results"][label]["jalur_b"] = res_b

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 115)
    print(
        f"{'Keluarga / Jalur':<34} | {'1st Strict':>10} | {'CL Strict':>9} | {'Iter':>4} | "
        f"{'Warm(s)':>7} | {'tok/s':>6} | {'VRAM(GB)':>8} | {'GPU%':>5}"
    )
    print("-" * 115)
    for label, pair_res in report["results"].items():
        for key in ("jalur_a", "jalur_b"):
            if key not in pair_res:
                continue
            s = pair_res[key]["summary"]
            ps = s.get("ollama_ps", {})
            vram_gb = ps.get("size_vram_gb", -1)
            gpu_pct = ps.get("gpu_pct", -1)
            tag = f"{label} / {key[-1].upper()} ({s['model']})"
            print(
                f"{tag:<34} | {s['open_loop_strict_cr_pct']:>9.1f}% | {s['closed_loop_strict_cr_pct']:>8.1f}% | "
                f"{s['mean_iterations']:>4.2f} | {s['mean_warm_pass_s']:>7.2f} | {s['mean_tokens_per_s']:>6.1f} | "
                f"{vram_gb:>8.2f} | {gpu_pct:>4.1f}%"
            )
    print("=" * 115)
    print(f"Laporan mentah lengkap tersimpan di: {args.out}")


if __name__ == "__main__":
    main()
