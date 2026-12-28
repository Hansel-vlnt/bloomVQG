"""Merge LoRA adapter (Stage 2 Jalur A atau Stage 3 Jalur B) ke FP16 secara lokal (32 GB RAM),
konversi ke GGUF F16 (+ mmproj F16 untuk VLM), kuantisasi ke Q4_K_M via llama.cpp,
dan impor ke Ollama 0.34.3 dengan Modelfile resmi yang selaras qwen3 / qwen3-vl.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "models" / "llama_cpp_tools"
CONV_SCRIPT = ROOT / "models" / "llama_cpp_src" / "convert_hf_to_gguf.py"
QUANT_EXE = TOOLS_DIR / "llama-quantize.exe"

TRACK_DEFAULTS = {
    "A": {
        "base_model": "Qwen/Qwen3-4B-Instruct-2507",
        "ollama_name": "qwen3-bloom-a",
    },
    "B": {
        "base_model": "Qwen/Qwen3-VL-4B-Instruct",
        "ollama_name": "qwen3-vl-bloom-b",
    },
}

QWEN3_TEXT_TEMPLATE = '''TEMPLATE """{{- $lastUserIdx := -1 -}}
{{- range $idx, $msg := .Messages -}}
{{- if eq $msg.Role "user" }}{{ $lastUserIdx = $idx }}{{ end -}}
{{- end }}
{{- if or .System .Tools }}<|im_start|>system
{{ if .System }}{{ .System }}

{{ end }}
{{- if .Tools }}# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end -}}
<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}{{ end }}
{{- if .ToolCalls }}
{{- range .ToolCalls }}
<tool_call>
{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
</tool_call>
{{- end }}
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}"""
PARAMETER repeat_penalty 1
PARAMETER stop <|im_start|>
PARAMETER stop <|im_end|>
PARAMETER temperature 0.2
PARAMETER top_k 20
PARAMETER top_p 0.9
'''

QWEN3_VL_TEMPLATE = """TEMPLATE {{ .Prompt }}
RENDERER qwen3-vl-instruct
PARSER qwen3-vl-instruct
PARAMETER temperature 0.2
PARAMETER top_k 20
PARAMETER top_p 0.9
"""


def run_cmd(cmd: list[str]) -> None:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def build_modelfile(track: str, gguf_q4: Path, mmproj_f16: Path | None) -> str:
    if track == "A":
        return f"FROM {gguf_q4.resolve()}\n{QWEN3_TEXT_TEMPLATE}"
    assert mmproj_f16 is not None and mmproj_f16.exists(), "Track B memerlukan mmproj GGUF"
    return f"FROM {gguf_q4.resolve()}\nFROM {mmproj_f16.resolve()}\n{QWEN3_VL_TEMPLATE}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge LoRA FP16 lokal -> GGUF Q4_K_M -> Ollama create.")
    ap.add_argument("--track", choices=["A", "B"], required=True)
    ap.add_argument("--adapter-dir", required=True, help="Direktori LoRA adapter hasil pelatihan Colab.")
    ap.add_argument("--base-model", default="", help="Override HF repo ID atau folder lokal bobot dasar FP16.")
    ap.add_argument("--work-dir", default="", help="Folder kerja sementara (default: models/export_<track>).")
    ap.add_argument("--ollama-name", default="", help="Nama tag model Ollama tujuan.")
    ap.add_argument("--quant", default="Q4_K_M", help="Tipe kuantisasi llama-quantize (default: Q4_K_M).")
    ap.add_argument("--keep-f16", action="store_true", help="Simpan berkas FP16/merged sementara (default: hapus agar hemat disk).")
    ap.add_argument("--skip-ollama-create", action="store_true")
    args = ap.parse_args()

    if not CONV_SCRIPT.exists():
        raise FileNotFoundError(f"convert_hf_to_gguf.py belum ada di {CONV_SCRIPT}")
    if not QUANT_EXE.exists():
        raise FileNotFoundError(f"llama-quantize.exe belum ada di {QUANT_EXE}")

    cfg = TRACK_DEFAULTS[args.track]
    base_id = args.base_model or cfg["base_model"]
    ollama_name = args.ollama_name or cfg["ollama_name"]
    adapter_dir = Path(args.adapter_dir).resolve()
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"adapter_config.json tidak ditemukan di {adapter_dir}")

    work_dir = Path(args.work_dir).resolve() if args.work_dir else (ROOT / "models" / f"export_track_{args.track.lower()}")
    work_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = work_dir / "merged_fp16"
    f16_gguf = work_dir / f"{ollama_name}-f16.gguf"
    q4_gguf = work_dir / f"{ollama_name}-{args.quant}.gguf"
    mmproj_gguf = (work_dir / f"mmproj-{ollama_name}-f16.gguf") if args.track == "B" else None

    print(f"[1/4] Merge LoRA FP16 di CPU: base={base_id} + adapter={adapter_dir}", flush=True)
    if args.track == "A":
        base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
        tok_or_proc = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
    else:
        base_model = AutoModelForImageTextToText.from_pretrained(base_id, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
        tok_or_proc = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)

    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok_or_proc.save_pretrained(str(merged_dir))
    del merged, base_model
    gc.collect()

    print(f"[2/4] Konversi Safetensors FP16 -> GGUF F16 via llama.cpp", flush=True)
    run_cmd([sys.executable, str(CONV_SCRIPT), str(merged_dir), "--outtype", "f16", "--outfile", str(f16_gguf)])
    if args.track == "B" and mmproj_gguf is not None:
        run_cmd([sys.executable, str(CONV_SCRIPT), str(merged_dir), "--mmproj", "--outtype", "f16", "--outfile", str(mmproj_gguf)])

    print(f"[3/4] Kuantisasi {args.quant} via llama-quantize.exe", flush=True)
    run_cmd([str(QUANT_EXE), str(f16_gguf), str(q4_gguf), args.quant])

    modelfile_path = work_dir / "Modelfile"
    modelfile_path.write_text(build_modelfile(args.track, q4_gguf, mmproj_gguf), encoding="utf-8")
    print(f"[Modelfile] ditulis ke {modelfile_path}", flush=True)

    if not args.skip_ollama_create:
        print(f"[4/4] Impor ke Ollama: {ollama_name}", flush=True)
        run_cmd(["ollama", "create", ollama_name, "-f", str(modelfile_path)])
        # Smoke test cepat via Ollama API (jika server berjalan)
        try:
            req = urllib.request.Request(
                "http://localhost:11434/api/generate",
                data=json.dumps({"model": ollama_name, "prompt": "Sebutkan 1 planet di tata surya.", "stream": False, "options": {"num_predict": 24, "temperature": 0.2}}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                out = json.loads(resp.read().decode("utf-8")).get("response", "").strip()
            print(f"[Smoke OK] {ollama_name} -> {out[:120]}", flush=True)
        except Exception as exc:
            print(f"[Smoke skipped] Ollama API tidak merespons ({exc}); jalankan 'ollama serve' untuk uji inferensi.", flush=True)

    if not args.keep_f16:
        shutil.rmtree(merged_dir, ignore_errors=True)
        f16_gguf.unlink(missing_ok=True)
        print("[Cleanup] Berkas FP16 sementara dihapus; GGUF akhir & Modelfile tetap tersimpan.", flush=True)

    print(f"SELESAI: {q4_gguf} ({q4_gguf.stat().st_size / 1024**2:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
