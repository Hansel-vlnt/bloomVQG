# Bloom-VQG

Comparative study and experimental framework for Indonesian **Visual Question Generation (VQG)** on educational STEM diagrams under **Revised Bloom's Taxonomy (C1–C5)** with closed-loop cognitive verification.

## Architecture Overview

- **Path A — Modular CV–LLM**: Diagram preprocessing, OCR (`RapidOCR`), OpenCV geometry & conditional `YOLO` symbol detection, spatial `FactFusion` JSON serialization, and local text LLM (`Qwen3-4B-Instruct`) generation.
- **Path B — End-to-End Local VLM**: Direct multimodal inference (`Qwen3-VL-4B-Instruct`) with Cognitive Chain-of-Thought (`Cog-CoT`) prompting and dynamic resolution constraints.
- **Closed-Loop Cognitive Control**: Deterministic Indonesian KKO lexical verification, cross-level *pseudo-HOTS* filtering, and corrective regeneration (`N <= 3`).
- **Two-Phase Workflow**:
  1. **Training (Google Colab GPU)**: YOLO symbol fine-tuning, equalized LoRA/QLoRA adaptation (`r=16, alpha=32`), adapter merging, and 4-bit `Q4_K_M` GGUF export.
  2. **Offline Evaluation (Local 8 GB VRAM GPU)**: Head-to-head inference via local Ollama, semantic/lexical metrics (`BLEU`, `ROUGE-L`, `Distinct-1/2`, `CR_KKO`), and VRAM/latency profiling.

## Repository Layout

```text
bloomVQG/
├── config.yaml                  # Pipeline, model, and Bloom KKO config
├── pyproject.toml               # Package metadata & tool configuration
├── requirements.txt             # Local runtime & dashboard dependencies
├── requirements-colab.txt       # Google Colab fine-tuning dependencies
├── notebooks/
│   └── 00_colab_setup_check.ipynb
├── src/
│   ├── cognitive_control/       # KKO registry, lexical verifier, closed-loop engine
│   ├── modular_pipeline/        # Detector, OCR, fact fusion, modular LLM orchestrator
│   ├── vlm_pipeline/            # VLM prompts, Ollama VLM client, HF VLM engine
│   ├── evaluation/              # NLP metrics, KKO compliance, resource profiler
│   └── generate_sample_diagram.py
├── scripts/
│   ├── mini_model_test.py       # Multi-model Ollama hardware & compliance probe
│   └── run_comparative_benchmark.py
├── dashboard/
│   └── app.py                   # Streamlit side-by-side comparison UI
├── tests/                       # Unit tests (unittest / pytest)
├── data/
│   ├── raw_images/              # Raw training/validation/test images (gitignored)
│   ├── processed/               # Cleaned/extracted artifacts (gitignored)
│   └── sample_test/             # Tracked synthetic sample diagrams for smoke tests
├── models/                      # Local weights & LoRA/YOLO checkpoints (gitignored)
└── outputs/                     # Benchmark JSON/CSV logs (gitignored)
```

## Quick Start

### 1. Local Setup (Windows / 8 GB VRAM)

```powershell
# Create/activate environment with uv (recommended)
uv venv .venv --python 3.11
.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uv pip install -e . --no-deps

# Run unit tests
python -m unittest discover -s tests -v
```

Launch the local comparative dashboard (requires Ollama running locally):

```powershell
streamlit run dashboard/app.py
```

### 2. Google Colab Connection via VS Code

1. Open this repository folder in **VS Code** with the **Jupyter** (`ms-toolsai.jupyter`) and **Google Colab** (`Google.colab`) extensions installed.
2. Open [notebooks/00_colab_setup_check.ipynb](notebooks/00_colab_setup_check.ipynb).
3. Click **Select Kernel** -> **Colab** -> sign in with Google -> choose a GPU runtime (e.g., `T4`).
4. Run all cells to verify GPU hardware, optional Google Drive mount, Colab dependencies, and passing unit tests.
