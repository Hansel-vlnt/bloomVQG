"""Aplikasi Demonstrasi Komparatif Sidang Skripsi: Bloom-VQG.
Menyajikan perbandingan berdampingan (Side-by-Side) Jalur A (Modular CV-LLM) dan Jalur B (Local VLM)
dengan kontrol kognitif Taksonomi Bloom revisi (C1-C5) dan mekanisme kendali lingkar tertutup (Closed-Loop).
"""

import os
import sys
import time
import json
from pathlib import Path
from PIL import Image
import streamlit as st

# Tambahkan direktori root proyek ke sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.cognitive_control.kko_registry import KKO_REGISTRY
from src.modular_pipeline.modular_pipeline import ModularCVLLMPipeline
from src.vlm_pipeline.ollama_vlm import OllamaVLMEngine

st.set_page_config(
    page_title="Bloom-VQG: Comparative Study Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Header Naskah Skripsi
st.markdown("""
<div style="padding: 1rem 0; border-bottom: 1px solid #e2e8f0; margin-bottom: 1.5rem;">
    <h2 style="margin: 0; font-family: sans-serif; font-weight: 700; color: #0f172a;">
        Bloom-VQG: Sistem Pembangkit Soal Diagram Berbasis Taksonomi Bloom
    </h2>
    <p style="margin: 0.25rem 0 0 0; color: #475569; font-size: 0.95rem;">
        Studi Komparatif Pipeline Modular Computer Vision–LLM dan Local VLM Berbahasa Indonesia | 
        <em>Program Studi S-1 Ilmu Komputer, Universitas Negeri Medan</em>
    </p>
</div>
""", unsafe_allow_html=True)

# Sidebar Pengaturan
with st.sidebar:
    st.header("⚙️ Konfigurasi Pengujian")
    
    # 1. Pemilihan Stimulus Citra
    st.subheader("1. Stimulus Citra Diagram")
    input_source = st.radio(
        "Pilih Sumber Citra:",
        ["Sampel Diagram Bawaan", "Unggah Citra Mandiri"],
        index=0
    )

    sample_dir = ROOT_DIR / "data" / "sample_test"
    sample_files = list(sample_dir.glob("*.png")) if sample_dir.exists() else []

    selected_image_path = None
    if input_source == "Sampel Diagram Bawaan" and sample_files:
        sample_dict = {f.name: str(f) for f in sample_files}
        chosen_name = st.selectbox("Pilih Sampel:", list(sample_dict.keys()), index=0)
        selected_image_path = sample_dict[chosen_name]
    else:
        uploaded_file = st.file_uploader("Unggah berkas PNG/JPG:", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            temp_path = ROOT_DIR / "outputs" / f"temp_{uploaded_file.name}"
            temp_path.parent.mkdir(parents=True, exist_ok=True)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            selected_image_path = str(temp_path)

    # 2. Domain & Taksonomi Bloom
    st.subheader("2. Parameter Kognitif")
    subject_domain = st.selectbox(
        "Domain Materi Ajar:",
        ["Matematika/Geometri", "Sains/IPA Fisika", "Sains/IPA Biologi"]
    )

    bloom_options = list(KKO_REGISTRY.keys())
    chosen_level = st.selectbox(
        "Target Level Taksonomi Bloom:",
        bloom_options,
        index=3, # Default C4
        format_func=lambda x: f"{x} - {KKO_REGISTRY[x]['nama']} ({KKO_REGISTRY[x]['ranah']})"
    )

    spec = KKO_REGISTRY[chosen_level]
    st.info(f"**Target Kognitif:** {spec['deskripsi_kognitif']}\n\n**KKO Baku:** {', '.join(spec['allowed_verbs'][:4])}")

    # 3. Mode Kontrol
    st.subheader("3. Mekanisme Kendali")
    use_closed_loop = st.checkbox("Aktifkan Closed-Loop Control (Reflexion Loop, N≤3)", value=True)
    temperature = st.slider("Sampling Temperature:", 0.0, 1.0, 0.2, 0.05)

# Tampilan Utama
col_left, col_right = st.columns([1, 2])

with col_left:
    st.subheader("🖼️ Stimulus Citra Masukan")
    if selected_image_path and os.path.exists(selected_image_path):
        img_display = Image.open(selected_image_path)
        st.image(img_display, caption=os.path.basename(selected_image_path), use_container_width=True)
        st.caption(f"Resolusi: {img_display.size[0]} x {img_display.size[1]} piksel")
    else:
        st.warning("Silakan pilih atau unggah citra diagram materi ajar.")

with col_right:
    st.subheader("⚖️ Komparasi Hasil Generasi Berdampingan")
    
    run_button = st.button("🚀 Jalankan Pembangkitan Soal Komparatif", type="primary", use_container_width=True)

    if run_button and selected_image_path:
        with st.spinner("Menjalankan inferensi Jalur A dan Jalur B dengan kontrol Taksonomi Bloom..."):
            pipeline_a = ModularCVLLMPipeline()
            pipeline_b = OllamaVLMEngine()

            # Eksekusi Jalur A
            time_start_a = time.time()
            try:
                res_a = pipeline_a.generate_question(
                    image_path=selected_image_path,
                    bloom_level=chosen_level,
                    subject_domain=subject_domain,
                    use_closed_loop=use_closed_loop,
                    temperature=temperature
                )
            except Exception as e:
                res_a = {"status": "ERROR", "final_output": str(e), "total_pipeline_latency_seconds": 0}

            # Eksekusi Jalur B
            try:
                res_b = pipeline_b.generate_question(
                    image_path=selected_image_path,
                    bloom_level=chosen_level,
                    subject_domain=subject_domain,
                    use_closed_loop=use_closed_loop,
                    temperature=temperature
                )
            except Exception as e:
                res_b = {"status": "ERROR", "final_output": str(e), "total_duration_seconds": 0}

        st.success("Inferensi selesai! Hasil komparasi disajikan di bawah ini:")

        col_a, col_b = st.columns(2)

        # Kartu Hasil Jalur A
        with col_a:
            st.markdown("#### 🔵 Jalur A: Pipeline Modular CV–LLM")
            st.caption("Deteksi Objek + OCR + Fact Fusion + Qwen/MiniCPM Text")
            
            status_a = res_a.get("status", "SUCCESS")
            is_valid_a = "SUCCESS" in status_a
            badge_color = "#16a34a" if is_valid_a else "#dc2626"
            
            st.markdown(f"""
            <div style="background-color: #f8fafc; border-left: 4px solid #2563eb; padding: 1rem; border-radius: 4px; margin-bottom: 1rem;">
                <span style="background-color: {badge_color}; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: bold;">
                    {status_a}
                </span>
                <span style="margin-left: 8px; font-size: 0.85rem; color: #64748b;">
                    Iterasi: {res_a.get('total_iterations', 1)} | KKO: <b>{res_a.get('matched_kko', 'N/A')}</b>
                </span>
                <div style="margin-top: 0.75rem; font-size: 0.95rem; font-weight: 600; color: #1e293b;">
                    {res_a.get('question_stem', res_a.get('final_output', ''))}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            with st.expander("📄 Rincian Fakta Visual JSON & Output Mentah"):
                st.json(res_a.get("fused_facts", {}))
                st.text(res_a.get("final_output", ""))

            st.metric("Latensi Jalur A", f"{res_a.get('total_pipeline_latency_seconds', 0)} detik")

        # Kartu Hasil Jalur B
        with col_b:
            st.markdown("#### 🟢 Jalur B: Local End-to-End VLM")
            st.caption("Naive Dynamic ViT + M-RoPE + Cross-Modal Attention")

            status_b = res_b.get("status", "SUCCESS")
            is_valid_b = "SUCCESS" in status_b
            badge_color_b = "#16a34a" if is_valid_b else "#dc2626"

            st.markdown(f"""
            <div style="background-color: #f8fafc; border-left: 4px solid #059669; padding: 1rem; border-radius: 4px; margin-bottom: 1rem;">
                <span style="background-color: {badge_color_b}; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.8rem; font-weight: bold;">
                    {status_b}
                </span>
                <span style="margin-left: 8px; font-size: 0.85rem; color: #64748b;">
                    Iterasi: {res_b.get('total_iterations', 1)} | KKO: <b>{res_b.get('matched_kko', 'N/A')}</b>
                </span>
                <div style="margin-top: 0.75rem; font-size: 0.95rem; font-weight: 600; color: #1e293b;">
                    {res_b.get('question_stem', res_b.get('final_output', ''))}
                </div>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("📄 Penalaran Cog-CoT & Output Mentah"):
                st.text(res_b.get("final_output", ""))

            st.metric("Latensi Jalur B", f"{res_b.get('total_duration_seconds', 0)} detik")
