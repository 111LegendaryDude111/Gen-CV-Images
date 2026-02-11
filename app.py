from __future__ import annotations

import contextlib
import gc
import io
import sys
import os

import streamlit as st
import torch
from diffusers import FluxPipeline

# Model Configuration
DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-schnell"
SIZE_OPTIONS = [512, 768, 1024, 1280]

def auto_device() -> str:
    """Detect the best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

@st.cache_resource(show_spinner="Loading Flux.1 model (this may take a while)...")
def load_pipeline(model_id: str, device: str) -> FluxPipeline:
    """
    Load the Flux pipeline.
    For GTX 3050 (low VRAM), we use enable_model_cpu_offload().
    """
    # Flux is best in bfloat16 (supported on Ampere+ CUDA and MPS)
    dtype = torch.bfloat16
    
    # Validation for dtype support
    if device == "cuda":
        # Check if bfloat16 is supported (Ampere or newer)
        # GTX 3050 is Ampere, so it supports bf16.
        pass
    elif device == "mps":
        pass # MPS supports bf16
    elif device == "cpu":
        dtype = torch.float32 # CPU usually fails with bf16 on some ops

    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    
    # Memory Optimization for Consumer GPUs (like GTX 3050)
    # enable_model_cpu_offload delegates weight management between CPU RAM and VRAM
    try:
        pipe.enable_model_cpu_offload(device=device)
    except Exception as e:
        print(f"Warning: model_cpu_offload failed ({e}). Falling back to .to({device})")
        pipe.to(device)

    # Optional: Enable VAE slicing/tiling to save more VRAM during decoding
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    
    return pipe

st.set_page_config(
    page_title="Flux.1 Image Generator",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎨 Flux.1 Image Generator")
st.markdown(f"**State-of-the-Art generation** using `{DEFAULT_MODEL_ID}`.")

device_auto = auto_device()

with st.sidebar:
    st.header("⚙️ Settings")

    model_id = st.text_input("Model ID", value=DEFAULT_MODEL_ID)

    device = st.selectbox(
        "Device",
        options=["auto", "cuda", "mps", "cpu"],
        index=0,
    )
    if device == "auto":
        device = device_auto

    st.info(f"Running on: **{device.upper()}**")
    
    if device == "cpu":
        st.warning("⚠️ CPU generation will be extremely slow.")

    with st.expander("Debug Info"):
        st.code(
            f"Python: {sys.version.split()[0]}\n"
            f"PyTorch: {torch.__version__}\n"
            f"Device: {device}\n"
            f"CUDA Available: {torch.cuda.is_available()}\n"
            f"MPS Available: {torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}"
        )
        if st.button("Clear Model Cache", use_container_width=True):
            st.cache_resource.clear()
            gc.collect()
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            st.success("Cache cleared!")
            st.rerun()

    st.markdown("---")

    # Flux Schnell requires fewer steps (1-4 is often enough, but 4-8 is safer for quality)
    num_steps = st.slider(
        "Inference Steps",
        min_value=1,
        max_value=20,
        value=4, 
        step=1,
        help="Flux-Schnell is distilled. 4 steps is usually perfect.",
    )
    
    # Guidance Scale is usually ignored or fixed in Schnell, but sometimes useful.
    # We will hide it or disable it for simplicity unless requested.
    # Flux Schnell doesn't use guidance scale in the traditional sense (guidance_scale=0).
    
    st.subheader("Image Size")
    col_w, col_h = st.columns(2)
    with col_w:
        width = st.selectbox("Width", options=SIZE_OPTIONS, index=2) # Default 1024
    with col_h:
        height = st.selectbox("Height", options=SIZE_OPTIONS, index=2) # Default 1024

    seed = st.number_input("Seed", value=42, step=1)
    
    st.markdown("---")
    generate_button = st.button("🚀 Generate", type="primary", use_container_width=True)

col_prompt, col_result = st.columns([1, 1])

with col_prompt:
    prompt = st.text_area(
        "Prompt",
        value="A futuristic city with flying cars, neon lights, cyberpunk style, hyper-realistic, 8k resolution, cinematic lighting",
        height=200,
    )
    st.markdown("*Note: Flux follows prompts very accurately. Be descriptive!*")

if generate_button and prompt.strip():
    with st.spinner("Initializing & Generating... (First run downloads weights)"):
        try:
            pipe = load_pipeline(model_id, device)
            
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            
            # Flux Schnell execution
            result = pipe(
                prompt=prompt,
                guidance_scale=0.0, # Schnell doesn't use CFG
                num_inference_steps=num_steps,
                width=width,
                height=height,
                generator=generator,
                max_sequence_length=256, # Optimization for speed/memory
            )
            
            image = result.images[0]
            
            with col_result:
                st.success("Generation Complete!")
                st.image(image, use_container_width=True)
                
                # Download button
                buf = io.BytesIO()
                image.save(buf, format="PNG")
                st.download_button(
                    label="💾 Download PNG",
                    data=buf.getvalue(),
                    file_name="flux_generated.png",
                    mime="image/png",
                )
                
        except Exception as e:
            st.error(f"Generation Failed: {e}")
            if "out of memory" in str(e).lower():
                st.warning("⚠️ Out of Memory (OOM). Try closing other apps, reducing image size, or ensuring `enable_model_cpu_offload` is working.")

