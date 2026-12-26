# ✂️ Cricut SVG Layer Studio

A local Python web application built with **Streamlit** that converts raster images (`PNG`, `JPG`, `WEBP`) into clean, physically-scaled, multi-layered **SVG** files optimized for vinyl cutting in **Cricut Design Space**.

## Features

- **Smart Pre-Processing (`core/preprocess.py`)**
  - Preserves existing alpha transparency (`cv2.IMREAD_UNCHANGED`) and prevents edge-bleed halos.
  - Optional 2× bicubic upscaling for images under 1200 px on the longest side.
  - Edge-preserving `cv2.bilateralFilter` denoising to flatten JPEG noise and gradients.
  - Optional **Auto-remove solid background** based on dominant corner color and configurable tolerance.
  - K-Means color quantization (`2–12` flat colors) run exclusively on opaque pixels, followed by a 3×3 categorical mode filter to eliminate 1–2 px anti-aliasing speckles.
- **Spline Vectorization (`core/vectorize.py`)**
  - Wraps `vtracer` in color spline mode with **Stacked (Vinyl Layering)** and **Cutout (No Overlap)** modes plus full advanced settings.
- **Cricut Post-Processing (`core/cricut_optimizer.py`)**
  - Sets real-world physical `width` / `height` in `mm` with an accurate `viewBox` so Cricut Design Space imports artwork at the exact target width (`cm`).
  - **Confetti Killer**: computes exact path bounding boxes via `svgpathtools` and filters out tiny un-weedable shapes whose width and height are both below your real-world `mm` threshold.
  - **Layer Grouping & Compound Path Merging**: groups surviving paths into `<g id="Group_#HEX">` and optionally merges each color into a single compound `<path id="Layer_#HEX">` with clean fills (`stroke="none"`) so Cricut cuts each color together without manual **Attach**.
- **Interactive Studio UI (`app.py`)**
  - Live metrics bar (Total Layers, Total Paths, Confetti Paths Removed, Output Dimensions).
  - **Overview** tab comparing Original, Preprocessed Flat Colors, and Final SVG Preview side-by-side.
  - **Layer Inspector** grid with color swatches, path counts, isolated layer previews, and instant include/exclude checkboxes powered by `st.cache_data`.

## Project Structure

```text
cricut-svg-layer-studio/
├── app.py                    # Streamlit UI and state management
├── requirements.txt          # Python dependencies
├── README.md                 # Setup and usage instructions
└── core/
    ├── __init__.py
    ├── preprocess.py         # Upscaling, denoising, alpha/bg handling, K-Means
    ├── vectorize.py          # vtracer wrapper
    └── cricut_optimizer.py   # Physical scale, confetti killer, layer merging
```

## Setup & Run

```bash
# 1. Create and activate a virtual environment (optional, recommended)
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.
