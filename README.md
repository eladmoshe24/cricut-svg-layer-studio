# ✂️ Cricut SVG Layer Studio

A local Python web application built with **Streamlit** that converts raster images (`PNG`, `JPG`, `WEBP`) into crisp, physically-scaled, multi-layered **SVG** files optimized for vinyl cutting in **Cricut Design Space**.

## Features

- **Perceptual Color Cleanup (`core/preprocess.py`)**
  - Preserves existing alpha transparency (`cv2.IMREAD_UNCHANGED`) and prevents edge-bleed halos.
  - Optional 2× bicubic upscaling for images under 1200 px on the longest side.
  - Calibrated edge-preserving `cv2.bilateralFilter` denoising that flattens JPEG artifacts while keeping thin outlines and facial details crisp.
  - Optional **Auto-remove solid background** based on dominant corner color (with border-connected flood fill for dark backgrounds so interior black outlines are never erased).
  - **True-Hue CIELAB K-Means** (`2–24` flat colors) run exclusively on opaque pixels with low-chroma highlight protection and median cluster colors so vivid hues stay faithful, followed by outline-preserving speckle cleanup and seamless small-island absorption (eliminating pixelated camo noise and Confetti Killer pinholes before tracing).
- **Zero-Conflict Cricut Tracing (`core/vectorize.py`)**
  - **Stacked (Vinyl Layering)**: automatically generates a single solid dark base silhouette underneath seamless non-overlapping color layers so thin outlines, eyes, and lettering shine through cleanly with zero tedious weeding and zero Z-order conflicts when merged.
  - **Cutout (No Overlap)**: slices all colors like a puzzle with zero vinyl overlap (ideal for glitter HTV or infusible ink).
- **Cricut Post-Processing (`core/cricut_optimizer.py`)**
  - Tightly fits the SVG `viewBox` to the surviving artwork and sets exact real-world `width` / `height` in `mm` so Cricut Design Space imports artwork at the exact target width (`cm`).
  - **Confetti Killer**: computes exact path bounding boxes via `svgpathtools` and filters out tiny un-weedable shapes whose width and height are both below your real-world `mm` threshold.
  - **Layer Grouping & Compound Path Merging**: groups surviving paths into `<g id="Group_#HEX">` and optionally merges each color into a single compound `<path id="Layer_#HEX" stroke="none">` so Cricut cuts each color together without manual **Attach**.
- **Interactive Studio UI (`app.py`)**
  - Live metrics bar (Total Layers, Total Paths, Confetti Paths Removed, Output Dimensions).
  - **Overview** tab comparing Original, Preprocessed Flat Colors, and Final SVG Preview side-by-side.
  - **Layer Inspector** grid with color swatches, base-layer indicator, path counts, isolated layer previews, and instant include/exclude checkboxes backed by `st.cache_data`.

## Recommended Settings for Detailed Cartoons / Illustrations

- **Number of Vinyl Colors**: `16–20` for rich multi-character art (use `4–6` for simple logos)
- **Layering Mode**: `Stacked (Vinyl Layering)`
- **Confetti Filter**: `0.5–0.8 mm` (keeps eyes, pupils, and fine details intact while removing dust specks)
- **Smoothing Strength**: `2–3` (flattens noisy gradients smoothly while preserving sharp lines and corners)

## Project Structure

```text
cricut-svg-layer-studio/
├── app.py                    # Streamlit UI and state management
├── requirements.txt          # Python dependencies
├── README.md                 # Setup and usage instructions
└── core/
    ├── __init__.py
    ├── preprocess.py         # Upscaling, denoising, alpha/bg handling, CIELAB K-Means
    ├── vectorize.py          # vtracer wrapper (color cutout + solid base silhouette)
    └── cricut_optimizer.py   # Tight physical scale, confetti killer, layer merging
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
