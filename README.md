# ✂️ Cricut SVG Layer Studio

A local Python web application built with **Streamlit** that converts raster images (`PNG`, `JPG`, `WEBP`) into crisp, physically-scaled, multi-layered **SVG** files optimized for vinyl cutting in **Cricut Design Space**.

## Features

- **Dual Tracing Engines (`core/preprocess.py`, `core/cricut_optimizer.py`)**
  - **High-Fidelity Trace (Best Detail — Default)**: preserves alpha transparency, upscales small images 2×, applies gentle edge cleanup, lets `vtracer` trace local color edges first (preserving subtle stripes like TNT sticks, Creeper tiles, and blush highlights), and groups the traced vector layers cleanly down to `2–32` Cricut layers via **Hue-Balanced CIELAB clustering** (adjusting color count updates instantaneously!).
  - **Flat Vinyl Quantize (Simple Blocks)**: flattens opaque pixels into solid color blocks first using Hue-Balanced CIELAB K-Means + pinhole-free island absorption—ideal for noisy photos or simple 2–8 color decals.
- **Zero-Conflict Cricut Layering (`core/vectorize.py`)**
  - **Stacked (Vinyl Layering)**: automatically generates a single solid dark base silhouette underneath seamless non-overlapping color layers so thin outlines, eyes, and lettering shine through cleanly with zero tedious weeding and zero Z-order conflicts when merged.
  - **Cutout (No Overlap)**: slices all colors like a puzzle with zero vinyl overlap (ideal for glitter HTV or infusible ink).
- **Cricut Post-Processing (`core/cricut_optimizer.py`)**
  - Tightly fits the SVG `viewBox` to the surviving artwork and sets exact real-world `width` / `height` in `mm` so Cricut Design Space imports artwork at the exact target width (`cm`).
  - **Confetti Killer**: computes exact path bounding boxes via `svgpathtools` and filters out tiny un-weedable shapes whose width and height are both below your real-world `mm` threshold.
  - **Layer Grouping & Compound Path Merging**: groups surviving paths into `<g id="Group_#HEX">` and optionally merges each color into a single compound `<path id="Layer_#HEX" stroke="none">` so Cricut cuts each color together without manual **Attach**.
- **Interactive Studio UI (`app.py`)**
  - Live metrics bar (Total Layers, Total Paths, Confetti Paths Removed, Output Dimensions).
  - **Overview** tab comparing Original, Cleaned/Preprocessed Input, and Final SVG Preview side-by-side.
  - **Layer Inspector** grid with color swatches, base-layer indicator, path counts, isolated layer previews, and instant include/exclude checkboxes backed by `st.cache_data`.

## Recommended Settings for Detailed Cartoons / Illustrations

- **Tracing Engine**: `High-Fidelity Trace (Best Detail)`
- **Number of Vinyl Colors**: `20–28` for rich multi-character art with subtle stripes (use `4–8` for simple logos)
- **Layering Mode**: `Stacked (Vinyl Layering)`
- **Confetti Filter**: `0.5–0.6 mm`
- **Smoothing Strength**: `0–1` (preserves fine stripes & pixel tiles)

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
