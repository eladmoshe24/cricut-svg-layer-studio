"""Cricut SVG Layer Studio — Streamlit Application.

Converts raster images (PNG, JPG, WEBP) into clean, multi-layered SVG files
optimized specifically for vinyl cutting in Cricut Design Space.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import streamlit as st

from core.cricut_optimizer import (
    OptimizedSVGResult,
    ParsedSVGData,
    build_cricut_svg,
    extract_and_filter_paths,
)
from core.preprocess import PreprocessResult, load_image_bgra, preprocess_image
from core.vectorize import VectorizeSettings, vectorize_png_bytes

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Cricut SVG Layer Studio",
    page_icon="✂️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .studio-header {
        margin-bottom: 0.5rem;
    }
    .studio-subtitle {
        color: #6b7280;
        font-size: 0.98rem;
        margin-top: -0.5rem;
        margin-bottom: 1.25rem;
    }
    .preview-frame {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 14px;
        background-color: #f8fafc;
        background-image:
            linear-gradient(45deg, #e2e8f0 25%, transparent 25%),
            linear-gradient(-45deg, #e2e8f0 25%, transparent 25%),
            linear-gradient(45deg, transparent 75%, #e2e8f0 75%),
            linear-gradient(-45deg, transparent 75%, #e2e8f0 75%);
        background-size: 18px 18px;
        background-position: 0 0, 0 9px, 9px -9px, -9px 0px;
        display: flex;
        align-items: center;
        justify-content: center;
        height: 360px;
        overflow: hidden;
    }
    .preview-frame img {
        max-width: 100%;
        max-height: 332px;
        width: auto;
        height: auto;
        object-fit: contain;
        display: block;
    }
    .preview-frame svg {
        width: 100%;
        height: 332px;
        display: block;
    }
    .layer-preview-frame {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 10px;
        background-color: #f8fafc;
        background-image:
            linear-gradient(45deg, #e2e8f0 25%, transparent 25%),
            linear-gradient(-45deg, #e2e8f0 25%, transparent 25%),
            linear-gradient(45deg, transparent 75%, #e2e8f0 75%),
            linear-gradient(-45deg, transparent 75%, #e2e8f0 75%);
        background-size: 14px 14px;
        background-position: 0 0, 0 7px, 7px -7px, -7px 0px;
        display: flex;
        align-items: center;
        justify-content: center;
        height: 190px;
        overflow: hidden;
        margin-bottom: 0.5rem;
    }
    .layer-preview-frame svg {
        width: 100%;
        height: 170px;
        display: block;
    }
    .swatch-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 6px;
    }
    .color-swatch {
        width: 26px;
        height: 26px;
        border-radius: 6px;
        border: 1px solid rgba(0, 0, 0, 0.25);
        flex-shrink: 0;
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
    }
    .hex-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-weight: 700;
        font-size: 0.95rem;
    }
    .path-badge {
        margin-left: auto;
        font-size: 0.8rem;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(100, 116, 139, 0.14);
    }
</style>
"""
st.html(CUSTOM_CSS)


# ---------------------------------------------------------------------------
# Cached Pipeline Functions
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _cached_decode_original_png(image_bytes: bytes) -> Tuple[bytes, Tuple[int, int]]:
    """Decode uploaded image to RGBA PNG bytes for consistent browser display."""
    bgra = load_image_bgra(image_bytes)
    h, w = bgra.shape[:2]
    ok, encoded = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Could not encode original preview image.")
    return encoded.tobytes(), (w, h)


@st.cache_data(show_spinner=False)
def _cached_preprocess(
    image_bytes: bytes,
    num_colors: int,
    smoothing_strength: int,
    auto_remove_bg: bool,
    bg_tolerance: int,
    enable_upscale: bool,
) -> PreprocessResult:
    return preprocess_image(
        source=image_bytes,
        num_colors=num_colors,
        smoothing_strength=smoothing_strength,
        auto_remove_bg=auto_remove_bg,
        bg_tolerance=bg_tolerance,
        enable_upscale=enable_upscale,
    )


@st.cache_data(show_spinner=False)
def _cached_vectorize(
    png_bytes: bytes,
    hierarchical: str,
    filter_speckle: int,
    corner_threshold: int,
    path_precision: int,
    length_threshold: float,
    splice_threshold: int,
) -> str:
    settings = VectorizeSettings(
        hierarchical="cutout" if hierarchical == "cutout" else "stacked",
        filter_speckle=filter_speckle,
        corner_threshold=corner_threshold,
        path_precision=path_precision,
        length_threshold=length_threshold,
        splice_threshold=splice_threshold,
    )
    return vectorize_png_bytes(png_bytes, settings=settings)


@st.cache_data(show_spinner=False)
def _cached_extract_and_filter(
    raw_svg: str,
    target_width_cm: float,
    min_detail_mm: float,
    palette_hex_colors: Tuple[str, ...],
) -> ParsedSVGData:
    return extract_and_filter_paths(
        raw_svg=raw_svg,
        target_width_cm=target_width_cm,
        min_detail_mm=min_detail_mm,
        palette_hex_colors=palette_hex_colors,
    )


@st.cache_data(show_spinner=False)
def _generate_sample_sticker_png() -> bytes:
    """Create a crisp multi-color vinyl-style sample emblem (transparent PNG)."""
    size = 640
    bgra = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size // 2, size // 2

    # Outer dark navy badge circle (#1D3557 -> BGR: 87, 53, 29)
    cv2.circle(bgra, (cx, cy), 270, (87, 53, 29, 255), -1)
    # Inner cream ring (#F1FAEE -> BGR: 238, 250, 241)
    cv2.circle(bgra, (cx, cy), 236, (238, 250, 241, 255), -1)
    # Teal sky fill (#457B9D -> BGR: 157, 123, 69)
    cv2.circle(bgra, (cx, cy), 210, (157, 123, 69, 255), -1)

    # Golden sun (#F4A261 -> BGR: 97, 162, 244)
    cv2.circle(bgra, (cx + 75, cy - 80), 56, (97, 162, 244, 255), -1)

    # Coral mountain peak (#E76F51 -> BGR: 81, 111, 231)
    mtn_back = np.array(
        [[110, 415], [275, 200], [430, 415]],
        dtype=np.int32,
    )
    cv2.fillPoly(bgra, [mtn_back], (81, 111, 231, 255))

    # Deep navy foreground peak
    mtn_front = np.array(
        [[210, 445], [385, 240], [530, 445]],
        dtype=np.int32,
    )
    cv2.fillPoly(bgra, [mtn_front], (87, 53, 29, 255))

    # Snow caps in cream
    cap_left = np.array(
        [[235, 252], [275, 200], [312, 252], [290, 242], [275, 260], [258, 242]],
        dtype=np.int32,
    )
    cv2.fillPoly(bgra, [cap_left], (238, 250, 241, 255))

    # Clip interior shapes cleanly to inner circle
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), 270, 255, -1)
    bgra[mask == 0] = (0, 0, 0, 0)

    # Re-stroke cream & navy border rings cleanly on top
    cv2.circle(bgra, (cx, cy), 253, (87, 53, 29, 255), 34)
    cv2.circle(bgra, (cx, cy), 223, (238, 250, 241, 255), 26)

    # Add a few tiny 2x2 confetti dots near the corner to demonstrate Confetti Killer
    bgra[36:39, 36:39] = (81, 111, 231, 255)
    bgra[48:51, 52:55] = (97, 162, 244, 255)

    ok, encoded = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("Failed to generate sample sticker PNG.")
    return encoded.tobytes()


def _png_preview_html(png_bytes: bytes, alt_text: str) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return (
        f'<div class="preview-frame">'
        f'<img src="data:image/png;base64,{b64}" alt="{alt_text}" />'
        f"</div>"
    )


def _svg_preview_html(svg_inline: str, frame_class: str = "preview-frame") -> str:
    return f'<div class="{frame_class}">{svg_inline}</div>'


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("✂️ Studio Controls")

    uploaded_file = st.file_uploader(
        "Upload Raster Image",
        type=["png", "jpg", "jpeg", "webp"],
        help="Upload a PNG, JPG, or WEBP artwork. Existing transparency is preserved.",
    )

    if uploaded_file is not None:
        st.session_state["use_sample"] = False
    else:
        if st.button("Load Sample Vinyl Emblem", use_container_width=True):
            st.session_state["use_sample"] = True

    st.divider()
    st.subheader("Color & Layering")

    num_colors = st.slider(
        "Number of Vinyl Colors",
        min_value=2,
        max_value=12,
        value=5,
        step=1,
        help="Reduces opaque pixels to this many flat vinyl colors using K-Means.",
    )

    layer_mode_label = st.radio(
        "Layering Mode",
        options=["Stacked (Vinyl Layering)", "Cutout (No Overlap)"],
        index=0,
        help=(
            "Stacked overlaps base layers underneath top details (easiest alignment "
            "for layered vinyl). Cutout slices layers like a puzzle with no overlap."
        ),
    )
    hierarchical_mode = "stacked" if layer_mode_label.startswith("Stacked") else "cutout"

    st.divider()
    st.subheader("Cricut Mat & Weeding")

    target_width_cm = st.number_input(
        "Target Cutting Width (cm)",
        min_value=1.0,
        max_value=150.0,
        value=10.0,
        step=0.5,
        format="%.1f",
        help="Physical width written into the SVG in mm so Cricut imports at exact scale.",
    )

    min_detail_mm = st.slider(
        "Confetti Filter: Min Cut Detail (mm)",
        min_value=0.0,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help=(
            "Removes tiny un-weedable 'confetti' shapes whose width AND height are "
            "both smaller than this threshold."
        ),
    )

    merge_paths = st.toggle(
        "Merge paths per color for Cricut",
        value=True,
        help=(
            "Combines all shapes of the same color into one compound <path> per "
            "layer so Cricut Design Space cuts each color together without manual Attach."
        ),
    )

    st.divider()
    st.subheader("Pre-Processing")

    smoothing_strength = st.slider(
        "Smoothing Strength",
        min_value=0,
        max_value=10,
        value=5,
        step=1,
        help="Edge-preserving bilateral denoising strength to flatten JPEG artifacts.",
    )

    auto_remove_bg = st.toggle(
        "Auto-remove solid background",
        value=False,
        help="Detects the dominant corner color and masks matching pixels as transparent.",
    )

    bg_tolerance = 32
    if auto_remove_bg:
        bg_tolerance = st.slider(
            "Background Color Tolerance",
            min_value=5,
            max_value=100,
            value=32,
            step=1,
            help="Euclidean RGB tolerance around the dominant corner color.",
        )

    with st.expander("Advanced Vector Settings (vtracer)", expanded=False):
        enable_upscale = st.checkbox(
            "Auto-upscale small images (<1200px) 2x",
            value=True,
            help="Uses bicubic 2x upscaling before tracing for crisper curves.",
        )
        filter_speckle = st.slider(
            "Filter Speckle (px)",
            min_value=0,
            max_value=64,
            value=8,
            step=1,
            help="Discard raw pixel patches smaller than this area during tracing.",
        )
        corner_threshold = st.slider(
            "Corner Threshold (deg)",
            min_value=0,
            max_value=180,
            value=60,
            step=1,
            help="Minimum angle to be treated as a sharp corner.",
        )
        path_precision = st.slider(
            "Path Precision (decimals)",
            min_value=1,
            max_value=8,
            value=3,
            step=1,
            help="Number of decimal places in SVG path coordinates.",
        )
        length_threshold = st.slider(
            "Segment Length Threshold",
            min_value=1.0,
            max_value=20.0,
            value=4.0,
            step=0.5,
            help="Minimum curve segment length before subdividing.",
        )
        splice_threshold = st.slider(
            "Splice Threshold (deg)",
            min_value=0,
            max_value=180,
            value=45,
            step=1,
            help="Minimum angle difference to splice adjacent splines.",
        )


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown('<h1 class="studio-header">✂️ Cricut SVG Layer Studio</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="studio-subtitle">'
    "Convert raster artwork into clean, physically-scaled, weeding-friendly multi-layer SVGs "
    "ready for Cricut Design Space."
    "</p>",
    unsafe_allow_html=True,
)

# Resolve active input image bytes and filename stem
image_bytes: bytes | None = None
file_stem = "cricut_design"

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    file_stem = Path(uploaded_file.name).stem or "cricut_design"
elif st.session_state.get("use_sample", False):
    image_bytes = _generate_sample_sticker_png()
    file_stem = "sample_vinyl_emblem"

if image_bytes is None:
    st.info(
        "Upload a **PNG**, **JPG**, or **WEBP** image in the sidebar to begin, "
        "or click **Load Sample Vinyl Emblem** to test the pipeline immediately."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### 1. Clean & Quantize")
        st.caption(
            "Preserves transparency, optionally upscales small images 2x, removes JPEG "
            "noise with bilateral filtering, and flattens opaque pixels into crisp K-Means colors."
        )
    with c2:
        st.markdown("#### 2. Spline Vectorization")
        st.caption(
            "Traces flat color regions into smooth Bézier splines in Stacked (vinyl layering) "
            "or Cutout (zero overlap) mode."
        )
    with c3:
        st.markdown("#### 3. Cricut Optimization")
        st.caption(
            "Applies exact physical mm dimensions, removes tiny un-weedable confetti paths, "
            "and merges each color into a ready-to-cut compound layer."
        )
    st.stop()

# ---------------------------------------------------------------------------
# Run Cached Pipeline (Preprocess -> Vectorize -> Parse & Confetti Filter)
# ---------------------------------------------------------------------------
try:
    with st.spinner("Processing image and tracing Cricut layers..."):
        orig_png_bytes, orig_dims = _cached_decode_original_png(image_bytes)

        pre_result = _cached_preprocess(
            image_bytes=image_bytes,
            num_colors=num_colors,
            smoothing_strength=smoothing_strength,
            auto_remove_bg=auto_remove_bg,
            bg_tolerance=bg_tolerance,
            enable_upscale=enable_upscale,
        )

        if not pre_result.hex_colors:
            st.warning(
                "No opaque pixels remain after preprocessing. Try disabling "
                "**Auto-remove solid background** or lowering its tolerance."
            )
            st.stop()

        raw_svg = _cached_vectorize(
            png_bytes=pre_result.png_bytes,
            hierarchical=hierarchical_mode,
            filter_speckle=filter_speckle,
            corner_threshold=corner_threshold,
            path_precision=path_precision,
            length_threshold=length_threshold,
            splice_threshold=splice_threshold,
        )

        parsed_svg = _cached_extract_and_filter(
            raw_svg=raw_svg,
            target_width_cm=float(target_width_cm),
            min_detail_mm=float(min_detail_mm),
            palette_hex_colors=tuple(pre_result.hex_colors),
        )
except Exception as exc:
    st.error(f"Could not process this image: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Layer Inclusion State (Instant Updates Without Re-Running K-Means / vtracer)
# ---------------------------------------------------------------------------
pipeline_sig = hashlib.sha1(
    (
        hashlib.sha1(image_bytes).hexdigest()
        + f"|{num_colors}|{smoothing_strength}|{auto_remove_bg}|{bg_tolerance}|"
        + f"{enable_upscale}|{hierarchical_mode}|{filter_speckle}|{corner_threshold}|"
        + f"{path_precision}|{length_threshold}|{splice_threshold}|"
        + f"{target_width_cm:.2f}|{min_detail_mm:.2f}"
    ).encode("utf-8")
).hexdigest()[:12]

excluded_colors: list[str] = []
for layer in parsed_svg.layers:
    cb_key = f"layer_inc_{pipeline_sig}_{layer.hex_color}"
    if cb_key not in st.session_state:
        st.session_state[cb_key] = True
    if not st.session_state[cb_key]:
        excluded_colors.append(layer.hex_color)

opt_result: OptimizedSVGResult = build_cricut_svg(
    parsed=parsed_svg,
    excluded_colors=excluded_colors,
    merge_paths=merge_paths,
)

# ---------------------------------------------------------------------------
# Top Metrics Bar & Primary Download CTA
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
with m1:
    layer_delta = (
        f"{opt_result.total_layer_count - opt_result.active_layer_count} hidden"
        if opt_result.active_layer_count < opt_result.total_layer_count
        else "All layers active"
    )
    st.metric(
        "Total Layers",
        f"{opt_result.active_layer_count}",
        delta=layer_delta,
        delta_color="off",
    )
with m2:
    path_note = (
        f"Merged from {opt_result.surviving_path_count} shapes"
        if merge_paths and opt_result.surviving_path_count > opt_result.exported_path_count
        else "Individual cut paths"
    )
    st.metric(
        "Total Paths",
        f"{opt_result.exported_path_count}",
        delta=path_note,
        delta_color="off",
    )
with m3:
    st.metric(
        "Confetti Paths Removed",
        f"{opt_result.confetti_removed}",
        delta=f"< {min_detail_mm:.1f} mm" if min_detail_mm > 0 else "Filter off",
        delta_color="off",
    )
with m4:
    st.metric(
        "Output Dimensions",
        f"{opt_result.width_cm:.1f} × {opt_result.height_cm:.1f} cm",
        delta=f"{opt_result.width_mm:.0f} × {opt_result.height_mm:.0f} mm",
        delta_color="off",
    )

download_col, info_col = st.columns([1.4, 2.6], vertical_alignment="center")
with download_col:
    st.download_button(
        label="⬇️ Download Cricut-Ready SVG",
        data=opt_result.svg_export.encode("utf-8"),
        file_name=f"{file_stem}_cricut.svg",
        mime="image/svg+xml",
        type="primary",
        use_container_width=True,
        disabled=(opt_result.active_layer_count == 0),
    )
with info_col:
    notes: list[str] = [
        f"Input: {orig_dims[0]}×{orig_dims[1]}px",
        f"Traced at: {pre_result.processed_size[0]}×{pre_result.processed_size[1]}px",
    ]
    if pre_result.was_upscaled:
        notes.append("2× bicubic upscaled")
    elif pre_result.was_downscaled:
        notes.append("auto-capped for speed")
    if pre_result.bg_removed_hex:
        notes.append(f"Removed bg {pre_result.bg_removed_hex}")
    if opt_result.malformed_skipped > 0:
        notes.append(f"Skipped {opt_result.malformed_skipped} empty paths")
    st.caption(" • ".join(notes))

if opt_result.total_layer_count == 0:
    st.warning(
        "All paths were filtered out by the Confetti Filter. Lower **Min Cut Detail (mm)** "
        "or increase **Target Cutting Width (cm)**."
    )

# ---------------------------------------------------------------------------
# Side-by-Side Comparison Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_inspector = st.tabs(["🖼️ Overview", "🎨 Layer Inspector"])

with tab_overview:
    col_orig, col_pre, col_svg = st.columns(3, gap="medium")

    with col_orig:
        st.markdown("#### Original Image")
        st.html(_png_preview_html(orig_png_bytes, "Original raster image"))
        st.caption(f"{orig_dims[0]} × {orig_dims[1]} px")

    with col_pre:
        st.markdown("#### Preprocessed Flat Colors")
        st.html(_png_preview_html(pre_result.png_bytes, "Preprocessed flat-color image"))
        swatches_html = " ".join(
            f'<span title="{hx}" style="display:inline-block;width:16px;height:16px;'
            f'border-radius:4px;background:{hx};border:1px solid rgba(0,0,0,0.25);'
            f'vertical-align:middle;margin-right:3px;"></span>'
            for hx in pre_result.hex_colors
        )
        st.html(
            f'<div style="font-size:0.85rem;color:#6b7280;margin-top:4px;">'
            f"{len(pre_result.hex_colors)} palette colors: {swatches_html}</div>"
        )

    with col_svg:
        st.markdown("#### Final SVG Preview")
        if opt_result.active_layer_count > 0:
            st.html(_svg_preview_html(opt_result.svg_inline, frame_class="preview-frame"))
            st.caption(
                f"{opt_result.active_layer_count} active layers • "
                f"{opt_result.exported_path_count} SVG paths • "
                f"{opt_result.width_cm:.1f} × {opt_result.height_cm:.1f} cm"
            )
        else:
            st.info("No layers selected. Enable at least one layer in the Layer Inspector.")

with tab_inspector:
    if not opt_result.layers:
        st.info("No vector layers available to inspect.")
    else:
        hdr_left, hdr_btn1, hdr_btn2 = st.columns([4, 1, 1], vertical_alignment="center")
        with hdr_left:
            st.caption(
                "Toggle checkboxes to exclude unwanted colors (e.g., background or shadow layers) "
                "from your Cricut SVG export without re-running color quantization or tracing."
            )
        with hdr_btn1:
            if st.button("Select All", use_container_width=True):
                for lyr in parsed_svg.layers:
                    st.session_state[f"layer_inc_{pipeline_sig}_{lyr.hex_color}"] = True
                st.rerun()
        with hdr_btn2:
            if st.button("Clear All", use_container_width=True):
                for lyr in parsed_svg.layers:
                    st.session_state[f"layer_inc_{pipeline_sig}_{lyr.hex_color}"] = False
                st.rerun()

        cols_per_row = 3
        for row_start in range(0, len(opt_result.layers), cols_per_row):
            row_layers = opt_result.layers[row_start : row_start + cols_per_row]
            grid_cols = st.columns(cols_per_row, gap="medium")

            for col, layer_info in zip(grid_cols, row_layers):
                with col:
                    with st.container(border=True):
                        shape_label = (
                            "1 shape"
                            if layer_info.path_count == 1
                            else f"{layer_info.path_count} shapes"
                        )
                        st.html(
                            f'<div class="swatch-row">'
                            f'<span class="color-swatch" style="background:{layer_info.hex_color};"></span>'
                            f'<span class="hex-label">{layer_info.hex_color}</span>'
                            f'<span class="path-badge">{shape_label}</span>'
                            f"</div>"
                        )
                        st.html(
                            _svg_preview_html(
                                layer_info.isolated_svg_inline,
                                frame_class="layer-preview-frame",
                            )
                        )
                        cb_key = f"layer_inc_{pipeline_sig}_{layer_info.hex_color}"
                        st.checkbox(
                            "Include in Cricut export",
                            key=cb_key,
                        )
