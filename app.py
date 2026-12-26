"""Cricut SVG Layer Studio — Streamlit Application.

Converts raster images (PNG, JPG, WEBP) into clean, multi-layered SVG files
optimized specifically for vinyl cutting in Cricut Design Space.
"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from core.cricut_optimizer import (
    OptimizedSVGResult,
    ParsedSVGData,
    build_cricut_svg,
    cluster_parsed_layers,
    extract_and_filter_paths,
)
from core.preprocess import (
    PreprocessResult,
    load_image_bgra,
    preprocess_for_direct_trace,
    preprocess_image,
)
from core.vectorize import VectorizeSettings, vectorize_for_cricut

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
    .layer-preview-frame img {
        max-width: 100%;
        max-height: 170px;
        width: auto;
        height: auto;
        object-fit: contain;
        display: block;
    }
    .swatch-row {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 6px;
        flex-wrap: wrap;
    }
    .color-swatch {
        width: 24px;
        height: 24px;
        border-radius: 6px;
        border: 1px solid rgba(0, 0, 0, 0.25);
        flex-shrink: 0;
        box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.35);
    }
    .hex-label {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-weight: 700;
        font-size: 0.92rem;
    }
    .base-badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        color: #047857;
    }
    .path-badge {
        margin-left: auto;
        font-size: 0.78rem;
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
def _cached_preprocess_flat(
    image_bytes: bytes,
    num_colors: int,
    smoothing_strength: int,
    auto_remove_bg: bool,
    bg_tolerance: int,
    enable_upscale: bool,
    target_width_cm: float,
    min_detail_mm: float,
) -> PreprocessResult:
    return preprocess_image(
        source=image_bytes,
        num_colors=num_colors,
        smoothing_strength=smoothing_strength,
        auto_remove_bg=auto_remove_bg,
        bg_tolerance=bg_tolerance,
        enable_upscale=enable_upscale,
        target_width_cm=target_width_cm,
        min_detail_mm=min_detail_mm,
    )


@st.cache_data(show_spinner=False)
def _cached_preprocess_direct(
    image_bytes: bytes,
    smoothing_strength: int,
    auto_remove_bg: bool,
    bg_tolerance: int,
    enable_upscale: bool,
) -> PreprocessResult:
    return preprocess_for_direct_trace(
        source=image_bytes,
        smoothing_strength=smoothing_strength,
        auto_remove_bg=auto_remove_bg,
        bg_tolerance=bg_tolerance,
        enable_upscale=enable_upscale,
    )


@st.cache_data(show_spinner=False)
def _cached_vectorize(
    png_bytes: bytes,
    silhouette_png_bytes: bytes,
    use_solid_base: bool,
    filter_speckle: int,
    corner_threshold: int,
    path_precision: int,
    length_threshold: float,
    splice_threshold: int,
    color_precision: int,
    layer_difference: int,
) -> Tuple[str, Optional[str]]:
    settings = VectorizeSettings(
        hierarchical="stacked" if use_solid_base else "cutout",
        filter_speckle=filter_speckle,
        corner_threshold=corner_threshold,
        path_precision=path_precision,
        length_threshold=length_threshold,
        splice_threshold=splice_threshold,
        color_precision=color_precision,
        layer_difference=layer_difference,
    )
    return vectorize_for_cricut(
        png_bytes=png_bytes,
        silhouette_png_bytes=silhouette_png_bytes,
        use_solid_base=use_solid_base,
        settings=settings,
    )


@st.cache_data(show_spinner=False)
def _cached_extract_and_filter(
    raw_svg: str,
    base_silhouette_svg: Optional[str],
    base_hex_color: Optional[str],
    target_width_cm: float,
    min_detail_mm: float,
    palette_hex_colors: Optional[Tuple[str, ...]],
) -> ParsedSVGData:
    return extract_and_filter_paths(
        raw_svg=raw_svg,
        target_width_cm=target_width_cm,
        min_detail_mm=min_detail_mm,
        palette_hex_colors=palette_hex_colors,
        base_silhouette_svg=base_silhouette_svg,
        base_hex_color=base_hex_color,
        fit_viewbox_to_artwork=True,
    )


@st.cache_data(show_spinner=False)
def _cached_cluster_layers(parsed: ParsedSVGData, max_colors: int) -> ParsedSVGData:
    return cluster_parsed_layers(parsed, max_colors=max_colors)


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
    mtn_back = np.array([[110, 415], [275, 200], [430, 415]], dtype=np.int32)
    cv2.fillPoly(bgra, [mtn_back], (81, 111, 231, 255))

    # Deep navy foreground peak
    mtn_front = np.array([[210, 445], [385, 240], [530, 445]], dtype=np.int32)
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

    # Tiny confetti dots near the corner to demonstrate Confetti Killer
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
    b64 = base64.b64encode(svg_inline.encode("utf-8")).decode("ascii")
    return (
        f'<div class="{frame_class}">'
        f'<img src="data:image/svg+xml;base64,{b64}" alt="SVG preview" />'
        f"</div>"
    )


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

    tracing_engine_label = st.radio(
        "Tracing Engine",
        options=[
            "High-Fidelity Trace (Best Detail)",
            "Flat Vinyl Quantize (Simple Blocks)",
        ],
        index=0,
        help=(
            "High-Fidelity traces local edges first (preserving subtle stripes, pixel "
            "tiles, and fine shading) then groups layers to your color count instantaneously. "
            "Flat Vinyl Quantize flattens pixels into solid K-Means blocks first (best for "
            "noisy photos or ultra-simple 2–8 color decals)."
        ),
    )
    is_hifi_mode = tracing_engine_label.startswith("High-Fidelity")

    num_colors = st.slider(
        "Number of Vinyl Colors",
        min_value=2,
        max_value=32,
        value=12,
        step=1,
        help=(
            "Use 4–8 for simple decals, or 16–28 for detailed multi-color cartoon "
            "illustrations. In High-Fidelity mode, adjusting this slider updates instantly."
        ),
    )

    layer_mode_label = st.radio(
        "Layering Mode",
        options=["Stacked (Vinyl Layering)", "Cutout (No Overlap)"],
        index=0,
        help=(
            "Stacked puts one solid dark base silhouette underneath clean non-overlapping "
            "color layers (easiest weeding, no gaps, crisp outlines & eyes). "
            "Cutout slices all colors like a puzzle with zero vinyl overlap."
        ),
    )
    is_stacked_mode = layer_mode_label.startswith("Stacked")

    st.divider()
    st.subheader("Cricut Mat & Weeding")

    target_width_cm = st.number_input(
        "Target Cutting Width (cm)",
        min_value=1.0,
        max_value=150.0,
        value=10.0,
        step=0.5,
        format="%.1f",
        help="Exact physical artwork width written in mm so Cricut imports at exact scale.",
    )

    min_detail_mm = st.slider(
        "Confetti Filter: Min Cut Detail (mm)",
        min_value=0.0,
        max_value=5.0,
        value=0.6,
        step=0.1,
        help=(
            "Removes tiny un-weedable 'confetti' shapes whose width AND height are "
            "both smaller than this threshold. Keep around 0.4–0.8 mm to preserve eyes & stripes."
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
        value=0,
        step=1,
        help="Keep 0 for sharp cartoons, pixel tiles & fine stripes (like TNT); raise (2–6) for noisy JPG photos.",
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
            value=4,
            step=1,
            help="Discard raw pixel patches smaller than this area during tracing.",
        )
        corner_threshold = st.slider(
            "Corner Threshold (deg)",
            min_value=0,
            max_value=180,
            value=45,
            step=1,
            help="Minimum angle treated as a sharp corner (lower = sharper corners).",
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
            value=2.5,
            step=0.5,
            help="Minimum curve segment length (lower = tighter detail fidelity).",
        )
        splice_threshold = st.slider(
            "Splice Threshold (deg)",
            min_value=0,
            max_value=180,
            value=35,
            step=1,
            help="Minimum angle difference to splice adjacent splines.",
        )
        if is_hifi_mode:
            layer_difference = st.slider(
                "Local Color Sensitivity (layer_difference)",
                min_value=4,
                max_value=48,
                value=16,
                step=2,
                help="Lower values trace even subtler stripes and shading variations.",
            )
        else:
            layer_difference = 1


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown('<h1 class="studio-header">✂️ Cricut SVG Layer Studio</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="studio-subtitle">'
    "Convert raster artwork into crisp, physically-scaled, weeding-friendly multi-layer SVGs "
    "ready for Cricut Design Space."
    "</p>",
    unsafe_allow_html=True,
)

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
        st.markdown("#### 1. High-Fidelity or Flat Cleanup")
        st.caption(
            "Preserves transparency, upscales small artwork 2×, and supports either "
            "local-edge High-Fidelity Tracing (preserving fine stripes & tiles) or Flat K-Means blocks."
        )
    with c2:
        st.markdown("#### 2. Zero-Conflict Cricut Tracing")
        st.caption(
            "Builds a solid dark base silhouette under seamless non-overlapping color layers "
            "(Stacked) or pure puzzle-fit layers (Cutout) — no buried details."
        )
    with c3:
        st.markdown("#### 3. Hue-Balanced Layers & Exact Scale")
        st.caption(
            "Groups colors in hue-balanced CIELAB space so bright accents stay vivid, fits exact "
            "physical cm width, removes un-weedable confetti, and merges compound cut paths."
        )
    st.stop()

# ---------------------------------------------------------------------------
# Run Cached Pipeline
# ---------------------------------------------------------------------------
try:
    with st.spinner("Processing image and tracing Cricut layers..."):
        orig_png_bytes, orig_dims = _cached_decode_original_png(image_bytes)

        if is_hifi_mode:
            pre_result = _cached_preprocess_direct(
                image_bytes=image_bytes,
                smoothing_strength=smoothing_strength,
                auto_remove_bg=auto_remove_bg,
                bg_tolerance=bg_tolerance,
                enable_upscale=enable_upscale,
            )
            vt_color_precision = 6
            vt_layer_diff = int(layer_difference)
        else:
            pre_result = _cached_preprocess_flat(
                image_bytes=image_bytes,
                num_colors=num_colors,
                smoothing_strength=smoothing_strength,
                auto_remove_bg=auto_remove_bg,
                bg_tolerance=bg_tolerance,
                enable_upscale=enable_upscale,
                target_width_cm=float(target_width_cm),
                min_detail_mm=float(min_detail_mm),
            )
            vt_color_precision = 8
            vt_layer_diff = 1

        if not pre_result.hex_colors:
            st.warning(
                "No opaque pixels remain after preprocessing. Try disabling "
                "**Auto-remove solid background** or lowering its tolerance."
            )
            st.stop()

        use_solid_base = is_stacked_mode and (pre_result.recommended_base_hex is not None)

        raw_svg, base_svg = _cached_vectorize(
            png_bytes=pre_result.png_bytes,
            silhouette_png_bytes=pre_result.silhouette_png_bytes,
            use_solid_base=use_solid_base,
            filter_speckle=filter_speckle,
            corner_threshold=corner_threshold,
            path_precision=path_precision,
            length_threshold=length_threshold,
            splice_threshold=splice_threshold,
            color_precision=vt_color_precision,
            layer_difference=vt_layer_diff,
        )

        parsed_svg = _cached_extract_and_filter(
            raw_svg=raw_svg,
            base_silhouette_svg=base_svg,
            base_hex_color=pre_result.recommended_base_hex if use_solid_base else None,
            target_width_cm=float(target_width_cm),
            min_detail_mm=float(min_detail_mm),
            palette_hex_colors=None if is_hifi_mode else tuple(pre_result.hex_colors),
        )

        if is_hifi_mode:
            parsed_svg = _cached_cluster_layers(parsed_svg, max_colors=num_colors)
except Exception as exc:
    st.error(f"Could not process this image: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Layer Inclusion State (Instant Updates Without Re-Running Tracing)
# ---------------------------------------------------------------------------
pipeline_sig = hashlib.sha1(
    (
        hashlib.sha1(image_bytes).hexdigest()
        + f"|{is_hifi_mode}|{num_colors}|{smoothing_strength}|{auto_remove_bg}|{bg_tolerance}|"
        + f"{enable_upscale}|{use_solid_base}|{filter_speckle}|{corner_threshold}|"
        + f"{path_precision}|{length_threshold}|{splice_threshold}|{vt_layer_diff}|"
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
        "High-Fidelity Trace" if is_hifi_mode else "Flat Vinyl Quantize",
    ]
    if pre_result.was_upscaled:
        notes.append("2× bicubic upscaled")
    elif pre_result.was_downscaled:
        notes.append("auto-capped for speed")
    if use_solid_base and pre_result.recommended_base_hex:
        notes.append(f"Solid base: {pre_result.recommended_base_hex}")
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
        middle_title = (
            "Cleaned Trace Input" if is_hifi_mode else "Preprocessed Flat Colors"
        )
        st.markdown(f"#### {middle_title}")
        st.html(_png_preview_html(pre_result.png_bytes, middle_title))
        palette_display = [lyr.hex_color for lyr in parsed_svg.layers]
        swatches_html = " ".join(
            f'<span title="{hx}" style="display:inline-block;width:16px;height:16px;'
            f'border-radius:4px;background:{hx};border:1px solid rgba(0,0,0,0.25);'
            f'vertical-align:middle;margin-right:3px;"></span>'
            for hx in palette_display
        )
        st.html(
            f'<div style="font-size:0.85rem;color:#6b7280;margin-top:4px;">'
            f"{len(palette_display)} SVG colors: {swatches_html}</div>"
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
                "Toggle checkboxes to exclude unwanted colors (e.g., background, outer sticker "
                "halo, or shadow layers) from your Cricut SVG export without re-running tracing."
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
                        base_pill = (
                            '<span class="base-badge">Base</span>'
                            if layer_info.is_base_layer
                            else ""
                        )
                        st.html(
                            f'<div class="swatch-row">'
                            f'<span class="color-swatch" style="background:{layer_info.hex_color};"></span>'
                            f'<span class="hex-label">{layer_info.hex_color}</span>'
                            f"{base_pill}"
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
