"""Image preprocessing pipeline for Cricut SVG Layer Studio.

Handles image loading (preserving alpha), optional 2x bicubic upscaling,
calibrated edge-preserving bilateral denoising, alpha/background separation,
perceptual CIELAB sqrt-histogram-weighted K-Means color quantization, and
outline-preserving isolated-speckle filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class PreprocessResult:
    """Output of the image preprocessing pipeline."""

    rgba_image: np.ndarray  # HxWx4 uint8 RGBA array
    png_bytes: bytes  # Encoded lossless RGBA PNG of flat quantized colors
    silhouette_png_bytes: bytes  # Black-on-white PNG of solid opaque silhouette
    hex_colors: list[str]  # Uppercase #RRGGBB palette sorted by pixel area desc
    recommended_base_hex: Optional[str]  # Dark outline color for solid Cricut base layer
    original_size: Tuple[int, int]  # (width, height)
    processed_size: Tuple[int, int]  # (width, height)
    was_upscaled: bool
    was_downscaled: bool
    bg_removed_hex: Optional[str] = None


def _bgr_to_hex(bgr: np.ndarray) -> str:
    """Convert a 3-element BGR sequence to an uppercase #RRGGBB string."""
    b = int(np.clip(round(float(bgr[0])), 0, 255))
    g = int(np.clip(round(float(bgr[1])), 0, 255))
    r = int(np.clip(round(float(bgr[2])), 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


def _bgr_luminance(bgr: np.ndarray) -> float:
    """Compute Rec. 601 perceived luminance in [0, 255] from BGR."""
    return float(0.114 * bgr[0] + 0.587 * bgr[1] + 0.299 * bgr[2])


def load_image_bgra(source: Union[bytes, str, Path]) -> np.ndarray:
    """Load an image from bytes or path into an 8-bit 4-channel BGRA array.

    Uses ``cv2.IMREAD_UNCHANGED`` to preserve any existing alpha channel, with
    a Pillow fallback for edge-case encodings (e.g., palette/animated WEBP).
    """
    raw: Optional[np.ndarray] = None
    if isinstance(source, (str, Path)):
        raw = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if raw is None:
            with Image.open(source) as pil_img:
                rgba = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
                return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    else:
        buf = np.frombuffer(source, dtype=np.uint8)
        if buf.size == 0:
            raise ValueError("Uploaded image data is empty.")
        raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if raw is None:
            with Image.open(BytesIO(source)) as pil_img:
                rgba = np.array(pil_img.convert("RGBA"), dtype=np.uint8)
                return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    if raw is None or raw.size == 0:
        raise ValueError("Unable to decode image.")

    # Normalize bit depth to uint8.
    if raw.dtype == np.uint16:
        raw = (raw >> 8).astype(np.uint8)
    elif np.issubdtype(raw.dtype, np.floating):
        if raw.max() <= 1.0:
            raw = np.clip(raw * 255.0, 0, 255).astype(np.uint8)
        else:
            raw = np.clip(raw, 0, 255).astype(np.uint8)
    elif raw.dtype != np.uint8:
        raw = np.clip(raw, 0, 255).astype(np.uint8)

    # Normalize channel count to 4-channel BGRA.
    if raw.ndim == 2:
        bgra = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGRA)
    elif raw.shape[2] == 1:
        bgra = cv2.cvtColor(raw[:, :, 0], cv2.COLOR_GRAY2BGRA)
    elif raw.shape[2] == 3:
        bgra = cv2.cvtColor(raw, cv2.COLOR_BGR2BGRA)
    elif raw.shape[2] == 4:
        bgra = raw.copy()
    else:
        bgra = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2BGRA)

    return bgra


def _pad_transparent_edges(bgr: np.ndarray, opaque_mask: np.ndarray, radius: int = 6) -> np.ndarray:
    """Bleed opaque edge colors outward into nearby transparent pixels.

    Prevents dark or white RGB values stored in transparent pixels from bleeding
    halos into foreground edges during bicubic upscaling and bilateral filtering.
    """
    if np.all(opaque_mask) or not np.any(opaque_mask):
        return bgr

    padded = bgr.astype(np.float32)
    known = opaque_mask.astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)

    for _ in range(radius):
        dilated = cv2.dilate(known, kernel)
        ring = (dilated > 0) & (known == 0)
        if not np.any(ring):
            break

        known_f = known.astype(np.float32)
        weight_sum = cv2.boxFilter(known_f, -1, (3, 3), normalize=False)
        color_sum = cv2.boxFilter(
            padded * known_f[:, :, None], -1, (3, 3), normalize=False
        )
        safe_weights = np.maximum(weight_sum, 1e-6)[:, :, None]
        avg_color = color_sum / safe_weights
        padded[ring] = avg_color[ring]
        known[ring] = 1

    return np.clip(padded, 0, 255).astype(np.uint8)


def _detect_and_remove_solid_background(
    bgr: np.ndarray,
    opaque_mask: np.ndarray,
    tolerance: int = 32,
) -> Tuple[np.ndarray, Optional[str]]:
    """Detect the dominant corner color and mask matching pixels as transparent."""
    h, w = bgr.shape[:2]
    patch_h = max(1, min(8, h // 20 or 1))
    patch_w = max(1, min(8, w // 20 or 1))

    corner_slices = [
        (slice(0, patch_h), slice(0, patch_w)),
        (slice(0, patch_h), slice(w - patch_w, w)),
        (slice(h - patch_h, h), slice(0, patch_w)),
        (slice(h - patch_h, h), slice(w - patch_w, w)),
    ]

    corner_medians: list[np.ndarray] = []
    corner_pixels_list: list[np.ndarray] = []
    for ys, xs in corner_slices:
        mask_patch = opaque_mask[ys, xs]
        if np.any(mask_patch):
            pixels = bgr[ys, xs][mask_patch].astype(np.float32)
            corner_medians.append(np.median(pixels, axis=0))
            corner_pixels_list.append(pixels)

    # If the image already has mostly transparent corners, leave alpha untouched.
    if len(corner_medians) < 2:
        return opaque_mask, None

    # Find which corner color cluster agrees with the most corners.
    cluster_thresh = float(max(tolerance, 25))
    best_group_indices: list[int] = []
    for i, c_i in enumerate(corner_medians):
        group = [
            j
            for j, c_j in enumerate(corner_medians)
            if float(np.linalg.norm(c_i - c_j)) <= cluster_thresh
        ]
        if len(group) > len(best_group_indices):
            best_group_indices = group

    if not best_group_indices:
        best_group_indices = [0]

    pooled_corner_pixels = np.vstack([corner_pixels_list[idx] for idx in best_group_indices])
    dominant_bgr = np.median(pooled_corner_pixels, axis=0).astype(np.float32)

    # Compute Euclidean distance in float32 BGR space from dominant corner color.
    diff = bgr.astype(np.float32) - dominant_bgr.reshape(1, 1, 3)
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    bg_candidates = opaque_mask & (dist <= float(max(0, tolerance)))

    # If the detected background is dark, restrict removal to border-connected
    # components so interior black outlines/eyes are never accidentally erased.
    if _bgr_luminance(dominant_bgr) < 95.0:
        _, cc_labels = cv2.connectedComponents(bg_candidates.astype(np.uint8))
        border_ids = set(
            np.unique(
                np.concatenate(
                    [
                        cc_labels[0, :],
                        cc_labels[-1, :],
                        cc_labels[:, 0],
                        cc_labels[:, -1],
                    ]
                )
            )
        ) - {0}
        bg_mask = np.isin(cc_labels, list(border_ids))
    else:
        bg_mask = bg_candidates

    updated_opaque = opaque_mask & (~bg_mask)

    # Guard: if auto-removal would erase the entire image, keep original mask.
    if not np.any(updated_opaque):
        return opaque_mask, None

    return updated_opaque, _bgr_to_hex(dominant_bgr)


def _lab_to_perceptual_features(lab_pixels: np.ndarray) -> np.ndarray:
    """Transform OpenCV uint8 Lab pixels into a hue-faithful perceptual space.

    - Applies power-law chroma compression (``r**0.68``) so pale tinted
      highlights (e.g., light peach skin, pale pink, light aqua) stay closer
      to their parent hue than to pure achromatic white.
    - Damps chroma in deep shadows (``L < 52``) so near-black shadows unify
      into one clean black base instead of splitting into multiple dark clusters.
    - Balances lightness (``0.72``) so neutral greys stay distinct from white.
    """
    l_chan = lab_pixels[:, 0].astype(np.float32)
    a_chan = lab_pixels[:, 1].astype(np.float32) - 128.0
    b_chan = lab_pixels[:, 2].astype(np.float32) - 128.0

    chroma = np.sqrt(a_chan * a_chan + b_chan * b_chan)
    safe_chroma = np.maximum(chroma, 1e-6)
    dark_damp = np.clip((l_chan - 12.0) / 40.0, 0.0, 1.0)
    chroma_eff = np.power(chroma, 0.68) * 7.8 * dark_damp

    features = np.empty_like(lab_pixels, dtype=np.float32)
    features[:, 0] = l_chan * 0.72
    features[:, 1] = (a_chan / safe_chroma) * chroma_eff
    features[:, 2] = (b_chan / safe_chroma) * chroma_eff
    return features


def _quantize_opaque_pixels(
    bgr: np.ndarray,
    opaque_mask: np.ndarray,
    num_colors: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run perceptual CIELAB histogram-weighted K-Means on opaque pixels.

    Uses shadow-damped power-law chroma features and ``count**0.42`` weighting
    over a 24x24x24 Lab histogram so pale highlights never snap to pure white,
    large shaded areas do not starve vivid accents (pink, turquoise, orange,
    olive), and final cluster colors stay crisp via per-cluster median BGR.

    Returns:
        label_map: HxW int32 array where transparent pixels are -1 and opaque
            pixels are in [0, effective_k - 1].
        centers_bgr: (effective_k, 3) uint8 array of crisp cluster colors.
    """
    h, w = bgr.shape[:2]
    label_map = np.full((h, w), -1, dtype=np.int32)
    opaque_bgr = bgr[opaque_mask]

    if opaque_bgr.shape[0] == 0:
        return label_map, np.zeros((0, 3), dtype=np.uint8)

    k_requested = max(1, int(num_colors))

    # Fast exact-palette check for already flat graphics.
    step_check = max(1, opaque_bgr.shape[0] // 100_000)
    unique_bgr = np.unique(opaque_bgr[::step_check], axis=0)
    if unique_bgr.shape[0] <= k_requested:
        centers_bgr = unique_bgr.astype(np.uint8)
        diffs = (
            opaque_bgr.astype(np.float32)[:, None, :]
            - centers_bgr.astype(np.float32)[None, :, :]
        )
        nearest = np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.int32)
        label_map[opaque_mask] = nearest
        return label_map, centers_bgr

    # Map opaque pixels into shadow-damped power-law chroma CIELAB space.
    lab_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab_op = lab_full[opaque_mask]
    opaque_feat = _lab_to_perceptual_features(lab_op)

    # Build a 24x24x24 Lab histogram and weight bins by count**0.42.
    bins = 24
    b0 = np.clip((lab_op[:, 0].astype(np.int32) * bins) // 256, 0, bins - 1)
    b1 = np.clip((lab_op[:, 1].astype(np.int32) * bins) // 256, 0, bins - 1)
    b2 = np.clip((lab_op[:, 2].astype(np.int32) * bins) // 256, 0, bins - 1)
    bin_ids = b0 * (bins * bins) + b1 * bins + b2

    uniq_bins, inv, counts = np.unique(bin_ids, return_inverse=True, return_counts=True)
    bin_feats = np.zeros((len(uniq_bins), 3), dtype=np.float32)
    for ch in range(3):
        bin_feats[:, ch] = np.bincount(inv, weights=opaque_feat[:, ch]) / counts

    # Filter out ultra-tiny anti-aliasing fringe bins when enough bins remain.
    min_bin_px = max(1, int(opaque_feat.shape[0] * 0.00012))
    keep = counts >= min_bin_px
    if int(np.sum(keep)) >= k_requested:
        train_bins = bin_feats[keep]
        train_weights = np.power(counts[keep].astype(np.float64), 0.42)
    else:
        train_bins = bin_feats
        train_weights = np.power(counts.astype(np.float64), 0.42)

    effective_k = min(k_requested, train_bins.shape[0])
    reps = np.maximum(
        1,
        np.rint(train_weights / max(train_weights.sum(), 1e-9) * 40_000).astype(np.int32),
    )
    train_data = np.repeat(train_bins, reps, axis=0).astype(np.float32)
    if train_data.shape[0] < effective_k:
        train_data = opaque_feat[: max(effective_k, min(opaque_feat.shape[0], 40_000))].astype(
            np.float32
        )
        effective_k = min(k_requested, train_data.shape[0])

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, _, centers = cv2.kmeans(
        train_data,
        effective_k,
        None,
        criteria,
        attempts=10,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    # Assign every opaque pixel to its nearest perceptual Lab centroid in chunks.
    centers_f = centers.astype(np.float32)
    n_opaque = opaque_feat.shape[0]
    labels_opaque = np.empty(n_opaque, dtype=np.int32)
    chunk_size = 200_000
    for start in range(0, n_opaque, chunk_size):
        end = min(start + chunk_size, n_opaque)
        chunk = opaque_feat[start:end]
        dists = (
            np.sum(chunk * chunk, axis=1, keepdims=True)
            - 2.0 * (chunk @ centers_f.T)
            + np.sum(centers_f * centers_f, axis=1)[None, :]
        )
        labels_opaque[start:end] = np.argmin(dists, axis=1).astype(np.int32)

    # Use median BGR per cluster for vivid, clean vinyl colors.
    centers_bgr = np.zeros((effective_k, 3), dtype=np.uint8)
    for idx in range(effective_k):
        cluster_pixels = opaque_bgr[labels_opaque == idx]
        if cluster_pixels.shape[0] > 0:
            centers_bgr[idx] = np.median(cluster_pixels, axis=0).astype(np.uint8)

    label_map[opaque_mask] = labels_opaque
    return label_map, centers_bgr


def _outline_preserving_mode_filter(
    label_map: np.ndarray,
    opaque_mask: np.ndarray,
    num_labels: int,
) -> np.ndarray:
    """Remove isolated 1-2px speckles while preserving continuous thin 1px outlines.

    Only pixels with at most 2 matching pixels in their 3x3 neighborhood (isolated
    single dots or 2px pairs) are reassigned to the majority neighbor color.
    Continuous thin outlines (3+ matching pixels in 3x3) remain completely intact.
    """
    if num_labels <= 1 or not np.any(opaque_mask):
        return label_map

    h, w = label_map.shape
    best_counts = np.full((h, w), -1.0, dtype=np.float32)
    best_labels = label_map.copy()
    own_counts = np.zeros((h, w), dtype=np.float32)

    for label_idx in range(num_labels):
        binary = (label_map == label_idx).astype(np.float32)
        counts = cv2.boxFilter(binary, -1, (3, 3), normalize=False)
        is_this = label_map == label_idx
        own_counts[is_this] = counts[is_this]

        better = opaque_mask & (counts > best_counts)
        best_counts[better] = counts[better]
        best_labels[better] = label_idx

    isolated = opaque_mask & (own_counts <= 2.5)
    result = label_map.copy()
    result[isolated] = best_labels[isolated]
    result[~opaque_mask] = -1
    return result


def _detect_recommended_base_hex(
    label_map: np.ndarray,
    centers_bgr: np.ndarray,
) -> Optional[str]:
    """Identify a dark outline/base color suitable for a solid vinyl base silhouette.

    Returns the darkest surviving color if its perceived luminance is below 95
    (dark black/charcoal/navy/dark brown) so Stacked mode can place a solid base
    silhouette underneath non-overlapping colored layers.
    """
    opaque = label_map >= 0
    if not np.any(opaque) or centers_bgr.shape[0] < 2:
        return None

    surviving_labels = np.unique(label_map[opaque])
    darkest_idx = min(surviving_labels, key=lambda idx: _bgr_luminance(centers_bgr[idx]))
    if _bgr_luminance(centers_bgr[darkest_idx]) < 95.0:
        return _bgr_to_hex(centers_bgr[darkest_idx])
    return None


def preprocess_image(
    source: Union[bytes, str, Path],
    num_colors: int = 8,
    smoothing_strength: int = 2,
    auto_remove_bg: bool = False,
    bg_tolerance: int = 32,
    enable_upscale: bool = True,
    upscale_threshold_px: int = 1200,
    max_dimension_px: int = 2400,
) -> PreprocessResult:
    """Run the full preprocessing pipeline on a raster image."""
    bgra = load_image_bgra(source)
    orig_h, orig_w = bgra.shape[:2]

    was_downscaled = False
    was_upscaled = False

    # Guard against excessively large images (e.g. 6000x6000 photos).
    longest_side = max(orig_h, orig_w)
    if longest_side > max_dimension_px:
        scale = max_dimension_px / float(longest_side)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        bgra = cv2.resize(bgra, (new_w, new_h), interpolation=cv2.INTER_AREA)
        was_downscaled = True

    bgr = bgra[:, :, :3]
    alpha = bgra[:, :, 3]
    opaque_mask = alpha >= 128

    # Optional 2x bicubic upscaling when longest side < 1200px.
    h, w = bgr.shape[:2]
    if enable_upscale and max(h, w) < upscale_threshold_px:
        bgr_padded = _pad_transparent_edges(bgr, opaque_mask, radius=4)
        new_w, new_h = w * 2, h * 2
        bgr = cv2.resize(bgr_padded, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        opaque_mask = alpha >= 128
        was_upscaled = True

    # Calibrated edge-preserving denoising via bilateralFilter.
    strength = int(np.clip(smoothing_strength, 0, 10))
    if strength > 0:
        bgr_for_filter = _pad_transparent_edges(bgr, opaque_mask, radius=6)
        if strength <= 3:
            # Gentle denoising that removes JPEG artifacts without blurring outlines.
            diameter = 5
            sigma_color = float(12 + strength * 8)
            sigma_space = float(10 + strength * 6)
        else:
            diameter = 5 + ((strength - 2) // 2) * 2
            sigma_color = float(20 + strength * 10)
            sigma_space = float(16 + strength * 8)
        bgr = cv2.bilateralFilter(bgr_for_filter, diameter, sigma_color, sigma_space)
        if strength >= 8:
            bgr = cv2.bilateralFilter(bgr, diameter, sigma_color, sigma_space)

    # Optional solid background auto-removal using dominant corner color.
    bg_removed_hex: Optional[str] = None
    if auto_remove_bg:
        opaque_mask, bg_removed_hex = _detect_and_remove_solid_background(
            bgr, opaque_mask, tolerance=int(bg_tolerance)
        )

    # Perceptual CIELAB K-Means exclusively on opaque pixels.
    label_map, centers_bgr = _quantize_opaque_pixels(bgr, opaque_mask, num_colors)

    # Clean isolated 1-2px anti-aliasing speckles without eroding thin outlines.
    if centers_bgr.shape[0] > 1:
        label_map = _outline_preserving_mode_filter(
            label_map, opaque_mask, num_labels=centers_bgr.shape[0]
        )

    # Reconstruct clean flat-color RGBA output and solid silhouette mask PNG.
    proc_h, proc_w = label_map.shape
    out_bgra = np.zeros((proc_h, proc_w, 4), dtype=np.uint8)
    final_opaque = label_map >= 0

    hex_colors: list[str] = []
    if np.any(final_opaque) and centers_bgr.shape[0] > 0:
        out_bgra[final_opaque, :3] = centers_bgr[label_map[final_opaque]]
        out_bgra[final_opaque, 3] = 255

        unique_labels, counts = np.unique(label_map[final_opaque], return_counts=True)
        order = np.argsort(-counts)
        seen_hex: set[str] = set()
        for idx in order:
            hex_val = _bgr_to_hex(centers_bgr[unique_labels[idx]])
            if hex_val not in seen_hex:
                seen_hex.add(hex_val)
                hex_colors.append(hex_val)

    recommended_base_hex = _detect_recommended_base_hex(label_map, centers_bgr)

    # Build a crisp black-on-white silhouette PNG for vtracer binary mode.
    sil_bgra = np.full((proc_h, proc_w, 4), 255, dtype=np.uint8)
    sil_bgra[final_opaque] = (0, 0, 0, 255)

    ok_color, encoded_color = cv2.imencode(".png", out_bgra)
    ok_sil, encoded_sil = cv2.imencode(".png", sil_bgra)
    if not ok_color or not ok_sil:
        raise RuntimeError("Failed to encode preprocessed RGBA image as PNG.")

    rgba_image = cv2.cvtColor(out_bgra, cv2.COLOR_BGRA2RGBA)
    return PreprocessResult(
        rgba_image=rgba_image,
        png_bytes=encoded_color.tobytes(),
        silhouette_png_bytes=encoded_sil.tobytes(),
        hex_colors=hex_colors,
        recommended_base_hex=recommended_base_hex,
        original_size=(orig_w, orig_h),
        processed_size=(proc_w, proc_h),
        was_upscaled=was_upscaled,
        was_downscaled=was_downscaled,
        bg_removed_hex=bg_removed_hex,
    )
