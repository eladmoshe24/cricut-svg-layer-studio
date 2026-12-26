"""Image preprocessing pipeline for Cricut SVG Layer Studio.

Handles image loading (preserving alpha), optional 2x bicubic upscaling,
edge-preserving bilateral denoising, alpha/background separation, and
K-Means color quantization with mode filtering.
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
    png_bytes: bytes  # Encoded lossless PNG bytes (RGBA)
    hex_colors: list[str]  # Uppercase #RRGGBB palette sorted by pixel area desc
    original_size: Tuple[int, int]  # (width, height)
    processed_size: Tuple[int, int]  # (width, height)
    was_upscaled: bool
    was_downscaled: bool
    bg_removed_hex: Optional[str] = None


def _bgr_to_hex(bgr: np.ndarray) -> str:
    """Convert a 3-element BGR sequence to an uppercase #RRGGBB string."""
    b, g, r = int(np.clip(round(float(bgr[0])), 0, 255)), int(
        np.clip(round(float(bgr[1])), 0, 255)
    ), int(np.clip(round(float(bgr[2])), 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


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

    # Compute Euclidean distance in BGR space from dominant corner color.
    diff = bgr.astype(np.float32) - dominant_bgr.reshape(1, 1, 3)
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    bg_mask = dist <= float(max(0, tolerance))
    updated_opaque = opaque_mask & (~bg_mask)

    # Guard: if auto-removal would erase the entire image, keep original mask.
    if not np.any(updated_opaque):
        return opaque_mask, None

    return updated_opaque, _bgr_to_hex(dominant_bgr)


def _quantize_opaque_pixels(
    bgr: np.ndarray,
    opaque_mask: np.ndarray,
    num_colors: int,
    max_kmeans_samples: int = 150_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run K-Means clustering exclusively on opaque pixels.

    Returns:
        label_map: HxW int32 array where transparent pixels are -1 and opaque
            pixels are in [0, effective_k - 1].
        centers_bgr: (effective_k, 3) uint8 array of cluster centroid colors.
    """
    h, w = bgr.shape[:2]
    label_map = np.full((h, w), -1, dtype=np.int32)
    opaque_pixels = bgr[opaque_mask]

    if opaque_pixels.shape[0] == 0:
        return label_map, np.zeros((0, 3), dtype=np.uint8)

    k_requested = max(1, int(num_colors))

    # Check unique colors efficiently when image might already be flat.
    sample_check = opaque_pixels
    if opaque_pixels.shape[0] > max_kmeans_samples:
        step = max(1, opaque_pixels.shape[0] // max_kmeans_samples)
        sample_check = opaque_pixels[::step][:max_kmeans_samples]

    unique_colors = np.unique(sample_check, axis=0)
    if unique_colors.shape[0] <= k_requested:
        # Exact palette without needing random initialization.
        centers_bgr = unique_colors.astype(np.uint8)
        diffs = (
            opaque_pixels.astype(np.float32)[:, None, :]
            - centers_bgr.astype(np.float32)[None, :, :]
        )
        nearest = np.argmin(np.sum(diffs * diffs, axis=2), axis=1).astype(np.int32)
        label_map[opaque_mask] = nearest
        return label_map, centers_bgr

    effective_k = min(k_requested, sample_check.shape[0])
    train_data = sample_check.astype(np.float32)

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, train_labels, centers = cv2.kmeans(
        train_data,
        effective_k,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    centers_bgr = np.clip(np.rint(centers), 0, 255).astype(np.uint8)

    if opaque_pixels.shape[0] == train_data.shape[0]:
        labels_opaque = train_labels.ravel().astype(np.int32)
    else:
        # Assign every opaque pixel to its closest K-Means centroid in chunks to bound RAM.
        centers_f = centers.astype(np.float32)
        n_opaque = opaque_pixels.shape[0]
        labels_opaque = np.empty(n_opaque, dtype=np.int32)
        chunk_size = 200_000
        for start in range(0, n_opaque, chunk_size):
            end = min(start + chunk_size, n_opaque)
            chunk = opaque_pixels[start:end].astype(np.float32)
            # Squared Euclidean distance: ||x - c||^2
            dists = (
                np.sum(chunk * chunk, axis=1, keepdims=True)
                - 2.0 * (chunk @ centers_f.T)
                + np.sum(centers_f * centers_f, axis=1)[None, :]
            )
            labels_opaque[start:end] = np.argmin(dists, axis=1).astype(np.int32)

    label_map[opaque_mask] = labels_opaque
    return label_map, centers_bgr


def _mode_filter_labels(
    label_map: np.ndarray,
    opaque_mask: np.ndarray,
    num_labels: int,
    kernel_size: int = 3,
) -> np.ndarray:
    """Apply an exact spatial mode filter on opaque pixels to remove 1-2px speckles.

    Unlike ``cv2.medianBlur`` on categorical label indices, a majority-vote mode
    filter never synthesizes unrelated intermediate color indices at boundaries.
    """
    if num_labels <= 1 or not np.any(opaque_mask):
        return label_map

    h, w = label_map.shape
    best_counts = np.full((h, w), -1.0, dtype=np.float32)
    best_labels = label_map.copy()

    for label_idx in range(num_labels):
        binary = (label_map == label_idx).astype(np.float32)
        counts = cv2.boxFilter(binary, -1, (kernel_size, kernel_size), normalize=False)
        better = opaque_mask & (counts > best_counts)
        best_counts[better] = counts[better]
        best_labels[better] = label_idx

    best_labels[~opaque_mask] = -1
    return best_labels


def preprocess_image(
    source: Union[bytes, str, Path],
    num_colors: int = 5,
    smoothing_strength: int = 5,
    auto_remove_bg: bool = False,
    bg_tolerance: int = 32,
    enable_upscale: bool = True,
    upscale_threshold_px: int = 1200,
    max_dimension_px: int = 2400,
) -> PreprocessResult:
    """Run the full preprocessing pipeline on a raster image.

    Steps:
        1. Load image preserving alpha (``cv2.IMREAD_UNCHANGED``).
        2. Cap extremely large images to ``max_dimension_px`` for responsiveness.
        3. Optionally upscale 2x with ``cv2.INTER_CUBIC`` if longest side < 1200px.
        4. Apply edge-preserving ``cv2.bilateralFilter`` denoising on RGB channels.
        5. Separate transparency (``alpha < 128``) and optionally remove solid
           corner background color within ``bg_tolerance``.
        6. Quantize opaque pixels to ``num_colors`` flat colors via ``cv2.kmeans``.
        7. Clean isolated 1-2px speckles with a 3x3 categorical mode filter.
        8. Emit a clean RGBA PNG and sorted uppercase ``#RRGGBB`` color list.
    """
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
        # Pad RGB into transparent border pixels first so bicubic avoids dark halos.
        bgr_padded = _pad_transparent_edges(bgr, opaque_mask, radius=4)
        new_w, new_h = w * 2, h * 2
        bgr = cv2.resize(bgr_padded, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        opaque_mask = alpha >= 128
        was_upscaled = True

    # Edge-preserving denoising via bilateralFilter.
    strength = int(np.clip(smoothing_strength, 0, 10))
    if strength > 0:
        bgr_for_filter = _pad_transparent_edges(bgr, opaque_mask, radius=6)
        # Scale bilateral parameters smoothly with user strength (1..10).
        diameter = 5 + (strength // 2) * 2  # 5, 7, 9, 11, 13, 15
        sigma_color = float(15 + strength * 12)
        sigma_space = float(15 + strength * 10)
        bgr = cv2.bilateralFilter(bgr_for_filter, diameter, sigma_color, sigma_space)
        if strength >= 7:
            bgr = cv2.bilateralFilter(bgr, diameter, sigma_color, sigma_space)

    # Optional solid background auto-removal using dominant corner color.
    bg_removed_hex: Optional[str] = None
    if auto_remove_bg:
        opaque_mask, bg_removed_hex = _detect_and_remove_solid_background(
            bgr, opaque_mask, tolerance=int(bg_tolerance)
        )

    # Quantize ONLY opaque pixels using K-Means.
    label_map, centers_bgr = _quantize_opaque_pixels(bgr, opaque_mask, num_colors)

    # Remove 1-2px isolated anti-aliasing speckles on the quantized label map.
    if centers_bgr.shape[0] > 1:
        label_map = _mode_filter_labels(
            label_map, opaque_mask, num_labels=centers_bgr.shape[0], kernel_size=3
        )

    # Reconstruct clean flat-color RGBA output.
    proc_h, proc_w = label_map.shape
    out_bgra = np.zeros((proc_h, proc_w, 4), dtype=np.uint8)
    final_opaque = label_map >= 0

    hex_colors: list[str] = []
    if np.any(final_opaque) and centers_bgr.shape[0] > 0:
        out_bgra[final_opaque, :3] = centers_bgr[label_map[final_opaque]]
        out_bgra[final_opaque, 3] = 255

        # Count remaining pixels per cluster and sort largest-area color first.
        unique_labels, counts = np.unique(label_map[final_opaque], return_counts=True)
        order = np.argsort(-counts)
        seen_hex: set[str] = set()
        for idx in order:
            hex_val = _bgr_to_hex(centers_bgr[unique_labels[idx]])
            if hex_val not in seen_hex:
                seen_hex.add(hex_val)
                hex_colors.append(hex_val)

    ok, encoded = cv2.imencode(".png", out_bgra)
    if not ok:
        raise RuntimeError("Failed to encode preprocessed RGBA image as PNG.")

    rgba_image = cv2.cvtColor(out_bgra, cv2.COLOR_BGRA2RGBA)
    return PreprocessResult(
        rgba_image=rgba_image,
        png_bytes=encoded.tobytes(),
        hex_colors=hex_colors,
        original_size=(orig_w, orig_h),
        processed_size=(proc_w, proc_h),
        was_upscaled=was_upscaled,
        was_downscaled=was_downscaled,
        bg_removed_hex=bg_removed_hex,
    )
