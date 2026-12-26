"""Vectorization wrapper around vtracer for Cricut SVG Layer Studio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Literal, Optional, Tuple

import vtracer


HierarchicalMode = Literal["stacked", "cutout"]


@dataclass(frozen=True)
class VectorizeSettings:
    """User-configurable parameters for vtracer vectorization."""

    hierarchical: HierarchicalMode = "stacked"
    filter_speckle: int = 4
    corner_threshold: int = 45
    path_precision: int = 3
    length_threshold: float = 2.5
    splice_threshold: int = 35
    color_precision: int = 8
    layer_difference: int = 1


def _empty_svg() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" '
        'width="100" height="100" viewBox="0 0 100 100"></svg>'
    )


def vectorize_png_bytes(
    png_bytes: bytes,
    settings: VectorizeSettings | None = None,
) -> str:
    """Vectorize a preprocessed RGBA PNG into an SVG string via vtracer.

    Writes the RGBA PNG to a temporary file and invokes vtracer in color spline
    mode. Supports both vtracer 0.6.x (``convert_image_to_svg_py``) and
    vtracer >= 1.0 (``Config`` + ``convert_file``).
    """
    if not png_bytes:
        raise ValueError("Cannot vectorize empty PNG bytes.")

    cfg = settings or VectorizeSettings()
    hierarchical = cfg.hierarchical if cfg.hierarchical in ("stacked", "cutout") else "stacked"

    with tempfile.TemporaryDirectory(prefix="cricut_vtracer_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "preprocessed.png"
        output_path = tmp_path / "vectorized.svg"
        input_path.write_bytes(png_bytes)

        if hasattr(vtracer, "convert_image_to_svg_py"):
            vtracer.convert_image_to_svg_py(
                str(input_path),
                str(output_path),
                colormode="color",
                hierarchical=hierarchical,
                mode="spline",
                filter_speckle=int(cfg.filter_speckle),
                color_precision=int(cfg.color_precision),
                layer_difference=int(cfg.layer_difference),
                corner_threshold=int(cfg.corner_threshold),
                length_threshold=float(cfg.length_threshold),
                max_iterations=10,
                splice_threshold=int(cfg.splice_threshold),
                path_precision=int(cfg.path_precision),
            )
        else:
            vt_config = vtracer.Config(
                clustering="color-cluster",
                hierarchical=hierarchical,
                mode="spline",
                filter_speckle=int(cfg.filter_speckle),
                color_precision=int(cfg.color_precision),
                layer_difference=int(cfg.layer_difference),
                corner_threshold=int(cfg.corner_threshold),
                length_threshold=float(cfg.length_threshold),
                max_iterations=10,
                splice_threshold=int(cfg.splice_threshold),
                path_precision=int(cfg.path_precision),
            )
            vtracer.convert_file(str(input_path), str(output_path), config=vt_config)

        if not output_path.exists():
            return _empty_svg()

        return output_path.read_text(encoding="utf-8")


def vectorize_silhouette_png_bytes(
    silhouette_png_bytes: bytes,
    settings: VectorizeSettings | None = None,
) -> str:
    """Vectorize a black-on-white solid silhouette PNG using vtracer binary mode.

    Used in Stacked (Vinyl Layering) mode to generate a single clean base
    silhouette layer placed underneath non-overlapping top color layers.
    """
    if not silhouette_png_bytes:
        raise ValueError("Cannot vectorize empty silhouette PNG bytes.")

    cfg = settings or VectorizeSettings()

    with tempfile.TemporaryDirectory(prefix="cricut_vtracer_base_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / "silhouette.png"
        output_path = tmp_path / "silhouette.svg"
        input_path.write_bytes(silhouette_png_bytes)

        if hasattr(vtracer, "convert_image_to_svg_py"):
            vtracer.convert_image_to_svg_py(
                str(input_path),
                str(output_path),
                colormode="binary",
                hierarchical="stacked",
                mode="spline",
                filter_speckle=int(cfg.filter_speckle),
                corner_threshold=int(cfg.corner_threshold),
                length_threshold=float(cfg.length_threshold),
                max_iterations=10,
                splice_threshold=int(cfg.splice_threshold),
                path_precision=int(cfg.path_precision),
            )
        else:
            vt_config = vtracer.Config(
                clustering="binary",
                hierarchical="stacked",
                mode="spline",
                filter_speckle=int(cfg.filter_speckle),
                corner_threshold=int(cfg.corner_threshold),
                length_threshold=float(cfg.length_threshold),
                max_iterations=10,
                splice_threshold=int(cfg.splice_threshold),
                path_precision=int(cfg.path_precision),
            )
            vtracer.convert_file(str(input_path), str(output_path), config=vt_config)

        if not output_path.exists():
            return _empty_svg()

        return output_path.read_text(encoding="utf-8")


def vectorize_for_cricut(
    png_bytes: bytes,
    silhouette_png_bytes: Optional[bytes] = None,
    use_solid_base: bool = False,
    settings: VectorizeSettings | None = None,
) -> Tuple[str, Optional[str]]:
    """Trace color layers and (optionally) a solid base silhouette for Cricut.

    Always traces color layers in ``cutout`` mode so no two color layers overlap
    or interleave Z-order when merged into Cricut compound paths. When
    ``use_solid_base`` is True, also traces the solid opaque silhouette to serve
    as the bottom vinyl base layer.
    """
    cfg = settings or VectorizeSettings()
    cutout_cfg = VectorizeSettings(
        hierarchical="cutout",
        filter_speckle=cfg.filter_speckle,
        corner_threshold=cfg.corner_threshold,
        path_precision=cfg.path_precision,
        length_threshold=cfg.length_threshold,
        splice_threshold=cfg.splice_threshold,
        color_precision=cfg.color_precision,
        layer_difference=cfg.layer_difference,
    )
    color_svg = vectorize_png_bytes(png_bytes, settings=cutout_cfg)

    base_svg: Optional[str] = None
    if use_solid_base and silhouette_png_bytes:
        base_svg = vectorize_silhouette_png_bytes(silhouette_png_bytes, settings=cutout_cfg)

    return color_svg, base_svg
