"""Vectorization wrapper around vtracer for Cricut SVG Layer Studio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Literal

import vtracer


HierarchicalMode = Literal["stacked", "cutout"]


@dataclass(frozen=True)
class VectorizeSettings:
    """User-configurable parameters for vtracer vectorization."""

    hierarchical: HierarchicalMode = "stacked"
    filter_speckle: int = 8
    corner_threshold: int = 60
    path_precision: int = 3
    length_threshold: float = 4.0
    splice_threshold: int = 45
    color_precision: int = 8
    layer_difference: int = 1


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
            # vtracer 0.6.x API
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
            # vtracer >= 1.0 API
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
            return (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<svg version="1.1" xmlns="http://www.w3.org/2000/svg" '
                'width="100" height="100" viewBox="0 0 100 100"></svg>'
            )

        return output_path.read_text(encoding="utf-8")
