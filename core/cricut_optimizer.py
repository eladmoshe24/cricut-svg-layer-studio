"""Cricut Design Space SVG post-processing and optimization.

Handles real-world physical sizing (mm + tight artwork viewBox), physical-size
confetti path removal via svgpathtools, color normalization & palette snapping,
solid base silhouette layering, layer grouping, compound path merging, and
isolated layer preview generation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Optional, Sequence, Tuple

from lxml import etree
from svgpathtools import Path as SvgPath, parse_path

SVG_NS = "http://www.w3.org/2000/svg"
NSMAP = {None: SVG_NS}

_HEX6_RE = re.compile(r"^#([0-9a-fA-F]{6})$")
_HEX3_RE = re.compile(r"^#([0-9a-fA-F]{3})$")
_RGB_RE = re.compile(
    r"^rgb\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)$",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")


@dataclass(frozen=True)
class PathItem:
    """A single validated, transform-baked SVG path ready for grouping."""

    d: str
    fill_hex: str
    width_mm: float
    height_mm: float
    bbox: Tuple[float, float, float, float]  # (xmin, xmax, ymin, ymax)


@dataclass(frozen=True)
class ParsedLayer:
    """Surviving paths grouped under one normalized uppercase #RRGGBB color."""

    hex_color: str
    paths: Tuple[PathItem, ...]
    is_base_layer: bool = False


@dataclass(frozen=True)
class ParsedSVGData:
    """Intermediate parsed and confetti-filtered SVG representation.

    Caching this object in Streamlit allows toggling layer visibility or path
    merging instantaneously without re-parsing paths or re-running vtracer.
    """

    viewbox: Tuple[float, float, float, float]  # (min_x, min_y, width, height)
    width_mm: float
    height_mm: float
    mm_per_svg_unit: float
    layers: Tuple[ParsedLayer, ...]
    confetti_removed: int
    malformed_skipped: int


@dataclass(frozen=True)
class LayerSummary:
    """Per-layer metadata and isolated inline SVG preview for the UI."""

    hex_color: str
    path_count: int
    exported_path_count: int
    included: bool
    isolated_svg_inline: str
    is_base_layer: bool = False


@dataclass(frozen=True)
class OptimizedSVGResult:
    """Final Cricut-ready SVG export and inspection metadata."""

    svg_export: str  # Full XML document for download
    svg_inline: str  # Clean <svg> markup for inline HTML rendering
    layers: Tuple[LayerSummary, ...]
    active_layer_count: int
    total_layer_count: int
    exported_path_count: int
    surviving_path_count: int
    confetti_removed: int
    malformed_skipped: int
    width_cm: float
    height_cm: float
    width_mm: float
    height_mm: float


def normalize_hex_color(raw_color: Optional[str]) -> Optional[str]:
    """Normalize an SVG fill string to uppercase ``#RRGGBB``, or None if invisible."""
    if not raw_color:
        return None
    val = raw_color.strip()
    if not val or val.lower() in ("none", "transparent"):
        return None

    m6 = _HEX6_RE.match(val)
    if m6:
        return f"#{m6.group(1).upper()}"

    m3 = _HEX3_RE.match(val)
    if m3:
        r, g, b = m3.group(1).upper()
        return f"#{r}{r}{g}{g}{b}{b}"

    m_rgb = _RGB_RE.match(val)
    if m_rgb:
        r = int(max(0, min(255, round(float(m_rgb.group(1))))))
        g = int(max(0, min(255, round(float(m_rgb.group(2))))))
        b = int(max(0, min(255, round(float(m_rgb.group(3))))))
        return f"#{r:02X}{g:02X}{b:02X}"

    return None


def _parse_style_dict(style_attr: Optional[str]) -> dict[str, str]:
    """Parse an inline CSS ``style`` attribute into a lowercase-key dictionary."""
    if not style_attr:
        return {}
    result: dict[str, str] = {}
    for decl in style_attr.split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            result[k.strip().lower()] = v.strip()
    return result


def _extract_fill_hex(elem: etree._Element, inherited_fill: Optional[str]) -> Optional[str]:
    """Determine an element's effective normalized fill color."""
    style = _parse_style_dict(elem.get("style"))

    opacity_str = style.get("fill-opacity", elem.get("fill-opacity"))
    if opacity_str is not None:
        try:
            if float(opacity_str) <= 0.0:
                return None
        except ValueError:
            pass

    elem_opacity = style.get("opacity", elem.get("opacity"))
    if elem_opacity is not None:
        try:
            if float(elem_opacity) <= 0.0:
                return None
        except ValueError:
            pass

    raw_fill = style.get("fill", elem.get("fill"))
    if raw_fill is not None:
        return normalize_hex_color(raw_fill)
    return inherited_fill


def _parse_length(attr: Optional[str]) -> Optional[float]:
    """Parse the leading numeric value from an SVG length attribute."""
    if not attr:
        return None
    m = _NUM_RE.search(attr.strip())
    if not m:
        return None
    try:
        val = float(m.group(0))
        return val if math.isfinite(val) and val > 0 else None
    except ValueError:
        return None


def _parse_viewbox(root: etree._Element) -> Optional[Tuple[float, float, float, float]]:
    """Extract (min_x, min_y, width, height) from viewBox or width/height."""
    vb = root.get("viewBox") or root.get("viewbox")
    if vb:
        nums = [float(x) for x in _NUM_RE.findall(vb)]
        if len(nums) == 4 and nums[2] > 0 and nums[3] > 0:
            return (nums[0], nums[1], nums[2], nums[3])

    w = _parse_length(root.get("width"))
    h = _parse_length(root.get("height"))
    if w and h:
        return (0.0, 0.0, w, h)

    return None


def _matmul_2d(
    m1: Tuple[float, float, float, float, float, float],
    m2: Tuple[float, float, float, float, float, float],
) -> Tuple[float, float, float, float, float, float]:
    """Multiply two 2D affine matrices (a, b, c, d, e, f)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _parse_transform_matrix(
    transform_str: Optional[str],
) -> Tuple[float, float, float, float, float, float]:
    """Parse an SVG ``transform`` attribute into a 2D affine matrix (a, b, c, d, e, f)."""
    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    if not transform_str:
        return mat

    for name, args_str in _TRANSFORM_RE.findall(transform_str):
        cmd = name.lower()
        vals = [float(x) for x in _NUM_RE.findall(args_str)]
        if cmd == "translate" and len(vals) >= 1:
            tx = vals[0]
            ty = vals[1] if len(vals) >= 2 else 0.0
            mat = _matmul_2d(mat, (1.0, 0.0, 0.0, 1.0, tx, ty))
        elif cmd == "scale" and len(vals) >= 1:
            sx = vals[0]
            sy = vals[1] if len(vals) >= 2 else sx
            mat = _matmul_2d(mat, (sx, 0.0, 0.0, sy, 0.0, 0.0))
        elif cmd == "rotate" and len(vals) >= 1:
            rad = math.radians(vals[0])
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            if len(vals) >= 3:
                cx, cy = vals[1], vals[2]
                mat = _matmul_2d(mat, (1.0, 0.0, 0.0, 1.0, cx, cy))
                mat = _matmul_2d(mat, (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0))
                mat = _matmul_2d(mat, (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                mat = _matmul_2d(mat, (cos_a, sin_a, -sin_a, cos_a, 0.0, 0.0))
        elif cmd == "matrix" and len(vals) == 6:
            mat = _matmul_2d(mat, tuple(vals))  # type: ignore[arg-type]

    return mat


def _is_identity_matrix(mat: Tuple[float, float, float, float, float, float]) -> bool:
    a, b, c, d, e, f = mat
    return (
        abs(a - 1.0) < 1e-9
        and abs(b) < 1e-9
        and abs(c) < 1e-9
        and abs(d - 1.0) < 1e-9
        and abs(e) < 1e-9
        and abs(f) < 1e-9
    )


def _apply_affine_to_svg_path(
    path: SvgPath,
    mat: Tuple[float, float, float, float, float, float],
) -> SvgPath:
    """Apply an arbitrary 2D affine matrix to an svgpathtools Path."""
    a, b, c, d, e, f = mat
    if abs(a - 1.0) < 1e-9 and abs(b) < 1e-9 and abs(c) < 1e-9 and abs(d - 1.0) < 1e-9:
        return path.translated(complex(e, f))

    import numpy as np
    from svgpathtools import path as spt_path

    tf_matrix = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=float)
    return spt_path.transform(path, tf_matrix)


def _ensure_absolute_leading_moveto(d_str: str) -> str:
    """Ensure a path string starts with uppercase ``M`` so compound merging is safe."""
    stripped = d_str.strip()
    if stripped.startswith("m"):
        return "M" + stripped[1:]
    return stripped


def _collect_raw_paths(
    elem: etree._Element,
    inherited_fill: Optional[str],
    inherited_mat: Tuple[float, float, float, float, float, float],
    out: list[Tuple[str, str, Tuple[float, float, float, float, float, float]]],
    override_fill: Optional[str] = None,
) -> None:
    """Recursively collect (d, fill_hex, affine_matrix) for all <path> elements."""
    tag = etree.QName(elem).localname if isinstance(elem.tag, str) else ""
    if tag in ("defs", "clipPath", "mask", "title", "desc", "metadata"):
        return

    local_mat = _parse_transform_matrix(elem.get("transform"))
    current_mat = _matmul_2d(inherited_mat, local_mat)
    current_fill = override_fill or _extract_fill_hex(elem, inherited_fill)

    if tag == "path":
        d_raw = (elem.get("d") or "").strip()
        if d_raw and current_fill:
            out.append((d_raw, current_fill, current_mat))
        return

    for child in elem:
        _collect_raw_paths(
            child, current_fill, current_mat, out, override_fill=override_fill
        )


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert normalized #RRGGBB string to (R, G, B) integers."""
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _snap_to_palette(
    hex_color: str,
    palette_rgb: Sequence[Tuple[str, Tuple[int, int, int]]],
) -> str:
    """Snap a path's fill color to the nearest exact K-Means palette hex color."""
    if not palette_rgb:
        return hex_color
    r, g, b = _hex_to_rgb(hex_color)
    best_hex = hex_color
    best_dist_sq = 10**9
    for p_hex, (pr, pg, pb) in palette_rgb:
        if p_hex == hex_color:
            return p_hex
        dist_sq = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_hex = p_hex
    return best_hex


def _parse_svg_path_records(
    svg_str: str,
    palette_rgb: Sequence[Tuple[str, Tuple[int, int, int]]],
    override_fill: Optional[str] = None,
    skip_fill: Optional[str] = None,
) -> Tuple[
    Optional[Tuple[float, float, float, float]],
    list[Tuple[str, str, Tuple[float, float, float, float]]],
    int,
]:
    """Parse an SVG string into validated (d, fill_hex, bbox) tuples."""
    parser = etree.XMLParser(recover=True, remove_comments=True, huge_tree=True)
    raw_bytes = svg_str.encode("utf-8") if isinstance(svg_str, str) else svg_str
    root = etree.fromstring(raw_bytes, parser=parser)
    if root is None:
        raise ValueError("Unable to parse SVG XML.")

    collected: list[Tuple[str, str, Tuple[float, float, float, float, float, float]]] = []
    identity = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    _collect_raw_paths(
        root,
        inherited_fill=None,
        inherited_mat=identity,
        out=collected,
        override_fill=override_fill,
    )

    records: list[Tuple[str, str, Tuple[float, float, float, float]]] = []
    malformed = 0

    for d_raw, fill_hex, mat in collected:
        try:
            spt_path = parse_path(d_raw)
            if len(spt_path) == 0:
                malformed += 1
                continue

            if not _is_identity_matrix(mat):
                spt_path = _apply_affine_to_svg_path(spt_path, mat)
                clean_d = _ensure_absolute_leading_moveto(spt_path.d())
            else:
                clean_d = _ensure_absolute_leading_moveto(d_raw)

            xmin, xmax, ymin, ymax = spt_path.bbox()
            if not all(math.isfinite(v) for v in (xmin, xmax, ymin, ymax)):
                malformed += 1
                continue

            final_hex = (
                override_fill
                if override_fill
                else _snap_to_palette(fill_hex, palette_rgb)
            )
            if skip_fill and final_hex == skip_fill:
                continue

            records.append((clean_d, final_hex, (xmin, xmax, ymin, ymax)))
        except Exception:
            malformed += 1
            continue

    return _parse_viewbox(root), records, malformed


def extract_and_filter_paths(
    raw_svg: str,
    target_width_cm: float = 10.0,
    min_detail_mm: float = 0.8,
    palette_hex_colors: Optional[Sequence[str]] = None,
    base_silhouette_svg: Optional[str] = None,
    base_hex_color: Optional[str] = None,
    fit_viewbox_to_artwork: bool = True,
) -> ParsedSVGData:
    """Parse traced SVG(s), compute real-world physical scale, and remove confetti.

    When ``base_silhouette_svg`` and ``base_hex_color`` are provided (Stacked
    Solid-Base mode), the solid base silhouette is placed first as the bottom
    layer, and all remaining non-base cutout color layers are layered cleanly
    on top with zero Z-order overlap conflicts.

    Any path whose bounding box width AND height are both smaller than
    ``min_detail_mm`` is removed and counted in ``confetti_removed``.
    """
    target_width_cm = max(0.1, float(target_width_cm))
    min_detail_mm = max(0.0, float(min_detail_mm))

    palette_rgb: list[Tuple[str, Tuple[int, int, int]]] = []
    if palette_hex_colors:
        for c in palette_hex_colors:
            norm = normalize_hex_color(c)
            if norm:
                palette_rgb.append((norm, _hex_to_rgb(norm)))

    norm_base_hex = normalize_hex_color(base_hex_color) if base_silhouette_svg else None

    base_records: list[Tuple[str, str, Tuple[float, float, float, float]]] = []
    malformed_skipped = 0
    base_vb: Optional[Tuple[float, float, float, float]] = None

    if base_silhouette_svg and norm_base_hex:
        base_vb, base_records, base_malformed = _parse_svg_path_records(
            base_silhouette_svg,
            palette_rgb=(),
            override_fill=norm_base_hex,
        )
        malformed_skipped += base_malformed

    color_vb, color_records, color_malformed = _parse_svg_path_records(
        raw_svg,
        palette_rgb=palette_rgb,
        skip_fill=norm_base_hex if base_records else None,
    )
    malformed_skipped += color_malformed

    all_records = base_records + color_records
    canvas_vb = color_vb or base_vb

    # Compute tight artwork bounds before confetti filtering to get an accurate
    # mm-per-SVG-unit scale even when the original PNG had transparent padding.
    if all_records:
        raw_min_x = min(r[2][0] for r in all_records)
        raw_max_x = max(r[2][1] for r in all_records)
        raw_min_y = min(r[2][2] for r in all_records)
        raw_max_y = max(r[2][3] for r in all_records)
        art_w = max(1e-3, raw_max_x - raw_min_x)
        art_h = max(1e-3, raw_max_y - raw_min_y)
        initial_vb = (raw_min_x, raw_min_y, art_w, art_h) if fit_viewbox_to_artwork else (
            canvas_vb or (raw_min_x, raw_min_y, art_w, art_h)
        )
    else:
        initial_vb = canvas_vb or (0.0, 0.0, 100.0, 100.0)

    width_mm = target_width_cm * 10.0
    mm_per_svg_unit = width_mm / initial_vb[2]

    # Confetti Killer: remove paths where BOTH width and height are < min_detail_mm.
    confetti_removed = 0
    grouped: dict[str, list[PathItem]] = {}

    for clean_d, fill_hex, bbox in all_records:
        xmin, xmax, ymin, ymax = bbox
        path_w_mm = max(0.0, (xmax - xmin) * mm_per_svg_unit)
        path_h_mm = max(0.0, (ymax - ymin) * mm_per_svg_unit)

        if min_detail_mm > 0.0 and path_w_mm < min_detail_mm and path_h_mm < min_detail_mm:
            confetti_removed += 1
            continue

        grouped.setdefault(fill_hex, []).append(
            PathItem(
                d=clean_d,
                fill_hex=fill_hex,
                width_mm=path_w_mm,
                height_mm=path_h_mm,
                bbox=bbox,
            )
        )

    # Recompute tight viewBox on surviving paths so Cricut imports exact target_width_cm
    # even if stray confetti specks sat outside the main artwork.
    surviving_items = [item for items in grouped.values() for item in items]
    if fit_viewbox_to_artwork and surviving_items:
        s_min_x = min(item.bbox[0] for item in surviving_items)
        s_max_x = max(item.bbox[1] for item in surviving_items)
        s_min_y = min(item.bbox[2] for item in surviving_items)
        s_max_y = max(item.bbox[3] for item in surviving_items)
        final_vb = (
            s_min_x,
            s_min_y,
            max(1e-3, s_max_x - s_min_x),
            max(1e-3, s_max_y - s_min_y),
        )
    else:
        final_vb = initial_vb

    final_width_mm = target_width_cm * 10.0
    final_height_mm = final_width_mm * (final_vb[3] / final_vb[2])
    final_mm_per_unit = final_width_mm / final_vb[2]

    layers = tuple(
        ParsedLayer(
            hex_color=color,
            paths=tuple(items),
            is_base_layer=(bool(base_records) and color == norm_base_hex),
        )
        for color, items in grouped.items()
    )

    return ParsedSVGData(
        viewbox=final_vb,
        width_mm=final_width_mm,
        height_mm=final_height_mm,
        mm_per_svg_unit=final_mm_per_unit,
        layers=layers,
        confetti_removed=confetti_removed,
        malformed_skipped=malformed_skipped,
    )


def _format_viewbox(vb: Tuple[float, float, float, float]) -> str:
    return f"{vb[0]:.2f} {vb[1]:.2f} {vb[2]:.2f} {vb[3]:.2f}"


def _build_svg_root(
    viewbox: Tuple[float, float, float, float],
    width_mm: float,
    height_mm: float,
    responsive: bool = False,
) -> etree._Element:
    """Create a standardized SVG root element."""
    attrib = {
        "version": "1.1",
        "viewBox": _format_viewbox(viewbox),
    }
    if responsive:
        attrib["width"] = f"{viewbox[2]:.2f}"
        attrib["height"] = f"{viewbox[3]:.2f}"
        attrib["preserveAspectRatio"] = "xMidYMid meet"
    else:
        attrib["width"] = f"{width_mm:.2f}mm"
        attrib["height"] = f"{height_mm:.2f}mm"

    return etree.Element(f"{{{SVG_NS}}}svg", nsmap=NSMAP, attrib=attrib)


def _append_layer_group(
    parent: etree._Element,
    layer: ParsedLayer,
    merge_paths: bool,
) -> int:
    """Append a color layer group to ``parent`` and return the number of emitted paths."""
    group = etree.SubElement(
        parent,
        f"{{{SVG_NS}}}g",
        attrib={"id": f"Group_{layer.hex_color}"},
    )

    if merge_paths:
        combined_d = " ".join(p.d for p in layer.paths)
        etree.SubElement(
            group,
            f"{{{SVG_NS}}}path",
            attrib={
                "id": f"Layer_{layer.hex_color}",
                "fill": layer.hex_color,
                "stroke": "none",
                "d": combined_d,
            },
        )
        return 1

    for idx, p in enumerate(layer.paths, start=1):
        etree.SubElement(
            group,
            f"{{{SVG_NS}}}path",
            attrib={
                "id": f"Layer_{layer.hex_color}_{idx}",
                "fill": layer.hex_color,
                "stroke": "none",
                "d": p.d,
            },
        )
    return len(layer.paths)


def _build_isolated_layer_svg(
    parsed: ParsedSVGData,
    layer: ParsedLayer,
    merge_paths: bool,
) -> str:
    """Generate a responsive inline SVG preview showing only a single color layer."""
    root = _build_svg_root(
        parsed.viewbox,
        parsed.width_mm,
        parsed.height_mm,
        responsive=True,
    )
    _append_layer_group(root, layer, merge_paths=merge_paths)
    return etree.tostring(root, encoding="unicode")


def build_cricut_svg(
    parsed: ParsedSVGData,
    excluded_colors: Iterable[str] = (),
    merge_paths: bool = True,
) -> OptimizedSVGResult:
    """Assemble the final Cricut-ready SVG and per-layer previews from parsed data."""
    excluded_set = {
        c.strip().upper() for c in excluded_colors if isinstance(c, str) and c.strip()
    }

    export_root = _build_svg_root(
        parsed.viewbox,
        parsed.width_mm,
        parsed.height_mm,
        responsive=False,
    )
    inline_root = _build_svg_root(
        parsed.viewbox,
        parsed.width_mm,
        parsed.height_mm,
        responsive=True,
    )

    layer_summaries: list[LayerSummary] = []
    active_layer_count = 0
    exported_path_count = 0
    surviving_path_count = 0

    for layer in parsed.layers:
        is_included = layer.hex_color not in excluded_set
        isolated_svg = _build_isolated_layer_svg(parsed, layer, merge_paths=merge_paths)

        if is_included:
            emitted = _append_layer_group(export_root, layer, merge_paths=merge_paths)
            _append_layer_group(inline_root, layer, merge_paths=merge_paths)
            active_layer_count += 1
            exported_path_count += emitted
            surviving_path_count += len(layer.paths)
        else:
            emitted = 0

        layer_summaries.append(
            LayerSummary(
                hex_color=layer.hex_color,
                path_count=len(layer.paths),
                exported_path_count=emitted,
                included=is_included,
                isolated_svg_inline=isolated_svg,
                is_base_layer=layer.is_base_layer,
            )
        )

    svg_export = etree.tostring(
        export_root,
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    ).decode("utf-8")
    svg_inline = etree.tostring(inline_root, encoding="unicode")

    return OptimizedSVGResult(
        svg_export=svg_export,
        svg_inline=svg_inline,
        layers=tuple(layer_summaries),
        active_layer_count=active_layer_count,
        total_layer_count=len(parsed.layers),
        exported_path_count=exported_path_count,
        surviving_path_count=surviving_path_count,
        confetti_removed=parsed.confetti_removed,
        malformed_skipped=parsed.malformed_skipped,
        width_cm=parsed.width_mm / 10.0,
        height_cm=parsed.height_mm / 10.0,
        width_mm=parsed.width_mm,
        height_mm=parsed.height_mm,
    )


def cluster_parsed_layers(
    parsed: ParsedSVGData,
    max_colors: int,
) -> ParsedSVGData:
    """Group traced SVG layers down to ``max_colors`` crisp Cricut vinyl layers.

    Uses Hue-Balanced perceptual CIELAB clustering on the traced path colors so
    local fine details (such as TNT red stripes, Creeper tiles, pink blush, or
    turquoise pickaxes) stay distinct instead of being starved by large regions.
    If a solid dark base silhouette layer is present, it is preserved as Layer 0
    and redundant near-black top paths are merged into it.
    """
    import cv2
    import numpy as np
    from core.preprocess import _bgr_to_hex, _lab_to_perceptual_features

    base_layers = [lyr for lyr in parsed.layers if lyr.is_base_layer]
    non_base = [lyr for lyr in parsed.layers if not lyr.is_base_layer]

    # When a dark solid base silhouette is active, drop redundant near-black top
    # paths so outlines/pupils shine cleanly through from the base silhouette.
    if base_layers:
        br, bg, bb = _hex_to_rgb(base_layers[0].hex_color)
        base_lum = 0.299 * br + 0.587 * bg + 0.114 * bb
        if base_lum < 55.0:
            non_base = [
                lyr
                for lyr in non_base
                if (
                    0.299 * _hex_to_rgb(lyr.hex_color)[0]
                    + 0.587 * _hex_to_rgb(lyr.hex_color)[1]
                    + 0.114 * _hex_to_rgb(lyr.hex_color)[2]
                )
                >= 38.0
            ]

    k_rem = max(1, int(max_colors) - len(base_layers))
    if len(non_base) <= k_rem:
        return ParsedSVGData(
            viewbox=parsed.viewbox,
            width_mm=parsed.width_mm,
            height_mm=parsed.height_mm,
            mm_per_svg_unit=parsed.mm_per_svg_unit,
            layers=tuple(base_layers + non_base),
            confetti_removed=parsed.confetti_removed,
            malformed_skipped=parsed.malformed_skipped,
        )

    bgr_list: list[list[int]] = []
    areas: list[float] = []
    for lyr in non_base:
        r, g, b = _hex_to_rgb(lyr.hex_color)
        bgr_list.append([b, g, r])
        areas.append(sum(max(0.05, p.width_mm * p.height_mm) for p in lyr.paths))

    bgr_arr = np.array(bgr_list, dtype=np.uint8)
    lab_arr = cv2.cvtColor(bgr_arr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    feat = _lab_to_perceptual_features(lab_arr)
    area_arr = np.array(areas, dtype=np.float64)

    # Sub-linear area weighting (area**0.35) lets small distinct details
    # (TNT stripes, yellow spark, red tongue, turquoise pickaxe) compete fairly
    # against large backgrounds without letting anti-aliased grey edges steal slots.
    weights = np.power(area_arr, 0.35)
    reps = np.maximum(1, np.rint(weights / max(weights.sum(), 1e-9) * 18_000).astype(np.int32))
    train = np.repeat(feat, reps, axis=0).astype(np.float32)

    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    _, _, centers = cv2.kmeans(
        train,
        k_rem,
        None,
        criteria,
        attempts=12,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    dists = (
        np.sum(feat * feat, axis=1, keepdims=True)
        - 2.0 * (feat @ centers.T)
        + np.sum(centers * centers, axis=1)[None, :]
    )
    assign = np.argmin(dists, axis=1)

    merged_groups: dict[int, list[Tuple[ParsedLayer, float]]] = {}
    for idx, cid in enumerate(assign):
        merged_groups.setdefault(int(cid), []).append((non_base[idx], float(area_arr[idx])))

    sorted_groups = sorted(
        merged_groups.values(),
        key=lambda grp: -sum(a for _, a in grp),
    )

    new_layers: list[ParsedLayer] = list(base_layers)
    hex_to_idx: dict[str, int] = {lyr.hex_color: i for i, lyr in enumerate(new_layers)}

    for grp in sorted_groups:
        g_bgrs = np.array(
            [
                [
                    _hex_to_rgb(lyr.hex_color)[2],
                    _hex_to_rgb(lyr.hex_color)[1],
                    _hex_to_rgb(lyr.hex_color)[0],
                ]
                for lyr, _ in grp
            ],
            dtype=np.float64,
        )
        g_areas = np.array([a for _, a in grp], dtype=np.float64)
        rep_bgr = np.sum(g_bgrs * g_areas[:, None], axis=0) / max(g_areas.sum(), 1e-9)
        rep_hex = _bgr_to_hex(rep_bgr)
        group_paths = tuple(p for lyr, _ in grp for p in lyr.paths)

        if rep_hex in hex_to_idx:
            existing_idx = hex_to_idx[rep_hex]
            existing = new_layers[existing_idx]
            new_layers[existing_idx] = ParsedLayer(
                hex_color=rep_hex,
                paths=existing.paths + group_paths,
                is_base_layer=existing.is_base_layer,
            )
        else:
            hex_to_idx[rep_hex] = len(new_layers)
            new_layers.append(
                ParsedLayer(
                    hex_color=rep_hex,
                    paths=group_paths,
                    is_base_layer=False,
                )
            )

    return ParsedSVGData(
        viewbox=parsed.viewbox,
        width_mm=parsed.width_mm,
        height_mm=parsed.height_mm,
        mm_per_svg_unit=parsed.mm_per_svg_unit,
        layers=tuple(new_layers),
        confetti_removed=parsed.confetti_removed,
        malformed_skipped=parsed.malformed_skipped,
    )


def optimize_svg_for_cricut(
    raw_svg: str,
    target_width_cm: float = 10.0,
    min_detail_mm: float = 0.8,
    excluded_colors: Sequence[str] = (),
    merge_paths: bool = True,
    palette_hex_colors: Optional[Sequence[str]] = None,
    base_silhouette_svg: Optional[str] = None,
    base_hex_color: Optional[str] = None,
    fit_viewbox_to_artwork: bool = True,
    max_colors: Optional[int] = None,
) -> OptimizedSVGResult:
    """Run full Cricut SVG optimization from raw traced SVG string(s)."""
    parsed = extract_and_filter_paths(
        raw_svg=raw_svg,
        target_width_cm=target_width_cm,
        min_detail_mm=min_detail_mm,
        palette_hex_colors=palette_hex_colors,
        base_silhouette_svg=base_silhouette_svg,
        base_hex_color=base_hex_color,
        fit_viewbox_to_artwork=fit_viewbox_to_artwork,
    )
    if max_colors is not None and max_colors > 0:
        parsed = cluster_parsed_layers(parsed, max_colors=max_colors)
    return build_cricut_svg(
        parsed=parsed,
        excluded_colors=excluded_colors,
        merge_paths=merge_paths,
    )


def extract_region_color_areas(
    parsed: ParsedSVGData,
) -> list[Tuple[Tuple[int, int, int], float]]:
    """Return ``((b, g, r), total_area_mm2)`` pairs for every layer in ``parsed``."""
    results: list[Tuple[Tuple[int, int, int], float]] = []
    for lyr in parsed.layers:
        r, g, b = _hex_to_rgb(lyr.hex_color)
        area = sum(max(0.05, p.width_mm * p.height_mm) for p in lyr.paths)
        results.append(((b, g, r), area))
    return results


def render_cutlines_preview_svg(svg_inline: str) -> str:
    """Add Cricut Design Space-style thin dark cut outlines to an inline preview SVG."""
    parser = etree.XMLParser(recover=True, huge_tree=True)
    root = etree.fromstring(svg_inline.encode("utf-8"), parser=parser)
    if root is None:
        return svg_inline

    vb = _parse_viewbox(root)
    stroke_w = max(0.8, (vb[2] / 620.0)) if vb else 1.2
    for path_el in root.findall(f".//{{{SVG_NS}}}path"):
        path_el.set("stroke", "#111827")
        path_el.set("stroke-width", f"{stroke_w:.2f}")
        path_el.set("stroke-linejoin", "round")

    return etree.tostring(root, encoding="unicode")
