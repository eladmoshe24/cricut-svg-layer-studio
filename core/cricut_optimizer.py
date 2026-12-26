"""Cricut Design Space SVG post-processing and optimization.

Handles real-world physical sizing (mm + accurate viewBox), physical-size
confetti path removal via svgpathtools, color normalization, layer grouping,
compound path merging, and isolated layer preview generation.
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


@dataclass(frozen=True)
class ParsedLayer:
    """Surviving paths grouped under one normalized uppercase #RRGGBB color."""

    hex_color: str
    paths: Tuple[PathItem, ...]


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

    tf_matrix = np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=float)
    from svgpathtools import path as spt_path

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
) -> None:
    """Recursively collect (d, fill_hex, affine_matrix) for all <path> elements."""
    tag = etree.QName(elem).localname if isinstance(elem.tag, str) else ""
    if tag in ("defs", "clipPath", "mask", "title", "desc", "metadata"):
        return

    local_mat = _parse_transform_matrix(elem.get("transform"))
    current_mat = _matmul_2d(inherited_mat, local_mat)
    current_fill = _extract_fill_hex(elem, inherited_fill)

    if tag == "path":
        d_raw = (elem.get("d") or "").strip()
        if d_raw and current_fill:
            out.append((d_raw, current_fill, current_mat))
        return

    for child in elem:
        _collect_raw_paths(child, current_fill, current_mat, out)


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


def extract_and_filter_paths(
    raw_svg: str,
    target_width_cm: float = 10.0,
    min_detail_mm: float = 1.5,
    palette_hex_colors: Optional[Sequence[str]] = None,
) -> ParsedSVGData:
    """Parse raw vtracer SVG, apply transforms, compute physical scale, and remove confetti.

    Any path whose bounding box width AND height are both smaller than
    ``min_detail_mm`` is removed and counted in ``confetti_removed``.
    When ``palette_hex_colors`` is supplied, path fill colors are snapped to the
    nearest exact palette color so minor ±1 RGB rounding inside vtracer never
    splits one vinyl color into duplicate layers.
    """
    target_width_cm = max(0.1, float(target_width_cm))
    min_detail_mm = max(0.0, float(min_detail_mm))

    palette_rgb: list[Tuple[str, Tuple[int, int, int]]] = []
    if palette_hex_colors:
        for c in palette_hex_colors:
            norm = normalize_hex_color(c)
            if norm:
                palette_rgb.append((norm, _hex_to_rgb(norm)))

    parser = etree.XMLParser(recover=True, remove_comments=True, huge_tree=True)
    raw_bytes = raw_svg.encode("utf-8") if isinstance(raw_svg, str) else raw_svg
    root = etree.fromstring(raw_bytes, parser=parser)
    if root is None:
        raise ValueError("Unable to parse SVG XML.")

    collected: list[Tuple[str, str, Tuple[float, float, float, float, float, float]]] = []
    identity = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    _collect_raw_paths(root, inherited_fill=None, inherited_mat=identity, out=collected)

    # Parse all paths with svgpathtools first so we have exact geometry & fallback bbox.
    parsed_records: list[Tuple[str, str, Tuple[float, float, float, float]]] = []
    malformed_skipped = 0

    for d_raw, fill_hex, mat in collected:
        try:
            spt_path = parse_path(d_raw)
            if len(spt_path) == 0:
                malformed_skipped += 1
                continue

            if not _is_identity_matrix(mat):
                spt_path = _apply_affine_to_svg_path(spt_path, mat)
                clean_d = _ensure_absolute_leading_moveto(spt_path.d())
            else:
                clean_d = _ensure_absolute_leading_moveto(d_raw)

            xmin, xmax, ymin, ymax = spt_path.bbox()
            if not all(math.isfinite(v) for v in (xmin, xmax, ymin, ymax)):
                malformed_skipped += 1
                continue

            snapped_hex = _snap_to_palette(fill_hex, palette_rgb)
            parsed_records.append((clean_d, snapped_hex, (xmin, xmax, ymin, ymax)))
        except Exception:
            malformed_skipped += 1
            continue

    viewbox = _parse_viewbox(root)
    if viewbox is None:
        if parsed_records:
            min_x = min(r[2][0] for r in parsed_records)
            max_x = max(r[2][1] for r in parsed_records)
            min_y = min(r[2][2] for r in parsed_records)
            max_y = max(r[2][3] for r in parsed_records)
            vb_w = max(1e-3, max_x - min_x)
            vb_h = max(1e-3, max_y - min_y)
            viewbox = (min_x, min_y, vb_w, vb_h)
        else:
            viewbox = (0.0, 0.0, 100.0, 100.0)

    vb_x, vb_y, vb_w, vb_h = viewbox
    width_mm = target_width_cm * 10.0
    height_mm = width_mm * (vb_h / vb_w)
    mm_per_svg_unit = width_mm / vb_w

    # Confetti Killer: remove paths where BOTH width and height are < min_detail_mm.
    confetti_removed = 0
    grouped: dict[str, list[PathItem]] = {}

    for clean_d, fill_hex, (xmin, xmax, ymin, ymax) in parsed_records:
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
            )
        )

    layers = tuple(
        ParsedLayer(hex_color=color, paths=tuple(items))
        for color, items in grouped.items()
    )

    return ParsedSVGData(
        viewbox=(vb_x, vb_y, vb_w, vb_h),
        width_mm=width_mm,
        height_mm=height_mm,
        mm_per_svg_unit=mm_per_svg_unit,
        layers=layers,
        confetti_removed=confetti_removed,
        malformed_skipped=malformed_skipped,
    )


def _format_viewbox(vb: Tuple[float, float, float, float]) -> str:
    return f"{vb[0]:g} {vb[1]:g} {vb[2]:g} {vb[3]:g}"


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
        attrib["width"] = "100%"
        attrib["height"] = "100%"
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


def optimize_svg_for_cricut(
    raw_svg: str,
    target_width_cm: float = 10.0,
    min_detail_mm: float = 1.5,
    excluded_colors: Sequence[str] = (),
    merge_paths: bool = True,
    palette_hex_colors: Optional[Sequence[str]] = None,
) -> OptimizedSVGResult:
    """Run full Cricut SVG optimization from raw vtracer SVG string."""
    parsed = extract_and_filter_paths(
        raw_svg=raw_svg,
        target_width_cm=target_width_cm,
        min_detail_mm=min_detail_mm,
        palette_hex_colors=palette_hex_colors,
    )
    return build_cricut_svg(
        parsed=parsed,
        excluded_colors=excluded_colors,
        merge_paths=merge_paths,
    )
