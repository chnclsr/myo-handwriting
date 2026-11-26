"""Recursive 2D LaTeX Math AST parser, causal stroke composer, vector diagrams, and A4 page layout."""

from dataclasses import dataclass, field
import numpy as np

from allograph_engine import (
    AllographProvider,
    HumanStyleAllographProvider,
    StrokeSpec,
    TimedTrajectory,
    eval_catmull_rom,
    plan_air_travel,
    resample_human_stroke,
)


# ---------------------------------------------------------------------------
# 1. Recursive-Descent LaTeX Math AST
# ---------------------------------------------------------------------------

class MathNode:
    """Base AST node for 2D mathematical expressions."""


@dataclass
class SeqNode(MathNode):
    items: list[MathNode] = field(default_factory=list)


@dataclass
class SymbolNode(MathNode):
    name: str


@dataclass
class SpaceNode(MathNode):
    em_width: float = 0.35


@dataclass
class FracNode(MathNode):
    num: MathNode
    den: MathNode


@dataclass
class SqrtNode(MathNode):
    content: MathNode


@dataclass
class SupSubNode(MathNode):
    base: MathNode
    sup: MathNode | None = None
    sub: MathNode | None = None


@dataclass
class CancelNode(MathNode):
    content: MathNode


@dataclass
class BoxNode(MathNode):
    content: MathNode


@dataclass
class GroupNode(MathNode):
    open_ch: str
    content: MathNode
    close_ch: str


class _LatexParser:
    """Clean recursive-descent parser for math expressions with fractions, roots, scripts, cancellations, boxes."""

    def __init__(self, src: str):
        # Normalize common ASCII shorthands into LaTeX commands
        cleaned = (
            src.replace("=>", r"\implies ")
            .replace("->", r"\to ")
            .replace("!=", r"\neq ")
            .replace("<=", r"\le ")
            .replace(">=", r"\ge ")
        )
        self.s = cleaned
        self.n = len(cleaned)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.s[self.pos].isspace():
            self.pos += 1

    def parse(self) -> MathNode:
        return self._parse_seq(stop_chars=set())

    def _parse_seq(self, stop_chars: set[str], stop_right: bool = False) -> MathNode:
        items: list[MathNode] = []
        while self.pos < self.n:
            if self.s[self.pos].isspace():
                # Preserve spacing around operators or words
                self._skip_ws()
                if items and not isinstance(items[-1], SpaceNode):
                    items.append(SpaceNode(0.22))
                continue
            ch = self.s[self.pos]
            if ch in stop_chars:
                break
            if stop_right and self.s.startswith(r"\right", self.pos):
                break
            atom = self._parse_atom_with_scripts()
            if atom is not None:
                items.append(atom)
        # Trim trailing SpaceNode
        while items and isinstance(items[-1], SpaceNode):
            items.pop()
        while items and isinstance(items[0], SpaceNode):
            items.pop(0)
        if len(items) == 1:
            return items[0]
        return SeqNode(items)

    def _parse_group_or_atom(self) -> MathNode:
        self._skip_ws()
        if self.pos >= self.n:
            return SeqNode([])
        if self.s[self.pos] == "{":
            self.pos += 1
            inner = self._parse_seq(stop_chars={"}"})
            if self.pos < self.n and self.s[self.pos] == "}":
                self.pos += 1
            return inner
        return self._parse_atom()

    def _parse_atom_with_scripts(self) -> MathNode | None:
        base = self._parse_atom()
        if base is None:
            return None
        sup: MathNode | None = None
        sub: MathNode | None = None
        while self.pos < self.n:
            self._skip_ws()
            if self.pos < self.n and self.s[self.pos] == "^":
                self.pos += 1
                sup = self._parse_group_or_atom()
            elif self.pos < self.n and self.s[self.pos] == "_":
                self.pos += 1
                sub = self._parse_group_or_atom()
            else:
                break
        if sup is not None or sub is not None:
            return SupSubNode(base=base, sup=sup, sub=sub)
        return base

    def _read_cmd(self) -> str:
        self.pos += 1  # skip '\'
        if self.pos >= self.n:
            return ""
        if not self.s[self.pos].isalpha():
            ch = self.s[self.pos]
            self.pos += 1
            return ch
        start = self.pos
        while self.pos < self.n and self.s[self.pos].isalpha():
            self.pos += 1
        return self.s[start:self.pos]

    def _parse_atom(self) -> MathNode | None:
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self.s[self.pos]

        if ch == "{":
            self.pos += 1
            inner = self._parse_seq(stop_chars={"}"})
            if self.pos < self.n and self.s[self.pos] == "}":
                self.pos += 1
            return inner

        if ch == "\\":
            cmd = self._read_cmd()
            if cmd == "frac":
                num = self._parse_group_or_atom()
                den = self._parse_group_or_atom()
                return FracNode(num=num, den=den)
            if cmd == "sqrt":
                content = self._parse_group_or_atom()
                return SqrtNode(content=content)
            if cmd == "cancel":
                content = self._parse_group_or_atom()
                return CancelNode(content=content)
            if cmd == "boxed":
                content = self._parse_group_or_atom()
                return BoxNode(content=content)
            if cmd == "text":
                # Read raw braced text preserving spaces cleanly
                self._skip_ws()
                if self.pos < self.n and self.s[self.pos] == "{":
                    self.pos += 1
                    txt_items: list[MathNode] = []
                    while self.pos < self.n and self.s[self.pos] != "}":
                        c = self.s[self.pos]
                        self.pos += 1
                        if c == " ":
                            txt_items.append(SpaceNode(0.35))
                        else:
                            txt_items.append(SymbolNode(c))
                    if self.pos < self.n and self.s[self.pos] == "}":
                        self.pos += 1
                    return SeqNode(txt_items)
                return SeqNode([])
            if cmd == "left":
                self._skip_ws()
                open_ch = self.s[self.pos] if self.pos < self.n else "("
                self.pos += 1
                inner = self._parse_seq(stop_chars=set(), stop_right=True)
                close_ch = ")"
                if self.s.startswith(r"\right", self.pos):
                    self.pos += 6
                    self._skip_ws()
                    if self.pos < self.n:
                        close_ch = self.s[self.pos]
                        self.pos += 1
                return GroupNode(open_ch=open_ch, content=inner, close_ch=close_ch)
            if cmd in (",", ";", " "):
                return SpaceNode(0.28 if cmd == "," else 0.42)
            if cmd == "quad":
                return SpaceNode(0.75)
            return SymbolNode(cmd)

        self.pos += 1
        return SymbolNode(ch)


def parse_latex_math(expr: str) -> MathNode:
    """Parse a LaTeX math string into a hierarchical 2D MathNode AST."""
    return _LatexParser(expr).parse()


# ---------------------------------------------------------------------------
# 2. 2D Spatial Box Measurement & Causal Stroke Emission
# ---------------------------------------------------------------------------

@dataclass
class BoxMetrics:
    width: float
    ascent: float
    descent: float


@dataclass
class WorldStroke:
    """A single pen-down curve in physical world XY coordinates (meters)."""

    points_xy: np.ndarray  # (M, 2)
    speed_scale: float = 1.0
    pressure_scale: float = 1.0


@dataclass
class _CompiledGlyph:
    strokes: list[StrokeSpec]
    advance: float
    ascent: float
    descent: float


_MATH_AXIS = 0.38
_FRAC_SCALE = 0.72
_FRAC_GAP = 0.16
_SCRIPT_SCALE = 0.58


def _measure_and_compile(
    node: MathNode,
    provider: AllographProvider,
    rng: np.random.Generator,
    cache: dict[int, tuple[BoxMetrics, object]],
) -> BoxMetrics:
    """Recursively sample allograph instances, measure 2D bounding boxes, and cache them."""
    nid = id(node)
    if isinstance(node, SpaceNode):
        m = BoxMetrics(width=node.em_width, ascent=0.6, descent=0.0)
        cache[nid] = (m, None)
        return m

    if isinstance(node, SymbolNode):
        strokes, adv = provider.get_glyph(node.name, rng)
        asc, desc = 0.95, 0.05
        if strokes:
            ys = np.concatenate([sp.points[:, 1] for sp in strokes])
            asc = max(0.75, float(np.max(ys)))
            desc = max(0.05, float(-np.min(ys)))
        m = BoxMetrics(width=adv, ascent=asc, descent=desc)
        cache[nid] = (m, _CompiledGlyph(strokes=strokes, advance=adv, ascent=asc, descent=desc))
        return m

    if isinstance(node, SeqNode):
        total_w = 0.0
        max_asc, max_desc = 0.75, 0.05
        for idx, item in enumerate(node.items):
            bm = _measure_and_compile(item, provider, rng, cache)
            total_w += bm.width
            if idx + 1 < len(node.items) and not isinstance(item, SpaceNode) and not isinstance(node.items[idx + 1], SpaceNode):
                total_w += 0.06
            max_asc = max(max_asc, bm.ascent)
            max_desc = max(max_desc, bm.descent)
        m = BoxMetrics(width=total_w, ascent=max_asc, descent=max_desc)
        cache[nid] = (m, None)
        return m

    if isinstance(node, FracNode):
        bm_n = _measure_and_compile(node.num, provider, rng, cache)
        bm_d = _measure_and_compile(node.den, provider, rng, cache)
        s = _FRAC_SCALE
        w = max(bm_n.width, bm_d.width) * s + 0.30
        asc = _MATH_AXIS + _FRAC_GAP + s * (bm_n.descent + bm_n.ascent)
        desc = max(0.05, s * (bm_d.ascent + bm_d.descent) + _FRAC_GAP - _MATH_AXIS)
        m = BoxMetrics(width=w, ascent=asc, descent=desc)
        cache[nid] = (m, None)
        return m

    if isinstance(node, SqrtNode):
        bm_c = _measure_and_compile(node.content, provider, rng, cache)
        rad_w = 0.50
        w = rad_w + 0.10 + bm_c.width + 0.14
        asc = max(1.06, bm_c.ascent + 0.24)
        desc = max(0.08, bm_c.descent)
        m = BoxMetrics(width=w, ascent=asc, descent=desc)
        cache[nid] = (m, None)
        return m

    if isinstance(node, SupSubNode):
        bm_b = _measure_and_compile(node.base, provider, rng, cache)
        s = _SCRIPT_SCALE
        ext_w = 0.0
        asc, desc = bm_b.ascent, bm_b.descent
        if node.sup is not None:
            bm_sup = _measure_and_compile(node.sup, provider, rng, cache)
            sup_y = max(bm_b.ascent * 0.58, 0.56)
            ext_w = max(ext_w, s * bm_sup.width + 0.04)
            asc = max(asc, sup_y + s * bm_sup.ascent)
        if node.sub is not None:
            bm_sub = _measure_and_compile(node.sub, provider, rng, cache)
            sub_y = -0.22
            ext_w = max(ext_w, s * bm_sub.width + 0.04)
            desc = max(desc, -(sub_y - s * bm_sub.descent))
        m = BoxMetrics(width=bm_b.width + ext_w, ascent=asc, descent=desc)
        cache[nid] = (m, None)
        return m

    if isinstance(node, CancelNode):
        bm_c = _measure_and_compile(node.content, provider, rng, cache)
        m = BoxMetrics(width=bm_c.width + 0.08, ascent=bm_c.ascent + 0.06, descent=bm_c.descent + 0.06)
        cache[nid] = (m, None)
        return m

    if isinstance(node, BoxNode):
        bm_c = _measure_and_compile(node.content, provider, rng, cache)
        pad_x, pad_y = 0.30, 0.22
        m = BoxMetrics(width=bm_c.width + 2.0 * pad_x, ascent=bm_c.ascent + pad_y, descent=bm_c.descent + pad_y)
        cache[nid] = (m, None)
        return m

    if isinstance(node, GroupNode):
        bm_c = _measure_and_compile(node.content, provider, rng, cache)
        dl_strokes, dl_w = provider.get_glyph(node.open_ch, rng)
        dr_strokes, dr_w = provider.get_glyph(node.close_ch, rng)
        h_scale = max(1.0, (bm_c.ascent + bm_c.descent + 0.14) / 1.15)
        w = dl_w + 0.08 + bm_c.width + 0.08 + dr_w
        m = BoxMetrics(width=w, ascent=max(1.02, bm_c.ascent + 0.08), descent=max(0.14, bm_c.descent + 0.08))
        cache[nid] = (m, (dl_strokes, dl_w, dr_strokes, dr_w, h_scale))
        return m

    m = BoxMetrics(width=0.5, ascent=0.9, descent=0.05)
    cache[nid] = (m, None)
    return m


def _emit_strokes(
    node: MathNode,
    x0: float,
    y0: float,
    scale_m: float,
    cache: dict[int, tuple[BoxMetrics, object]],
    rng: np.random.Generator,
    out_strokes: list[WorldStroke],
) -> None:
    """Emit smooth physical-world XY strokes in causal human writing order."""
    nid = id(node)
    bm, payload = cache[nid]

    if isinstance(node, SpaceNode):
        return

    if isinstance(node, SymbolNode):
        cg: _CompiledGlyph = payload  # type: ignore[assignment]
        for sp in cg.strokes:
            curve = eval_catmull_rom(sp.points, cusps=sp.cusps, samples_per_seg=12)
            world_xy = np.column_stack([x0 + curve[:, 0] * scale_m, y0 + curve[:, 1] * scale_m])
            out_strokes.append(WorldStroke(world_xy, speed_scale=sp.speed_scale, pressure_scale=sp.pressure_scale))
        return

    if isinstance(node, SeqNode):
        cx = x0
        for idx, item in enumerate(node.items):
            item_bm, _ = cache[id(item)]
            _emit_strokes(item, cx, y0, scale_m, cache, rng, out_strokes)
            cx += item_bm.width * scale_m
            if idx + 1 < len(node.items) and not isinstance(item, SpaceNode) and not isinstance(node.items[idx + 1], SpaceNode):
                cx += 0.06 * scale_m
        return

    if isinstance(node, FracNode):
        s = _FRAC_SCALE
        sub_scale = scale_m * s
        bm_n, _ = cache[id(node.num)]
        bm_d, _ = cache[id(node.den)]
        total_w = bm.width * scale_m

        # 1. Numerator centered above bar
        num_x = x0 + 0.5 * (total_w - bm_n.width * sub_scale)
        num_y = y0 + (_MATH_AXIS + _FRAC_GAP + s * bm_n.descent) * scale_m
        _emit_strokes(node.num, num_x, num_y, sub_scale, cache, rng, out_strokes)

        # 2. Horizontal fraction bar left-to-right with subtle organic bow
        bar_y = y0 + _MATH_AXIS * scale_m
        bx0 = x0 + 0.04 * scale_m
        bx1 = x0 + total_w - 0.04 * scale_m
        mid_y = bar_y + float(rng.normal(0.0, 0.015)) * scale_m
        bar_pts = np.array([[bx0, bar_y], [0.5 * (bx0 + bx1), mid_y], [bx1, bar_y + float(rng.normal(0.0, 0.01)) * scale_m]])
        bar_curve = eval_catmull_rom(bar_pts, samples_per_seg=10)
        out_strokes.append(WorldStroke(bar_curve, speed_scale=1.10, pressure_scale=0.95))

        # 3. Denominator centered below bar
        den_x = x0 + 0.5 * (total_w - bm_d.width * sub_scale)
        den_y = y0 + (_MATH_AXIS - _FRAC_GAP - s * bm_d.ascent) * scale_m
        _emit_strokes(node.den, den_x, den_y, sub_scale, cache, rng, out_strokes)
        return

    if isinstance(node, SqrtNode):
        bm_c, _ = cache[id(node.content)]
        rad_w = 0.50
        bar_y_em = bm.ascent - 0.04
        end_x_em = rad_w + 0.10 + bm_c.width + 0.10
        # 1. Draw radical check + dynamic overbar spanning content width
        rad_ctrl = np.array([
            [0.02, 0.36],
            [0.14, 0.42],
            [0.27, -0.04],
            [rad_w, bar_y_em],
            [0.5 * (rad_w + end_x_em), bar_y_em + float(rng.normal(0.0, 0.01))],
            [end_x_em, bar_y_em],
        ])
        rad_curve = eval_catmull_rom(rad_ctrl, cusps=(1, 2, 3), samples_per_seg=12)
        world_rad = np.column_stack([x0 + rad_curve[:, 0] * scale_m, y0 + rad_curve[:, 1] * scale_m])
        out_strokes.append(WorldStroke(world_rad, speed_scale=0.95, pressure_scale=1.0))

        # 2. Write content inside radical
        _emit_strokes(node.content, x0 + (rad_w + 0.10) * scale_m, y0, scale_m, cache, rng, out_strokes)
        return

    if isinstance(node, SupSubNode):
        bm_b, _ = cache[id(node.base)]
        _emit_strokes(node.base, x0, y0, scale_m, cache, rng, out_strokes)
        sx0 = x0 + (bm_b.width + 0.04) * scale_m
        sub_scale = scale_m * _SCRIPT_SCALE
        if node.sup is not None:
            sup_y = y0 + max(bm_b.ascent * 0.58, 0.56) * scale_m
            _emit_strokes(node.sup, sx0, sup_y, sub_scale, cache, rng, out_strokes)
        if node.sub is not None:
            sub_y = y0 - 0.22 * scale_m
            _emit_strokes(node.sub, sx0, sub_y, sub_scale, cache, rng, out_strokes)
        return

    if isinstance(node, CancelNode):
        bm_c, _ = cache[id(node.content)]
        _emit_strokes(node.content, x0 + 0.04 * scale_m, y0, scale_m, cache, rng, out_strokes)
        slash_ctrl = np.array([
            [x0, y0 - (bm_c.descent + 0.04) * scale_m],
            [x0 + (bm_c.width + 0.08) * scale_m, y0 + (bm_c.ascent + 0.04) * scale_m],
        ])
        out_strokes.append(WorldStroke(eval_catmull_rom(slash_ctrl, samples_per_seg=10), speed_scale=1.15, pressure_scale=1.05))
        return

    if isinstance(node, BoxNode):
        bm_c, _ = cache[id(node.content)]
        pad_x, pad_y = 0.30 * scale_m, 0.22 * scale_m
        _emit_strokes(node.content, x0 + pad_x, y0, scale_m, cache, rng, out_strokes)
        bx0 = x0
        bx1 = x0 + bm.width * scale_m
        by0 = y0 - (bm_c.descent + 0.22) * scale_m
        by1 = y0 + (bm_c.ascent + 0.22) * scale_m
        # 4 organic hand-drawn box edges (top, right, bottom, left)
        edges = [
            np.array([[bx0, by1], [0.5 * (bx0 + bx1), by1 + 0.015 * scale_m], [bx1, by1]]),
            np.array([[bx1, by1], [bx1 + 0.01 * scale_m, 0.5 * (by0 + by1)], [bx1, by0]]),
            np.array([[bx1, by0], [0.5 * (bx0 + bx1), by0 - 0.015 * scale_m], [bx0, by0]]),
            np.array([[bx0, by0], [bx0 - 0.01 * scale_m, 0.5 * (by0 + by1)], [bx0, by1]]),
        ]
        for ed in edges:
            out_strokes.append(WorldStroke(eval_catmull_rom(ed, samples_per_seg=10), speed_scale=1.05, pressure_scale=1.05))
        return

    if isinstance(node, GroupNode):
        dl_strokes, dl_w, dr_strokes, dr_w, h_scale = payload  # type: ignore[misc]
        bm_c, _ = cache[id(node.content)]
        mid_y = y0 + 0.5 * (bm_c.ascent - bm_c.descent) * scale_m
        for sp in dl_strokes:
            c = eval_catmull_rom(sp.points, cusps=sp.cusps, samples_per_seg=12)
            cy = (c[:, 1] - 0.44) * h_scale * scale_m + mid_y
            cx = x0 + c[:, 0] * scale_m
            out_strokes.append(WorldStroke(np.column_stack([cx, cy])))
        _emit_strokes(node.content, x0 + (dl_w + 0.08) * scale_m, y0, scale_m, cache, rng, out_strokes)
        rx0 = x0 + (dl_w + 0.16 + bm_c.width) * scale_m
        for sp in dr_strokes:
            c = eval_catmull_rom(sp.points, cusps=sp.cusps, samples_per_seg=12)
            cy = (c[:, 1] - 0.44) * h_scale * scale_m + mid_y
            cx = rx0 + c[:, 0] * scale_m
            out_strokes.append(WorldStroke(np.column_stack([cx, cy])))


# ---------------------------------------------------------------------------
# 3. Vector Diagram Primitives
# ---------------------------------------------------------------------------

@dataclass
class DiagramSpec:
    """Declarative specification for a pure vector hand-sketched helper diagram."""

    x_range: tuple[float, float]
    y_range: tuple[float, float]
    curves: list[np.ndarray] = field(default_factory=list)  # list of (K, 2) data coords
    dots: list[tuple[float, float, str]] = field(default_factory=list)  # (x, y, label_latex)
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=list)
    x_label: str = "x"
    y_label: str = "y"


def compose_diagram(
    spec: DiagramSpec,
    box_xy: tuple[float, float, float, float],  # (xmin, ymin, xmax, ymax) in meters
    provider: AllographProvider,
    rng: np.random.Generator,
) -> list[WorldStroke]:
    """Convert a DiagramSpec into natural hand-sketched WorldStrokes inside box_xy."""
    x0, y0, x1, y1 = box_xy
    dx_min, dx_max = spec.x_range
    dy_min, dy_max = spec.y_range

    def to_world(pt: np.ndarray) -> np.ndarray:
        u = (pt[..., 0] - dx_min) / max(dx_max - dx_min, 1e-6)
        v = (pt[..., 1] - dy_min) / max(dy_max - dy_min, 1e-6)
        wx = x0 + u * (x1 - x0)
        wy = y0 + v * (y1 - y0)
        return np.stack([wx, wy], axis=-1)

    strokes: list[WorldStroke] = []

    # Coordinate axes (drawn if 0 lies inside or near ranges)
    ax_y = float(np.clip(0.0, dy_min, dy_max))
    ax_x = float(np.clip(0.0, dx_min, dx_max))

    # X axis + arrowhead
    p_xl = to_world(np.array([dx_min, ax_y]))
    p_xr = to_world(np.array([dx_max, ax_y]))
    strokes.append(WorldStroke(eval_catmull_rom(np.array([p_xl, p_xr]), samples_per_seg=12), speed_scale=1.15))
    strokes.append(WorldStroke(np.array([p_xr + [-0.0025, 0.0018], p_xr, p_xr + [-0.0025, -0.0018]]), speed_scale=0.9))

    # Y axis + arrowhead
    p_yb = to_world(np.array([ax_x, dy_min]))
    p_yt = to_world(np.array([ax_x, dy_max]))
    strokes.append(WorldStroke(eval_catmull_rom(np.array([p_yb, p_yt]), samples_per_seg=12), speed_scale=1.15))
    strokes.append(WorldStroke(np.array([p_yt + [-0.0018, -0.0025], p_yt, p_yt + [0.0018, -0.0025]]), speed_scale=0.9))

    # Axis labels (offset cleanly clear of arrowheads)
    lbl_scale = 0.0052
    for lbl, pos in ((spec.x_label, p_xr + [-0.0035, -0.0072]), (spec.y_label, p_yt + [0.0045, -0.0035])):
        if lbl:
            ast = parse_latex_math(lbl)
            c_map: dict[int, tuple[BoxMetrics, object]] = {}
            _measure_and_compile(ast, provider, rng, c_map)
            _emit_strokes(ast, float(pos[0]), float(pos[1]), lbl_scale, c_map, rng, strokes)

    # Arbitrary line segments (e.g. geometry triangles)
    for seg_a, seg_b in spec.segments:
        wa = to_world(np.asarray(seg_a, dtype=float))
        wb = to_world(np.asarray(seg_b, dtype=float))
        strokes.append(WorldStroke(eval_catmull_rom(np.array([wa, wb]), samples_per_seg=12), speed_scale=1.05))

    # Smooth curves (e.g. parabola)
    for curve_pts in spec.curves:
        w_curve = to_world(np.asarray(curve_pts, dtype=float))
        strokes.append(WorldStroke(w_curve, speed_scale=0.95, pressure_scale=1.05))

    # Marked dots (roots / vertices) + small hand-written labels
    for px, py, lbl in spec.dots:
        wp = to_world(np.array([px, py]))
        # Small tick & dot
        ang = np.linspace(0.0, 2.0 * np.pi, 14)
        r = 0.0011
        dot_pts = np.column_stack([wp[0] + r * np.cos(ang), wp[1] + r * np.sin(ang)])
        strokes.append(WorldStroke(dot_pts, speed_scale=0.75, pressure_scale=1.1))
        if lbl:
            ast = parse_latex_math(lbl)
            c_map = {}
            _measure_and_compile(ast, provider, rng, c_map)
            _emit_strokes(ast, float(wp[0] - 0.0015), float(wp[1] - 0.0065), lbl_scale, c_map, rng, strokes)

    return strokes


# ---------------------------------------------------------------------------
# 4. Spatial Page Manager
# ---------------------------------------------------------------------------

class PageComposer:
    """Composes 2D math derivations and vector diagrams onto a landscape A4 sheet."""

    def __init__(
        self,
        paper_pos: np.ndarray,
        dt: float = 0.002,
        provider: AllographProvider | None = None,
        seed: int = 42,
    ):
        self.paper_pos = np.asarray(paper_pos, dtype=float)
        self.dt = float(dt)
        self.provider = provider or HumanStyleAllographProvider()
        self.rng = np.random.default_rng(seed)

    def compose(
        self,
        latex_lines: list[str],
        diagram: DiagramSpec | None = None,
        char_h: float = 0.010,
        start_hover_z: float = 0.004,
        thinking_pause_s: float = 0.24,
    ) -> TimedTrajectory:
        """Compile math steps and optional right-column diagram into a 500 Hz 3D trajectory."""
        px, py, pz = self.paper_pos
        left_x = px - 0.095 if diagram is not None else px - 0.085  # ~0.005 m
        top_y = py + 0.048  # -0.372 m (leaves top band [-0.345, -0.320] for printed question!)
        max_left_col_w = 0.128 if diagram is not None else 0.185

        all_strokes: list[tuple[WorldStroke, float]] = []  # (stroke, pause_before_s)
        cur_y = top_y

        for line_idx, expr in enumerate(latex_lines):
            ast = parse_latex_math(expr)
            cache: dict[int, tuple[BoxMetrics, object]] = {}
            bm = _measure_and_compile(ast, self.provider, self.rng, cache)

            # Auto-shrink slightly if a wide fraction step exceeds left column budget
            line_scale = char_h
            if bm.width * line_scale > max_left_col_w:
                line_scale = max(0.0068, max_left_col_w / max(bm.width, 1e-6))

            if line_idx > 0:
                # Advance downward enough to clear previous descent + current ascent
                cur_y -= max(0.016, bm.ascent * line_scale + 0.007)

            # Subtle organic human margin & baseline slant (~0.4 deg)
            margin_jitter = float(self.rng.normal(0.0, 0.0008))
            line_slant = float(self.rng.normal(-0.006, 0.003))  # rad
            line_x = left_x + margin_jitter

            line_strokes: list[WorldStroke] = []
            _emit_strokes(ast, line_x, cur_y, line_scale, cache, self.rng, line_strokes)

            # Apply gentle line-level baseline slant around (line_x, cur_y)
            c_sl, s_sl = np.cos(line_slant), np.sin(line_slant)
            for s_idx, ws in enumerate(line_strokes):
                rel = ws.points_xy - np.array([line_x, cur_y])
                rot = np.column_stack([rel[:, 0] * c_sl - rel[:, 1] * s_sl, rel[:, 0] * s_sl + rel[:, 1] * c_sl])
                ws.points_xy = rot + np.array([line_x, cur_y])
                pause = thinking_pause_s if (line_idx > 0 and s_idx == 0) else 0.0
                all_strokes.append((ws, pause))

            # Advance below line's descent
            cur_y -= max(0.003, bm.descent * line_scale + 0.004)

        if diagram is not None:
            diag_box = (px + 0.044, py - 0.045, px + 0.105, py + 0.045)  # x: [0.144, 0.205], y: [-0.465, -0.375]
            diag_strokes = compose_diagram(diagram, diag_box, self.provider, self.rng)
            for d_idx, ws in enumerate(diag_strokes):
                all_strokes.append((ws, thinking_pause_s if d_idx == 0 else 0.0))

        # Assemble 500 Hz continuous 3D trajectory
        pts_chunks: list[np.ndarray] = []
        down_chunks: list[np.ndarray] = []
        force_chunks: list[np.ndarray] = []
        events: list[tuple[int, str]] = []

        if not all_strokes:
            return TimedTrajectory(
                targets=np.array([[px, py, pz + start_hover_z]]),
                pen_down=np.array([False]),
                forces=np.array([0.0]),
            )

        first_xy = all_strokes[0][0].points_xy[0]
        cur_pos = np.array([first_xy[0], first_xy[1], pz + start_hover_z], dtype=float)
        # Brief initial settle hover directly above first stroke start
        n_start = int(round(0.10 / self.dt))
        pts_chunks.append(np.tile(cur_pos, (n_start, 1)))
        down_chunks.append(np.zeros(n_start, dtype=bool))
        force_chunks.append(np.zeros(n_start, dtype=float))

        base_speed = getattr(getattr(self.provider, "style", None), "base_speed_mps", 0.058)
        base_press = getattr(getattr(self.provider, "style", None), "base_pressure_n", 0.56)

        for idx, (ws, pause_s) in enumerate(all_strokes):
            xy0 = ws.points_xy[0]
            dest = np.array([xy0[0], xy0[1], pz], dtype=float)

            if pause_s > 0.0:
                # Natural human thinking pause hovering softly over last stroke or mid-transition
                n_pause = max(int(round(pause_s / self.dt)), 1)
                hover_pt = np.array([cur_pos[0], cur_pos[1], pz + 0.0045], dtype=float)
                tr_p, tr_d, tr_f = plan_air_travel(cur_pos, hover_pt, self.dt, pz, lift_z=0.005)
                pts_chunks.append(tr_p)
                down_chunks.append(tr_d)
                force_chunks.append(tr_f)
                pts_chunks.append(np.tile(hover_pt, (n_pause, 1)))
                down_chunks.append(np.zeros(n_pause, dtype=bool))
                force_chunks.append(np.zeros(n_pause, dtype=float))
                cur_pos = hover_pt
                events.append((sum(len(c) for c in pts_chunks), f"pause_end_{idx}"))

            tr_pts, tr_down, tr_f = plan_air_travel(cur_pos, dest, self.dt, pz)
            pts_chunks.append(tr_pts)
            down_chunks.append(tr_down)
            force_chunks.append(tr_f)

            # Brief touchdown dwell (20 ms) since C1 landing arrives at ~0 m/s
            n_settle = max(int(round(0.020 / self.dt)), 5)
            pts_chunks.append(np.tile(dest, (n_settle, 1)))
            down_chunks.append(np.ones(n_settle, dtype=bool))
            force_chunks.append(np.full(n_settle, base_press * ws.pressure_scale * 0.85, dtype=float))

            xy_stroke, f_stroke = resample_human_stroke(
                ws.points_xy,
                dt=self.dt,
                base_speed=base_speed * ws.speed_scale,
                pressure_base=base_press * ws.pressure_scale,
            )
            z_col = np.full((len(xy_stroke), 1), pz, dtype=float)
            pts_chunks.append(np.hstack([xy_stroke, z_col]))
            down_chunks.append(np.ones(len(xy_stroke), dtype=bool))
            force_chunks.append(f_stroke)
            cur_pos = np.array([xy_stroke[-1, 0], xy_stroke[-1, 1], pz], dtype=float)

        # Final graceful pen lift
        end_pt = cur_pos + np.array([0.015, -0.015, 0.012], dtype=float)
        tr_pts, tr_down, tr_f = plan_air_travel(cur_pos, end_pt, self.dt, pz, lift_z=0.008)
        pts_chunks.append(tr_pts)
        down_chunks.append(tr_down)
        force_chunks.append(tr_f)

        return TimedTrajectory(
            targets=np.vstack(pts_chunks),
            pen_down=np.concatenate(down_chunks),
            forces=np.concatenate(force_chunks),
            events=events,
        )
