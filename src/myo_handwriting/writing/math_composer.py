"""Recursive 2D LaTeX Math AST parser, causal stroke composer, vector diagrams, and A4 page layout."""

from dataclasses import dataclass, field
import numpy as np

from myo_handwriting.writing.allograph_engine import (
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
    shaded_regions: list[tuple[np.ndarray, float]] = field(default_factory=list)  # (polygon_xy [K, 2], hatch_angle_deg)
    circles: list[tuple[float, float, float]] = field(default_factory=list)  # (cx, cy, radius) in data coords
    right_angles: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = field(default_factory=list)  # (arm1_xy, vertex_xy, arm2_xy)
    annotations: list[tuple[float, float, str]] = field(default_factory=list)  # (x, y, text_or_latex) in data coords
    show_axes: bool = True


def _compile_text_ast(text: str) -> MathNode:
    """Build a direct SymbolNode/SpaceNode AST preserving all whitespace without LaTeX parsing."""
    items: list[MathNode] = []
    for ch in text:
        if ch == " ":
            items.append(SpaceNode(0.40))
        elif ch == "\t":
            items.append(SpaceNode(1.20))
        else:
            items.append(SymbolNode(ch))
    if not items:
        return SeqNode([])
    if len(items) == 1:
        return items[0]
    return SeqNode(items)


def _emit_label_clamped(
    text: str,
    pos_xy: np.ndarray,
    scale_m: float,
    provider: AllographProvider,
    rng: np.random.Generator,
    clamp_box: tuple[float, float, float, float] | None,
    out_strokes: list[WorldStroke],
    center_xy: bool = False,
) -> None:
    """Compile and emit a small label (LaTeX or plain text), optionally clamped inside clamp_box."""
    if not text:
        return
    if any(tok in text for tok in ("\\", "^", "_", "{", "}", "->", "=>")):
        ast = parse_latex_math(text)
    else:
        ast = _compile_text_ast(text)
    cache: dict[int, tuple[BoxMetrics, object]] = {}
    bm = _measure_and_compile(ast, provider, rng, cache)

    eff_scale = max(float(scale_m), 1e-4)
    if clamp_box is not None:
        bx0, by0, bx1, by1 = clamp_box
        avail_w = max(bx1 - bx0 - 0.002, 1e-4)
        avail_h = max(by1 - by0 - 0.002, 1e-4)
        if bm.width * eff_scale > avail_w and bm.width > 1e-6:
            eff_scale = min(eff_scale, avail_w / bm.width)
        tot_h = (bm.ascent + bm.descent) * eff_scale
        if tot_h > avail_h and (bm.ascent + bm.descent) > 1e-6:
            eff_scale = min(eff_scale, avail_h / (bm.ascent + bm.descent))

    w_m = bm.width * eff_scale
    asc_m = bm.ascent * eff_scale
    desc_m = bm.descent * eff_scale

    lx = float(pos_xy[0]) - (0.5 * w_m if center_xy else 0.0)
    ly = float(pos_xy[1]) - (0.5 * (asc_m - desc_m) if center_xy else 0.0)

    if clamp_box is not None:
        bx0, by0, bx1, by1 = clamp_box
        pad = 0.001
        lx = float(np.clip(lx, bx0 + pad, max(bx0 + pad, bx1 - pad - w_m)))
        y_lo = by0 + pad + desc_m
        y_hi = max(y_lo, by1 - pad - asc_m)
        ly = float(np.clip(ly, y_lo, y_hi))

    _emit_strokes(ast, lx, ly, eff_scale, cache, rng, out_strokes)


def compose_diagram(
    spec: DiagramSpec,
    box_xy: tuple[float, float, float, float],  # (xmin, ymin, xmax, ymax) in meters
    provider: AllographProvider,
    rng: np.random.Generator,
) -> list[WorldStroke]:
    """Convert a DiagramSpec into natural hand-sketched WorldStrokes inside box_xy."""
    from myo_handwriting.writing.drawing_engine import sketch_circle, sketch_hatching

    x0, y0, x1, y1 = box_xy
    dx_min, dx_max = spec.x_range
    dy_min, dy_max = spec.y_range
    sx = (x1 - x0) / max(dx_max - dx_min, 1e-6)
    sy = (y1 - y0) / max(dy_max - dy_min, 1e-6)

    def to_world(pt: np.ndarray) -> np.ndarray:
        u = (pt[..., 0] - dx_min) / max(dx_max - dx_min, 1e-6)
        v = (pt[..., 1] - dy_min) / max(dy_max - dy_min, 1e-6)
        wx = x0 + u * (x1 - x0)
        wy = y0 + v * (y1 - y0)
        return np.stack([wx, wy], axis=-1)

    strokes: list[WorldStroke] = []
    lbl_scale = min(0.0052, max(0.0038, 0.085 * min(x1 - x0, y1 - y0)))

    if spec.show_axes:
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

        # Axis labels (offset cleanly clear of arrowheads, clamped inside box_xy)
        for lbl, pos in ((spec.x_label, p_xr + [-0.0035, -0.0072]), (spec.y_label, p_yt + [0.0045, -0.0035])):
            if lbl:
                _emit_label_clamped(lbl, pos, lbl_scale, provider, rng, box_xy, strokes, center_xy=False)

    # Shaded polygonal regions via clipped parallel hand-drawn hatch lines
    hatch_spacing = float(np.clip(0.055 * min(x1 - x0, y1 - y0), 0.0030, 0.0048))
    for poly_xy, hatch_angle_deg in spec.shaded_regions:
        poly_arr = np.asarray(poly_xy, dtype=float)
        if poly_arr.ndim == 2 and len(poly_arr) >= 3:
            w_poly = to_world(poly_arr[:, :2])
            strokes.extend(sketch_hatching(w_poly, angle_deg=float(hatch_angle_deg), spacing=hatch_spacing, rng=rng))

    # Arbitrary line segments (e.g. geometry triangles)
    for seg_a, seg_b in spec.segments:
        wa = to_world(np.asarray(seg_a, dtype=float))
        wb = to_world(np.asarray(seg_b, dtype=float))
        strokes.append(WorldStroke(eval_catmull_rom(np.array([wa, wb]), samples_per_seg=12), speed_scale=1.05))

    # Smooth curves (e.g. parabola)
    for curve_pts in spec.curves:
        w_curve = to_world(np.asarray(curve_pts, dtype=float))
        strokes.append(WorldStroke(w_curve, speed_scale=0.95, pressure_scale=1.05))

    # Hand-sketched circles
    for cx, cy, radius in spec.circles:
        w_center = to_world(np.array([cx, cy], dtype=float))
        strokes.append(sketch_circle(w_center, (abs(float(radius)) * sx, abs(float(radius)) * sy), rng))

    # Orthogonal right-angle corner marks
    for arm1_xy, vertex_xy, arm2_xy in spec.right_angles:
        w1 = to_world(np.asarray(arm1_xy, dtype=float))
        wv = to_world(np.asarray(vertex_xy, dtype=float))
        w2 = to_world(np.asarray(arm2_xy, dtype=float))
        d1, d2 = w1 - wv, w2 - wv
        l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        if l1 > 1e-6 and l2 > 1e-6:
            u1, u2 = d1 / l1, d2 / l2
            arm_len = min(0.0052, 0.70 * min(l1, l2))
            pa = wv + arm_len * u1
            pc = wv + arm_len * u1 + arm_len * u2
            pb = wv + arm_len * u2
            corner = eval_catmull_rom(np.array([pa, pc, pb], dtype=float), cusps=(1,), samples_per_seg=8)
            strokes.append(WorldStroke(corner, speed_scale=0.90, pressure_scale=0.95))

    # Marked dots (roots / vertices) + small hand-written labels
    dot_clamp = (x0 - 0.003, y0 - 0.007, x1 + 0.003, y1 + 0.003)
    for px, py, lbl in spec.dots:
        wp = to_world(np.array([px, py]))
        ang = np.linspace(0.0, 2.0 * np.pi, 14)
        r = 0.0011
        dot_pts = np.column_stack([wp[0] + r * np.cos(ang), wp[1] + r * np.sin(ang)])
        strokes.append(WorldStroke(dot_pts, speed_scale=0.75, pressure_scale=1.1))
        if lbl:
            _emit_label_clamped(lbl, wp + np.array([-0.0015, -0.0065]), lbl_scale, provider, rng, dot_clamp, strokes, center_xy=False)

    # Handwritten annotations clamped cleanly inside box_xy
    for ax, ay, text in spec.annotations:
        if text:
            wp = to_world(np.array([ax, ay], dtype=float))
            _emit_label_clamped(text, wp, lbl_scale * 0.95, provider, rng, box_xy, strokes, center_xy=True)

    return strokes


# ---------------------------------------------------------------------------
# 4. Spatial Page Manager
# ---------------------------------------------------------------------------

def _apply_line_slant(strokes: list[WorldStroke], origin_x: float, origin_y: float, slant_rad: float) -> None:
    """Rotate strokes in-place by a gentle human baseline slant around (origin_x, origin_y)."""
    c_sl, s_sl = float(np.cos(slant_rad)), float(np.sin(slant_rad))
    origin = np.array([origin_x, origin_y], dtype=float)
    for ws in strokes:
        rel = ws.points_xy - origin
        rot = np.column_stack([rel[:, 0] * c_sl - rel[:, 1] * s_sl, rel[:, 0] * s_sl + rel[:, 1] * c_sl])
        ws.points_xy = rot + origin


def _fit_strokes_to_box(
    strokes: list[WorldStroke],
    box_xy: tuple[float, float, float, float],
    pad_frac: float = 0.04,
) -> list[WorldStroke]:
    """Return copies of strokes uniformly scaled and centered inside box_xy."""
    non_empty = [ws for ws in strokes if len(ws.points_xy) > 0]
    if not non_empty:
        return []
    all_pts = np.vstack([ws.points_xy[:, :2] for ws in non_empty])
    sx0, sy0 = np.min(all_pts, axis=0)
    sx1, sy1 = np.max(all_pts, axis=0)

    bx0, by0, bx1, by1 = [float(v) for v in box_xy]
    bw, bh = max(bx1 - bx0, 1e-4), max(by1 - by0, 1e-4)
    uw, uh = max(bw * (1.0 - 2.0 * pad_frac), 1e-4), max(bh * (1.0 - 2.0 * pad_frac), 1e-4)
    dw, dh = float(sx1 - sx0), float(sy1 - sy0)

    if dw < 1e-6 and dh < 1e-6:
        scale = 1.0
    elif dw < 1e-6:
        scale = uh / dh
    elif dh < 1e-6:
        scale = uw / dw
    else:
        scale = min(uw / dw, uh / dh)

    cx_src = 0.5 * float(sx0 + sx1)
    cy_src = 0.5 * float(sy0 + sy1)
    cx_dst = 0.5 * (bx0 + bx1)
    cy_dst = 0.5 * (by0 + by1)

    fitted: list[WorldStroke] = []
    for ws in non_empty:
        pts = (ws.points_xy[:, :2] - np.array([cx_src, cy_src])) * scale + np.array([cx_dst, cy_dst])
        fitted.append(WorldStroke(pts, speed_scale=ws.speed_scale, pressure_scale=ws.pressure_scale))
    return fitted


def _tokenize_paragraph(paragraph: str) -> list[tuple[str, str]]:
    """Split a paragraph into alternating ('space', raw) and ('word', raw) tokens."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(paragraph)
    while i < n:
        if paragraph[i] in (" ", "\t"):
            j = i
            while j < n and paragraph[j] in (" ", "\t"):
                j += 1
            tokens.append(("space", paragraph[i:j]))
            i = j
        else:
            j = i
            while j < n and paragraph[j] not in (" ", "\t"):
                j += 1
            tokens.append(("word", paragraph[i:j]))
            i = j
    return tokens


class PageComposer:
    """Composes 2D math derivations, prose writing, drawings, and mixed pages onto a landscape A4 sheet."""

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

    def compose_strokes(
        self,
        all_strokes: list[tuple[WorldStroke, float]],
        start_hover_z: float = 0.004,
        from_hover: np.ndarray | None = None,
    ) -> TimedTrajectory:
        """Assemble world XY strokes and thinking pauses into a 500 Hz continuous 3D trajectory."""
        px, py, pz = self.paper_pos
        valid_strokes = [(ws, pause_s) for ws, pause_s in all_strokes if len(ws.points_xy) > 0]

        if not valid_strokes:
            return TimedTrajectory(
                targets=np.array([[px, py, pz + start_hover_z]]),
                pen_down=np.array([False]),
                forces=np.array([0.0]),
            )

        pts_chunks: list[np.ndarray] = []
        down_chunks: list[np.ndarray] = []
        force_chunks: list[np.ndarray] = []
        events: list[tuple[int, str]] = []

        first_xy = valid_strokes[0][0].points_xy[0]
        cur_pos = np.array([first_xy[0], first_xy[1], pz + start_hover_z], dtype=float)
        if from_hover is not None:
            tr_p, tr_d, tr_f = plan_air_travel(from_hover, cur_pos, self.dt, pz)
            pts_chunks.append(tr_p)
            down_chunks.append(tr_d)
            force_chunks.append(tr_f)
        n_start = int(round(0.10 / self.dt))
        pts_chunks.append(np.tile(cur_pos, (n_start, 1)))
        down_chunks.append(np.zeros(n_start, dtype=bool))
        force_chunks.append(np.zeros(n_start, dtype=float))

        base_speed = getattr(getattr(self.provider, "style", None), "base_speed_mps", 0.058)
        base_press = getattr(getattr(self.provider, "style", None), "base_pressure_n", 0.56)

        for idx, (ws, pause_s) in enumerate(valid_strokes):
            xy0 = ws.points_xy[0]
            dest = np.array([xy0[0], xy0[1], pz], dtype=float)

            if pause_s > 0.0:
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

        # Final graceful pen lift (keep X/Y safely within A4 sheet bounds)
        end_xy = np.array(
            [
                float(np.clip(cur_pos[0] + 0.015, px - 0.142, px + 0.142)),
                float(np.clip(cur_pos[1] - 0.015, py - 0.098, py + 0.098)),
            ],
            dtype=float,
        )
        end_pt = np.array([end_xy[0], end_xy[1], cur_pos[2] + 0.012], dtype=float)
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

    def _emit_latex_lines(
        self,
        latex_lines: list[str],
        left_x: float,
        top_y: float,
        max_col_w: float,
        char_h: float,
        thinking_pause_s: float,
        min_y: float | None = None,
        initial_pause_s: float = 0.0,
    ) -> list[tuple[WorldStroke, float]]:
        """Compile and lay out 2D LaTeX lines vertically, optionally auto-fitting above min_y."""
        compiled: list[tuple[MathNode, dict[int, tuple[BoxMetrics, object]], BoxMetrics, float]] = []
        for expr in latex_lines:
            ast = parse_latex_math(expr)
            cache: dict[int, tuple[BoxMetrics, object]] = {}
            bm = _measure_and_compile(ast, self.provider, self.rng, cache)
            line_scale = char_h
            if bm.width * line_scale > max_col_w:
                line_scale = max(0.0055, max_col_w / max(bm.width, 1e-6))
            compiled.append((ast, cache, bm, line_scale))

        v_scale = 1.0
        if min_y is not None and compiled:
            # Measure vertical footprint and gently scale down only if needed to fit inside min_y
            y_sim = top_y
            for line_idx, (_, _, bm, ls) in enumerate(compiled):
                if line_idx > 0:
                    y_sim -= max(0.016, bm.ascent * ls + 0.007)
                y_sim -= max(0.003, bm.descent * ls + 0.004)
            used_h = top_y + compiled[0][2].ascent * compiled[0][3] - y_sim
            avail_h = max(top_y + compiled[0][2].ascent * compiled[0][3] - min_y, 0.015)
            if used_h > avail_h:
                v_scale = max(0.55, avail_h / used_h)

        all_strokes: list[tuple[WorldStroke, float]] = []
        cur_y = top_y
        for line_idx, (ast, cache, bm, raw_scale) in enumerate(compiled):
            line_scale = raw_scale * v_scale
            if line_idx > 0:
                cur_y -= max(0.016 * v_scale, bm.ascent * line_scale + 0.007 * v_scale)

            margin_jitter = float(self.rng.normal(0.0, 0.0008))
            line_slant = float(self.rng.normal(-0.006, 0.003))
            line_x = left_x + margin_jitter

            line_strokes: list[WorldStroke] = []
            _emit_strokes(ast, line_x, cur_y, line_scale, cache, self.rng, line_strokes)
            _apply_line_slant(line_strokes, line_x, cur_y, line_slant)

            for s_idx, ws in enumerate(line_strokes):
                if s_idx == 0:
                    pause = initial_pause_s if line_idx == 0 else thinking_pause_s
                else:
                    pause = 0.0
                all_strokes.append((ws, pause))

            cur_y -= max(0.003 * v_scale, bm.descent * line_scale + 0.004 * v_scale)

        return all_strokes

    def _layout_and_emit_text(
        self,
        text: str,
        box_xy: tuple[float, float, float, float],
        char_h: float,
        line_spacing: float,
        thinking_pause_s: float,
        initial_pause_s: float = 0.0,
    ) -> tuple[list[tuple[WorldStroke, float]], float, float]:
        """Word-wrap plain English/Turkish prose cleanly inside box_xy using SymbolNode/SpaceNode ASTs."""
        x0, y0, x1, y1 = [float(v) for v in box_xy]
        pad_x = 0.002
        max_w = max(x1 - x0 - 2.0 * pad_x, 0.015)
        avail_h = max(y1 - y0 - 0.002, 0.010)

        norm_text = text.replace("\r\n", "\n").replace("\r", "\n")
        paragraphs = norm_text.split("\n")

        cache: dict[int, tuple[BoxMetrics, object]] = {}
        compiled_paras: list[list[tuple[str, str, MathNode, BoxMetrics]]] = []
        for para in paragraphs:
            if not para:
                compiled_paras.append([])
                continue
            para_tokens: list[tuple[str, str, MathNode, BoxMetrics]] = []
            for kind, raw in _tokenize_paragraph(para):
                if kind == "space":
                    sp_units = sum(3 if ch == "\t" else 1 for ch in raw)
                    node: MathNode = SpaceNode(0.40 * sp_units)
                else:
                    node = _compile_text_ast(raw)
                bm = _measure_and_compile(node, self.provider, self.rng, cache)
                para_tokens.append((kind, raw, node, bm))
            compiled_paras.append(para_tokens)

        def wrap_at_scale(eff_h: float) -> list[tuple[list[tuple[MathNode, BoxMetrics]], bool]]:
            max_em = max_w / max(eff_h, 1e-5)
            lines: list[tuple[list[tuple[MathNode, BoxMetrics]], bool]] = []
            for p_idx, p_toks in enumerate(compiled_paras):
                if not p_toks:
                    lines.append(([], True))
                    continue
                cur_items: list[tuple[MathNode, BoxMetrics]] = []
                cur_em = 0.0
                pending_space: tuple[MathNode, BoxMetrics] | None = None
                is_para_start = True

                for kind, raw, node, bm in p_toks:
                    if kind == "space":
                        if not cur_items and is_para_start:
                            # Preserve explicit leading indent at paragraph start
                            if bm.width < max_em:
                                cur_items.append((node, bm))
                                cur_em += bm.width
                        else:
                            pending_space = (node, bm)
                        continue

                    is_para_start = False
                    # Break extra-long words by character only when wider than full box width
                    if bm.width > max_em and len(raw) > 1:
                        chunks: list[tuple[MathNode, BoxMetrics]] = []
                        chunk_items: list[MathNode] = []
                        chunk_em = 0.0
                        for ch in raw:
                            ch_node = SymbolNode(ch)
                            ch_bm = _measure_and_compile(ch_node, self.provider, self.rng, cache)
                            add_em = ch_bm.width + (0.06 if chunk_items else 0.0)
                            if chunk_items and chunk_em + add_em > max_em:
                                c_seq = SeqNode(chunk_items)
                                c_bm = _measure_and_compile(c_seq, self.provider, self.rng, cache)
                                chunks.append((c_seq, c_bm))
                                chunk_items = [ch_node]
                                chunk_em = ch_bm.width
                            else:
                                chunk_items.append(ch_node)
                                chunk_em += add_em
                        if chunk_items:
                            c_seq = SeqNode(chunk_items)
                            c_bm = _measure_and_compile(c_seq, self.provider, self.rng, cache)
                            chunks.append((c_seq, c_bm))
                    else:
                        chunks = [(node, bm)]

                    for ch_idx, (w_node, w_bm) in enumerate(chunks):
                        sp_w = pending_space[1].width if (pending_space is not None and cur_items) else 0.0
                        if cur_items and (cur_em + sp_w + w_bm.width > max_em):
                            lines.append((cur_items, False))
                            cur_items = [(w_node, w_bm)]
                            cur_em = w_bm.width
                            pending_space = None
                        else:
                            if pending_space is not None and cur_items:
                                cur_items.append(pending_space)
                                cur_em += pending_space[1].width
                            pending_space = None
                            cur_items.append((w_node, w_bm))
                            cur_em += w_bm.width
                        if ch_idx + 1 < len(chunks):
                            lines.append((cur_items, False))
                            cur_items = []
                            cur_em = 0.0

                if cur_items:
                    lines.append((cur_items, p_idx > 0))
            return lines

        eff_h = float(char_h)
        eff_ls = float(line_spacing)
        wrapped = wrap_at_scale(eff_h)
        for _ in range(3):
            n_lines = max(len(wrapped), 1)
            needed_h = 1.12 * eff_h + max(n_lines - 1, 0) * eff_ls + 0.36 * eff_h
            if needed_h <= avail_h:
                break
            ratio = max(0.50, avail_h / max(needed_h, 1e-6))
            eff_h = float(char_h) * ratio
            eff_ls = float(line_spacing) * ratio
            wrapped = wrap_at_scale(eff_h)

        all_strokes: list[tuple[WorldStroke, float]] = []
        cur_y = y1 - 1.12 * eff_h
        bottom_y = cur_y
        max_x_used = x0 + pad_x
        emitted_any = False

        for line_idx, (items, para_break) in enumerate(wrapped):
            if not items:
                cur_y -= eff_ls
                continue

            line_w_m = sum(bm.width for _, bm in items) * eff_h
            jitter = float(self.rng.normal(0.0, 0.0007))
            line_x = float(np.clip(x0 + pad_x + jitter, x0 + 0.001, max(x0 + 0.001, x1 - pad_x - line_w_m)))

            line_slant = float(self.rng.normal(-0.004, 0.0025))
            # Keep slanted line ends cleanly inside [y0, y1]
            if line_w_m > 1e-4:
                max_up = max(y1 - (cur_y + 1.10 * eff_h), 0.0)
                max_dn = max((cur_y - 0.35 * eff_h) - y0, 0.0)
                if line_slant > 0:
                    line_slant = min(line_slant, max_up / line_w_m)
                else:
                    line_slant = max(line_slant, -max_dn / line_w_m)

            line_strokes: list[WorldStroke] = []
            cx = line_x
            for item_node, item_bm in items:
                if not isinstance(item_node, SpaceNode):
                    _emit_strokes(item_node, cx, cur_y, eff_h, cache, self.rng, line_strokes)
                cx += item_bm.width * eff_h

            _apply_line_slant(line_strokes, line_x, cur_y, line_slant)
            max_x_used = max(max_x_used, cx)

            for s_idx, ws in enumerate(line_strokes):
                if s_idx == 0:
                    if not emitted_any:
                        pause = initial_pause_s
                    else:
                        pause = thinking_pause_s * (1.30 if para_break else 1.0)
                else:
                    pause = 0.0
                all_strokes.append((ws, pause))
            if line_strokes:
                emitted_any = True
                bottom_y = min(bottom_y, cur_y - 0.35 * eff_h)

            cur_y -= eff_ls

        return all_strokes, bottom_y, max_x_used

    def compose(
        self,
        latex_lines: list[str],
        diagram: DiagramSpec | None = None,
        char_h: float = 0.010,
        start_hover_z: float = 0.004,
        thinking_pause_s: float = 0.24,
    ) -> TimedTrajectory:
        """Compile math steps and optional right-column diagram into a 500 Hz 3D trajectory."""
        px, py, _ = self.paper_pos
        left_x = px - 0.095 if diagram is not None else px - 0.085
        top_y = py + 0.048
        max_left_col_w = 0.128 if diagram is not None else 0.185

        all_strokes = self._emit_latex_lines(
            latex_lines=latex_lines,
            left_x=left_x,
            top_y=top_y,
            max_col_w=max_left_col_w,
            char_h=char_h,
            thinking_pause_s=thinking_pause_s,
            min_y=None,
            initial_pause_s=0.0,
        )

        if diagram is not None:
            diag_box = (px + 0.044, py - 0.045, px + 0.105, py + 0.045)
            diag_strokes = compose_diagram(diagram, diag_box, self.provider, self.rng)
            for d_idx, ws in enumerate(diag_strokes):
                all_strokes.append((ws, thinking_pause_s if (d_idx == 0 and all_strokes) else 0.0))

        return self.compose_strokes(all_strokes, start_hover_z=start_hover_z)

    def compose_text(
        self,
        text: str,
        char_h: float = 0.0095,
        line_spacing: float = 0.017,
        start_hover_z: float = 0.004,
        thinking_pause_s: float = 0.16,
        box_xy: tuple[float, float, float, float] | None = None,
    ) -> TimedTrajectory:
        """Compose multi-line word-wrapped English & Turkish prose inside box_xy."""
        px, py, _ = self.paper_pos
        if box_xy is None:
            box_xy = (px - 0.115, py - 0.075, px + 0.115, py + 0.055)
        all_strokes, _, _ = self._layout_and_emit_text(
            text=text,
            box_xy=box_xy,
            char_h=char_h,
            line_spacing=line_spacing,
            thinking_pause_s=thinking_pause_s,
            initial_pause_s=0.0,
        )
        return self.compose_strokes(all_strokes, start_hover_z=start_hover_z)

    def compose_drawing(
        self,
        strokes: list[WorldStroke],
        start_hover_z: float = 0.004,
        section_pause_s: float = 0.12,
        from_hover: np.ndarray | None = None,
    ) -> TimedTrajectory:
        """Emit freehand drawing strokes into a smooth 500 Hz 3D trajectory."""
        all_strokes: list[tuple[WorldStroke, float]] = []
        prev_end: np.ndarray | None = None
        for ws in strokes:
            if len(ws.points_xy) == 0:
                continue
            pause = 0.0
            if prev_end is not None and section_pause_s > 0.0:
                if float(np.linalg.norm(ws.points_xy[0, :2] - prev_end[:2])) > 0.032:
                    pause = section_pause_s
            all_strokes.append((ws, pause))
            prev_end = ws.points_xy[-1]
        return self.compose_strokes(all_strokes, start_hover_z=start_hover_z, from_hover=from_hover)

    def compose_mixed_page(
        self,
        heading_text: str | None = None,
        text_blocks: list[str] | None = None,
        latex_lines: list[str] | None = None,
        diagram: DiagramSpec | None = None,
        drawing_strokes: list[WorldStroke] | None = None,
        char_h: float = 0.0095,
        start_hover_z: float = 0.004,
        thinking_pause_s: float = 0.22,
    ) -> TimedTrajectory:
        """Compose a balanced non-overlapping A4 page combining heading, prose, LaTeX, diagram, and/or drawing."""
        px, py, _ = self.paper_pos
        x_min, y_min, x_max, y_max = px - 0.130, py - 0.088, px + 0.130, py + 0.060

        clean_texts = [t for t in (text_blocks or []) if t and t.strip()]
        clean_latex = [ln for ln in (latex_lines or []) if ln and ln.strip()]
        clean_drawing = [ws for ws in (drawing_strokes or []) if len(ws.points_xy) > 0]

        all_strokes: list[tuple[WorldStroke, float]] = []
        body_top = y_max

        # 1. Optional top handwritten heading + subtle underline
        if heading_text and heading_text.strip():
            head_h = min(char_h * 1.12, 0.011)
            head_box = (x_min, max(y_max - 0.024, y_min + 0.04), x_max, y_max)
            h_strokes, h_bottom, h_max_x = self._layout_and_emit_text(
                text=heading_text.strip(),
                box_xy=head_box,
                char_h=head_h,
                line_spacing=head_h * 1.55,
                thinking_pause_s=thinking_pause_s * 0.6,
                initial_pause_s=0.0,
            )
            all_strokes.extend(h_strokes)
            rule_y = max(y_min + 0.03, h_bottom - 0.0025)
            rule_x1 = min(x_max - 0.002, max(x_min + 0.04, h_max_x + 0.004))
            rule_pts = np.array(
                [
                    [x_min + 0.002, rule_y],
                    [0.5 * (x_min + rule_x1), rule_y + float(self.rng.normal(0.0, 0.0003))],
                    [rule_x1, rule_y + float(self.rng.normal(0.0, 0.0003))],
                ],
                dtype=float,
            )
            all_strokes.append((WorldStroke(eval_catmull_rom(rule_pts, samples_per_seg=10), speed_scale=1.10, pressure_scale=0.90), 0.0))
            body_top = rule_y - 0.006

        has_left = bool(clean_texts) or bool(clean_latex)
        has_right = (diagram is not None) or bool(clean_drawing)

        if has_left and has_right:
            left_box = (x_min, y_min, px + 0.006, body_top)
            right_box = (px + 0.016, y_min, x_max, body_top)
        elif has_left:
            left_box = (x_min, y_min, x_max, body_top)
            right_box = None
        elif has_right:
            left_box = None
            right_box = (x_min, y_min, x_max, body_top)
        else:
            return self.compose_strokes(all_strokes, start_hover_z=start_hover_z)

        # 2. Left column: prose text blocks and/or 2D LaTeX steps
        if left_box is not None:
            lx0, ly0, lx1, ly1 = left_box
            body_h = max(ly1 - ly0, 0.020)
            latex_top = ly1

            if clean_texts:
                max_text_h = 0.46 * body_h if clean_latex else body_h
                text_y0 = max(ly0, ly1 - max_text_h)
                text_box = (lx0, text_y0, lx1, ly1)
                combined_prose = "\n".join(clean_texts)
                t_strokes, t_bottom, _ = self._layout_and_emit_text(
                    text=combined_prose,
                    box_xy=text_box,
                    char_h=min(char_h, 0.0092),
                    line_spacing=min(char_h * 1.65, 0.0155),
                    thinking_pause_s=thinking_pause_s * 0.75,
                    initial_pause_s=thinking_pause_s if all_strokes else 0.0,
                )
                all_strokes.extend(t_strokes)
                latex_top = max(ly0 + 0.015, min(t_bottom, ly1 - 0.012))

            if clean_latex:
                l_strokes = self._emit_latex_lines(
                    latex_lines=clean_latex,
                    left_x=lx0 + 0.002,
                    top_y=latex_top - 0.013,
                    max_col_w=max(lx1 - lx0 - 0.004, 0.04),
                    char_h=char_h,
                    thinking_pause_s=thinking_pause_s,
                    min_y=ly0 + 0.002,
                    initial_pause_s=thinking_pause_s if all_strokes else 0.0,
                )
                all_strokes.extend(l_strokes)

        # 3. Right column: vector diagram and/or freehand drawing
        if right_box is not None:
            rx0, ry0, rx1, ry1 = right_box
            if diagram is not None and clean_drawing:
                mid_y = 0.5 * (ry0 + ry1)
                diag_box = (rx0, mid_y + 0.004, rx1, ry1)
                draw_box = (rx0, ry0, rx1, mid_y - 0.004)
            elif diagram is not None:
                diag_box = right_box
                draw_box = None
            else:
                diag_box = None
                draw_box = right_box

            if diagram is not None and diag_box is not None:
                diag_strokes = compose_diagram(diagram, diag_box, self.provider, self.rng)
                for d_idx, ws in enumerate(diag_strokes):
                    pause = thinking_pause_s if (d_idx == 0 and all_strokes) else 0.0
                    all_strokes.append((ws, pause))

            if clean_drawing and draw_box is not None:
                fitted = _fit_strokes_to_box(clean_drawing, draw_box, pad_frac=0.04)
                prev_end: np.ndarray | None = None
                for f_idx, ws in enumerate(fitted):
                    pause = 0.0
                    if f_idx == 0 and all_strokes:
                        pause = thinking_pause_s
                    elif prev_end is not None and float(np.linalg.norm(ws.points_xy[0, :2] - prev_end[:2])) > 0.032:
                        pause = 0.12
                    all_strokes.append((ws, pause))
                    prev_end = ws.points_xy[-1]

        return self.compose_strokes(all_strokes, start_hover_z=start_hover_z)
