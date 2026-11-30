"""Organic freehand drawing primitives, preset compositions, and custom vector specs."""

from __future__ import annotations

import numpy as np

from myo_handwriting.writing.allograph_engine import AllographProvider, eval_catmull_rom
from myo_handwriting.writing.math_composer import (
    MathNode,
    SeqNode,
    SpaceNode,
    SymbolNode,
    WorldStroke,
    _emit_strokes,
    _measure_and_compile,
    parse_latex_math,
)


# ---------------------------------------------------------------------------
# 1. Organic Hand-Sketching Primitives
# ---------------------------------------------------------------------------

def _as_xy(pt: tuple[float, float] | list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(pt, dtype=float).reshape(-1)
    if arr.size < 2:
        raise ValueError(f"Expected 2D point, got shape {arr.shape}")
    return arr[:2].copy()


def _normalize_radius(radius: float | tuple[float, float]) -> tuple[float, float]:
    if isinstance(radius, (tuple, list, np.ndarray)):
        arr = np.asarray(radius, dtype=float).reshape(-1)
        return max(float(arr[0]), 1e-6), max(float(arr[1]), 1e-6)
    r = max(float(radius), 1e-6)
    return r, r


def _build_label_ast(text: str) -> MathNode:
    """Parse LaTeX labels when math syntax is present, else preserve plain text spaces."""
    if any(tok in text for tok in ("\\", "^", "_", "{", "}", "->", "=>")):
        return parse_latex_math(text)
    items: list[MathNode] = []
    for ch in text:
        if ch in (" ", "\t"):
            items.append(SpaceNode(0.36))
        else:
            items.append(SymbolNode(ch))
    if len(items) == 1:
        return items[0]
    return SeqNode(items)


def sketch_line(
    p0: tuple[float, float] | np.ndarray,
    p1: tuple[float, float] | np.ndarray,
    rng: np.random.Generator,
    bow: float = 0.0007,
    wobble: float = 0.00022,
    speed_scale: float = 1.05,
    pressure_scale: float = 1.0,
) -> WorldStroke:
    """Sketch an organic hand-drawn line segment between p0 and p1 in world meters."""
    a = _as_xy(p0)
    b = _as_xy(p1)
    delta = b - a
    length = float(np.linalg.norm(delta))
    if length < 1e-6:
        return WorldStroke(np.vstack([a, b]), speed_scale=speed_scale, pressure_scale=pressure_scale)

    u = delta / length
    n = np.array([-u[1], u[0]], dtype=float)
    scale_fac = min(1.0, length / 0.025)
    eff_bow = float(rng.normal(0.0, max(bow, 0.0))) * scale_fac
    eff_wobble = max(wobble, 0.0) * scale_fac

    n_mid = 1 if length < 0.025 else (2 if length < 0.075 else 3)
    ts = np.linspace(0.0, 1.0, n_mid + 2)
    ctrl_pts = []
    for i, t in enumerate(ts):
        pt = a + t * delta
        if 0 < i < len(ts) - 1:
            lateral = eff_bow * np.sin(np.pi * t) + float(rng.normal(0.0, eff_wobble))
            pt = pt + lateral * n
        ctrl_pts.append(pt)

    curve = eval_catmull_rom(np.asarray(ctrl_pts, dtype=float), samples_per_seg=10)
    return WorldStroke(curve, speed_scale=speed_scale, pressure_scale=pressure_scale)


def sketch_circle(
    center: tuple[float, float] | np.ndarray,
    radius: float | tuple[float, float],
    rng: np.random.Generator,
    n_pts: int = 24,
    eccentricity: float = 0.024,
    wobble: float = 0.00025,
    overlap_rad: float = 0.12,
    speed_scale: float = 0.92,
    pressure_scale: float = 1.0,
) -> WorldStroke:
    """Sketch a smooth closed hand-drawn circle or axis-aligned ellipse loop."""
    c = _as_xy(center)
    rx, ry = _normalize_radius(radius)
    n_ctrl = max(int(n_pts), 8)

    theta0 = float(rng.uniform(0.35 * np.pi, 0.65 * np.pi))
    thetas = np.linspace(theta0, theta0 + 2.0 * np.pi + max(overlap_rad, 0.0), n_ctrl)

    a2 = float(rng.normal(0.0, eccentricity))
    p2 = float(rng.uniform(0.0, 2.0 * np.pi))
    a3 = float(rng.normal(0.0, eccentricity * 0.55))
    p3 = float(rng.uniform(0.0, 2.0 * np.pi))

    eff_wobble = min(max(wobble, 0.0), 0.018 * min(rx, ry))
    radial_mod = 1.0 + a2 * np.cos(2.0 * thetas + p2) + a3 * np.cos(3.0 * thetas + p3)
    # Taper local jitter near endpoints so overlap stays neat
    u = np.linspace(0.0, 1.0, n_ctrl)
    taper = np.sin(np.pi * u) ** 0.5
    jitter = rng.normal(0.0, eff_wobble, size=n_ctrl) * taper

    xs = c[0] + (rx * radial_mod + jitter) * np.cos(thetas)
    ys = c[1] + (ry * radial_mod + jitter) * np.sin(thetas)
    ctrl = np.column_stack([xs, ys])
    curve = eval_catmull_rom(ctrl, samples_per_seg=4)
    return WorldStroke(curve, speed_scale=speed_scale, pressure_scale=pressure_scale)


def sketch_arc(
    center: tuple[float, float] | np.ndarray,
    radius: float | tuple[float, float],
    theta0: float,
    theta1: float,
    rng: np.random.Generator,
    n_pts: int | None = None,
    wobble: float = 0.00022,
    speed_scale: float = 0.95,
    pressure_scale: float = 1.0,
) -> WorldStroke:
    """Sketch a smooth hand-drawn circular or elliptical arc from theta0 to theta1 (radians)."""
    c = _as_xy(center)
    rx, ry = _normalize_radius(radius)
    dtheta = float(theta1) - float(theta0)
    if abs(dtheta) < 1e-5:
        pt = np.array([c[0] + rx * np.cos(theta0), c[1] + ry * np.sin(theta0)], dtype=float)
        return WorldStroke(np.vstack([pt, pt + np.array([1e-5, 0.0])]), speed_scale=speed_scale, pressure_scale=pressure_scale)

    n_ctrl = n_pts if n_pts is not None else max(6, int(np.ceil(24.0 * abs(dtheta) / (2.0 * np.pi))))
    n_ctrl = max(int(n_ctrl), 3)
    thetas = np.linspace(float(theta0), float(theta1), n_ctrl)

    u = np.linspace(0.0, 1.0, n_ctrl)
    taper = np.sin(np.pi * u)
    eff_wobble = min(max(wobble, 0.0), 0.02 * min(rx, ry))
    bow_rad = float(rng.normal(0.0, eff_wobble * 1.4)) * taper
    noise_rad = rng.normal(0.0, eff_wobble * 0.6, size=n_ctrl) * taper

    xs = c[0] + (rx + bow_rad + noise_rad) * np.cos(thetas)
    ys = c[1] + (ry + bow_rad + noise_rad) * np.sin(thetas)
    curve = eval_catmull_rom(np.column_stack([xs, ys]), samples_per_seg=6)
    return WorldStroke(curve, speed_scale=speed_scale, pressure_scale=pressure_scale)


def sketch_polygon(
    vertices: np.ndarray | list[tuple[float, float]] | list[list[float]],
    rng: np.random.Generator,
    closed: bool = True,
    separate_edges: bool = True,
    bow: float = 0.00055,
    wobble: float = 0.00018,
    speed_scale: float = 1.0,
    pressure_scale: float = 1.0,
) -> list[WorldStroke]:
    """Sketch a polygon/polyline either as separate crisp edges or a single cusped stroke."""
    verts = np.asarray(vertices, dtype=float)
    if verts.ndim != 2 or len(verts) < 2:
        return []
    verts = verts[:, :2]

    # Deduplicate consecutive identical vertices
    filtered = [verts[0]]
    for pt in verts[1:]:
        if np.linalg.norm(pt - filtered[-1]) > 1e-6:
            filtered.append(pt)
    if closed and len(filtered) >= 3 and np.linalg.norm(filtered[-1] - filtered[0]) <= 1e-6:
        filtered.pop()
    if len(filtered) < 2:
        return []

    if separate_edges:
        edges = list(zip(filtered[:-1], filtered[1:]))
        if closed and len(filtered) >= 3:
            edges.append((filtered[-1], filtered[0]))
        return [
            sketch_line(
                ea,
                eb,
                rng,
                bow=bow,
                wobble=wobble,
                speed_scale=speed_scale,
                pressure_scale=pressure_scale,
            )
            for ea, eb in edges
        ]

    seq = list(filtered)
    if closed and len(filtered) >= 3:
        seq.append(filtered[0])

    # Insert subtle bowed midpoints while marking corners as C0 cusps
    ctrl: list[np.ndarray] = [seq[0]]
    cusps: list[int] = []
    for idx in range(len(seq) - 1):
        a = seq[idx]
        b = seq[idx + 1]
        delta = b - a
        seg_len = float(np.linalg.norm(delta))
        if seg_len > 1e-6:
            n = np.array([-delta[1], delta[0]], dtype=float) / seg_len
            scale_fac = min(1.0, seg_len / 0.025)
            mid = 0.5 * (a + b) + float(rng.normal(0.0, bow * scale_fac)) * n
            ctrl.append(mid)
        if idx < len(seq) - 2:
            cusps.append(len(ctrl))
        ctrl.append(b)

    curve = eval_catmull_rom(np.asarray(ctrl, dtype=float), cusps=tuple(cusps), samples_per_seg=8)
    return [WorldStroke(curve, speed_scale=speed_scale, pressure_scale=pressure_scale)]


def sketch_arrow(
    p0: tuple[float, float] | np.ndarray,
    p1: tuple[float, float] | np.ndarray,
    rng: np.random.Generator,
    head_len: float = 0.0040,
    head_angle_deg: float = 26.0,
    bow: float = 0.00045,
    speed_scale: float = 1.05,
    pressure_scale: float = 1.0,
) -> list[WorldStroke]:
    """Sketch an organic arrow shaft from p0 to p1 plus a crisp cusp arrowhead at p1."""
    a = _as_xy(p0)
    b = _as_xy(p1)
    shaft = sketch_line(a, b, rng, bow=bow, speed_scale=speed_scale, pressure_scale=pressure_scale)

    delta = b - a
    length = float(np.linalg.norm(delta))
    if length < 1e-5:
        return [shaft]

    u = delta / length
    n = np.array([-u[1], u[0]], dtype=float)
    hl = min(float(head_len), 0.35 * length)
    ang = np.deg2rad(head_angle_deg)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))

    w_left = b - hl * ca * u + hl * sa * n
    w_right = b - hl * ca * u - hl * sa * n
    head_curve = eval_catmull_rom(np.array([w_left, b, w_right], dtype=float), cusps=(1,), samples_per_seg=8)
    head = WorldStroke(head_curve, speed_scale=0.88 * speed_scale, pressure_scale=pressure_scale)
    return [shaft, head]


def sketch_hatching(
    poly_xy: np.ndarray | list[tuple[float, float]],
    angle_deg: float = 45.0,
    spacing: float = 0.0040,
    rng: np.random.Generator | None = None,
    bow: float = 0.00022,
    speed_scale: float = 1.15,
    pressure_scale: float = 0.85,
) -> list[WorldStroke]:
    """Generate clipped parallel hand-drawn hatch strokes inside an arbitrary polygon."""
    if rng is None:
        rng = np.random.default_rng(0)

    pts = np.asarray(poly_xy, dtype=float)
    if pts.ndim != 2 or len(pts) < 3:
        return []
    pts = pts[:, :2]

    clean: list[np.ndarray] = [pts[0]]
    for pt in pts[1:]:
        if np.linalg.norm(pt - clean[-1]) > 1e-9:
            clean.append(pt)
    if len(clean) >= 3 and np.linalg.norm(clean[-1] - clean[0]) <= 1e-9:
        clean.pop()
    if len(clean) < 3:
        return []

    poly = np.asarray(clean, dtype=float)
    theta = np.deg2rad(float(angle_deg))
    d = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    n = np.array([-np.sin(theta), np.cos(theta)], dtype=float)

    us = poly @ d
    vs = poly @ n
    v_min, v_max = float(np.min(vs)), float(np.max(vs))
    if v_max - v_min < 1e-6:
        return []

    step = max(float(spacing), 0.0008)
    v_lines = list(np.arange(v_min + 0.5 * step, v_max - 0.25 * step, step))
    if not v_lines and (v_max - v_min) > 0.30 * step:
        v_lines = [0.5 * (v_min + v_max)]

    k = len(poly)
    strokes: list[WorldStroke] = []
    for line_idx, vc_base in enumerate(v_lines):
        vc = float(np.clip(vc_base + float(rng.normal(0.0, 0.03 * step)), v_min + 1e-5, v_max - 1e-5))
        u_hits: list[float] = []
        for i in range(k):
            j = (i + 1) % k
            va, vb = float(vs[i]), float(vs[j])
            if (va <= vc < vb) or (vb <= vc < va):
                t = (vc - va) / (vb - va)
                u_hits.append(float(us[i] + t * (us[j] - us[i])))
        if len(u_hits) < 2:
            continue
        u_hits.sort()
        for pair_idx in range(0, len(u_hits) - 1, 2):
            u0, u1 = u_hits[pair_idx], u_hits[pair_idx + 1]
            seg_len = u1 - u0
            if seg_len < 0.0008:
                continue
            inset = min(0.00025, 0.05 * seg_len)
            p_a = (u0 + inset) * d + vc * n
            p_b = (u1 - inset) * d + vc * n
            if line_idx % 2 == 1:
                p_a, p_b = p_b, p_a
            strokes.append(
                sketch_line(
                    p_a,
                    p_b,
                    rng,
                    bow=bow,
                    wobble=0.00010,
                    speed_scale=speed_scale,
                    pressure_scale=pressure_scale,
                )
            )
    return strokes


def sketch_label(
    text: str,
    pos_xy: tuple[float, float] | np.ndarray,
    scale_m: float,
    provider: AllographProvider,
    rng: np.random.Generator,
    align: str = "left",
    v_align: str = "baseline",
    clamp_box: tuple[float, float, float, float] | None = None,
) -> list[WorldStroke]:
    """Render a short handwritten label at pos_xy, optionally aligned and clamped inside clamp_box."""
    if not text:
        return []

    ast = _build_label_ast(text)
    cache: dict[int, tuple[object, object]] = {}
    bm = _measure_and_compile(ast, provider, rng, cache)  # type: ignore[arg-type]

    eff_scale = max(float(scale_m), 1e-4)
    if clamp_box is not None:
        bx0, by0, bx1, by1 = [float(v) for v in clamp_box]
        avail_w = max(bx1 - bx0 - 0.002, 1e-4)
        avail_h = max(by1 - by0 - 0.002, 1e-4)
        w_m = bm.width * eff_scale
        h_m = (bm.ascent + bm.descent) * eff_scale
        if w_m > avail_w and w_m > 1e-6:
            eff_scale *= avail_w / w_m
        if h_m > avail_h and h_m > 1e-6:
            eff_scale = min(eff_scale, float(scale_m) * (avail_h / h_m))

    w_m = bm.width * eff_scale
    asc_m = bm.ascent * eff_scale
    desc_m = bm.descent * eff_scale

    pos = _as_xy(pos_xy)
    x0 = float(pos[0])
    if align == "center":
        x0 -= 0.5 * w_m
    elif align == "right":
        x0 -= w_m

    y0 = float(pos[1])
    if v_align == "center":
        y0 -= 0.5 * (asc_m - desc_m)
    elif v_align == "top":
        y0 -= asc_m

    if clamp_box is not None:
        bx0, by0, bx1, by1 = [float(v) for v in clamp_box]
        pad = 0.001
        x_hi = max(bx0 + pad, bx1 - pad - w_m)
        y_lo = by0 + pad + desc_m
        y_hi = max(y_lo, by1 - pad - asc_m)
        x0 = float(np.clip(x0, bx0 + pad, x_hi))
        y0 = float(np.clip(y0, y_lo, y_hi))

    strokes: list[WorldStroke] = []
    _emit_strokes(ast, x0, y0, eff_scale, cache, rng, strokes)  # type: ignore[arg-type]
    return strokes


# ---------------------------------------------------------------------------
# 2. Aspect-Preserving Canvas Mapper & Preset Registry
# ---------------------------------------------------------------------------

class _BoxCanvas:
    """Maps normalized art/data coordinates uniformly into a physical A4 box_xy."""

    def __init__(
        self,
        src_bounds: tuple[float, float, float, float],
        box_xy: tuple[float, float, float, float],
        provider: AllographProvider,
        rng: np.random.Generator,
        pad_frac: float = 0.045,
    ):
        self.box_xy = tuple(float(v) for v in box_xy)
        self.provider = provider
        self.rng = rng

        sx0, sy0, sx1, sy1 = [float(v) for v in src_bounds]
        bx0, by0, bx1, by1 = self.box_xy
        bw = max(bx1 - bx0, 1e-4)
        bh = max(by1 - by0, 1e-4)

        px_pad = pad_frac * bw
        py_pad = pad_frac * bh
        usable_w = max(bw - 2.0 * px_pad, 1e-4)
        usable_h = max(bh - 2.0 * py_pad, 1e-4)

        dw = max(sx1 - sx0, 1e-6)
        dh = max(sy1 - sy0, 1e-6)
        self.scale = min(usable_w / dw, usable_h / dh)

        used_w = dw * self.scale
        used_h = dh * self.scale
        self.ox = bx0 + px_pad + 0.5 * (usable_w - used_w) - sx0 * self.scale
        self.oy = by0 + py_pad + 0.5 * (usable_h - used_h) - sy0 * self.scale

        self.min_dim = min(bw, bh)
        self.lbl_scale = float(np.clip(0.052 * self.min_dim, 0.0040, 0.0068))
        self.hatch_spacing = float(np.clip(0.048 * self.min_dim, 0.0032, 0.0058))
        self.arrow_head = float(np.clip(0.036 * self.min_dim, 0.0026, 0.0048))

    def pt(self, x: float, y: float) -> np.ndarray:
        return np.array([self.ox + float(x) * self.scale, self.oy + float(y) * self.scale], dtype=float)

    def pts(self, coords: list[tuple[float, float]] | np.ndarray) -> np.ndarray:
        arr = np.asarray(coords, dtype=float)
        return np.column_stack([self.ox + arr[:, 0] * self.scale, self.oy + arr[:, 1] * self.scale])

    def r(self, radius: float) -> float:
        return max(float(radius) * self.scale, 1e-5)

    def line(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        bow: float = 0.0006,
        speed_scale: float = 1.05,
        pressure_scale: float = 1.0,
    ) -> WorldStroke:
        return sketch_line(
            self.pt(*p0),
            self.pt(*p1),
            self.rng,
            bow=bow,
            speed_scale=speed_scale,
            pressure_scale=pressure_scale,
        )

    def circle(
        self,
        center: tuple[float, float],
        radius: float,
        n_pts: int = 24,
        overlap_rad: float = 0.12,
        speed_scale: float = 0.92,
        pressure_scale: float = 1.0,
    ) -> WorldStroke:
        return sketch_circle(
            self.pt(*center),
            self.r(radius),
            self.rng,
            n_pts=n_pts,
            overlap_rad=overlap_rad,
            speed_scale=speed_scale,
            pressure_scale=pressure_scale,
        )

    def arc(
        self,
        center: tuple[float, float],
        radius: float,
        theta0: float,
        theta1: float,
        speed_scale: float = 0.95,
        pressure_scale: float = 1.0,
    ) -> WorldStroke:
        return sketch_arc(
            self.pt(*center),
            self.r(radius),
            theta0,
            theta1,
            self.rng,
            speed_scale=speed_scale,
            pressure_scale=pressure_scale,
        )

    def poly(
        self,
        vertices: list[tuple[float, float]] | np.ndarray,
        closed: bool = True,
        separate_edges: bool = True,
        bow: float = 0.00055,
        speed_scale: float = 1.0,
        pressure_scale: float = 1.0,
    ) -> list[WorldStroke]:
        return sketch_polygon(
            self.pts(vertices),
            self.rng,
            closed=closed,
            separate_edges=separate_edges,
            bow=bow,
            speed_scale=speed_scale,
            pressure_scale=pressure_scale,
        )

    def arrow(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        speed_scale: float = 1.05,
        pressure_scale: float = 1.0,
    ) -> list[WorldStroke]:
        return sketch_arrow(
            self.pt(*p0),
            self.pt(*p1),
            self.rng,
            head_len=self.arrow_head,
            speed_scale=speed_scale,
            pressure_scale=pressure_scale,
        )

    def hatch(
        self,
        vertices: list[tuple[float, float]] | np.ndarray,
        angle_deg: float = 45.0,
        spacing_scale: float = 1.0,
        pressure_scale: float = 0.85,
    ) -> list[WorldStroke]:
        return sketch_hatching(
            self.pts(vertices),
            angle_deg=angle_deg,
            spacing=self.hatch_spacing * spacing_scale,
            rng=self.rng,
            pressure_scale=pressure_scale,
        )

    def curve(
        self,
        pts_norm: list[tuple[float, float]] | np.ndarray,
        cusps: tuple[int, ...] = (),
        samples_per_seg: int = 8,
        speed_scale: float = 0.95,
        pressure_scale: float = 1.0,
    ) -> WorldStroke:
        world = self.pts(pts_norm)
        if len(world) > 2:
            world = eval_catmull_rom(world, cusps=cusps, samples_per_seg=samples_per_seg)
        return WorldStroke(world, speed_scale=speed_scale, pressure_scale=pressure_scale)

    def right_angle(
        self,
        arm1: tuple[float, float],
        vertex: tuple[float, float],
        arm2: tuple[float, float],
        size_m: float | None = None,
    ) -> WorldStroke:
        w1 = self.pt(*arm1)
        wv = self.pt(*vertex)
        w2 = self.pt(*arm2)
        d1, d2 = w1 - wv, w2 - wv
        l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
        s = size_m if size_m is not None else min(0.0052, 0.048 * self.min_dim)
        s = min(s, 0.65 * max(min(l1, l2), 1e-6))
        u1 = d1 / max(l1, 1e-6)
        u2 = d2 / max(l2, 1e-6)
        pa = wv + s * u1
        pc = wv + s * u1 + s * u2
        pb = wv + s * u2
        pts = eval_catmull_rom(np.array([pa, pc, pb], dtype=float), cusps=(1,), samples_per_seg=8)
        return WorldStroke(pts, speed_scale=0.90, pressure_scale=0.95)

    def label(
        self,
        text: str,
        pos: tuple[float, float],
        scale_factor: float = 1.0,
        align: str = "center",
        v_align: str = "center",
    ) -> list[WorldStroke]:
        return sketch_label(
            text,
            self.pt(*pos),
            scale_m=self.lbl_scale * scale_factor,
            provider=self.provider,
            rng=self.rng,
            align=align,
            v_align=v_align,
            clamp_box=self.box_xy,
        )


def _preset_house(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-0.02, 0.02, 1.32, 1.00), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # Ground line & garden shrubs
    s.append(c.line((0.02, 0.08), (1.28, 0.08), bow=0.0005))
    s.append(c.arc((0.14, 0.08), 0.075, 0.08, np.pi - 0.08))
    s.append(c.arc((1.12, 0.08), 0.085, 0.08, np.pi - 0.08))

    # Main cottage walls
    s.extend(c.poly([(0.26, 0.08), (0.26, 0.50), (0.96, 0.50), (0.96, 0.08)], closed=False, separate_edges=True))

    # Pitched roof + subtle gable shading
    s.append(c.line((0.18, 0.50), (0.61, 0.80), bow=0.0005))
    s.append(c.line((0.61, 0.80), (1.04, 0.50), bow=0.0005))
    s.append(c.line((0.18, 0.50), (1.04, 0.50), bow=0.0004))
    s.extend(c.hatch([(0.28, 0.51), (0.61, 0.77), (0.94, 0.51)], angle_deg=22.0, spacing_scale=1.25, pressure_scale=0.78))

    # Chimney + curling smoke
    s.extend(c.poly([(0.78, 0.68), (0.78, 0.83), (0.87, 0.83), (0.87, 0.62)], closed=False, separate_edges=True))
    s.append(c.curve([(0.82, 0.86), (0.86, 0.90), (0.80, 0.94), (0.85, 0.98)], samples_per_seg=8, pressure_scale=0.80))

    # Front door + handle
    s.extend(c.poly([(0.53, 0.08), (0.53, 0.34), (0.69, 0.34), (0.69, 0.08)], closed=False, separate_edges=True))
    s.append(c.circle((0.65, 0.21), 0.014, n_pts=12, overlap_rad=0.05))

    # Left & right paned windows
    for wx0, wx1 in ((0.32, 0.45), (0.76, 0.89)):
        s.extend(c.poly([(wx0, 0.25), (wx1, 0.25), (wx1, 0.40), (wx0, 0.40)], closed=True, separate_edges=True))
        s.append(c.line((0.5 * (wx0 + wx1), 0.25), (0.5 * (wx0 + wx1), 0.40), bow=0.0002))
        s.append(c.line((wx0, 0.325), (wx1, 0.325), bow=0.0002))

    # Sun + rays in upper-left sky
    sun_c = (0.16, 0.84)
    s.append(c.circle(sun_c, 0.070, n_pts=20))
    for k in range(8):
        ang = k * (2.0 * np.pi / 8.0) + 0.15
        p_in = (sun_c[0] + 0.098 * np.cos(ang), sun_c[1] + 0.098 * np.sin(ang))
        p_out = (sun_c[0] + 0.138 * np.cos(ang), sun_c[1] + 0.138 * np.sin(ang))
        s.append(c.line(p_in, p_out, bow=0.00015))

    # Bird silhouette in upper-right sky
    s.append(c.curve([(1.06, 0.84), (1.12, 0.88), (1.17, 0.83), (1.22, 0.88), (1.28, 0.84)], cusps=(2,), samples_per_seg=8))

    return "House Sketch", s


def _preset_geometry(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-0.55, -0.50, 4.55, 3.45), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # 3-4-5 right triangle with exact inscribed circle center (1, 1), radius 1
    s.extend(c.poly([(0.0, 0.0), (4.0, 0.0), (0.0, 3.0)], closed=True, separate_edges=True))
    s.append(c.right_angle((0.8, 0.0), (0.0, 0.0), (0.0, 0.8)))

    # Inscribed circle + incenter dot + tangent radius
    s.append(c.circle((1.0, 1.0), 1.0, n_pts=26))
    s.append(c.circle((1.0, 1.0), 0.055, n_pts=12))
    s.append(c.line((1.0, 1.0), (1.0, 0.0), bow=0.0002, pressure_scale=0.85))

    # Vertex & side annotations
    s.extend(c.label("C", (-0.28, -0.25), scale_factor=0.92))
    s.extend(c.label("B", (4.24, -0.22), scale_factor=0.92))
    s.extend(c.label("A", (-0.28, 3.15), scale_factor=0.92))
    s.extend(c.label("a=3", (-0.36, 1.50), scale_factor=0.88))
    s.extend(c.label("b=4", (2.00, -0.32), scale_factor=0.88))
    s.extend(c.label("c=5", (2.35, 1.85), scale_factor=0.88))
    s.extend(c.label("r=1", (1.42, 0.50), scale_factor=0.82))

    return "3-4-5 Triangle & Incircle", s


def _preset_sine_wave(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-0.55, -1.40, 6.80, 1.45), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # Coordinate axes
    s.extend(c.arrow((-0.40, 0.0), (6.65, 0.0)))
    s.extend(c.arrow((0.0, -1.25), (0.0, 1.32)))

    # Shaded positive arch under sin(x) on [0, pi]
    xs_pos = np.linspace(0.0, np.pi, 22)
    poly_pos = [(float(x), float(np.sin(x))) for x in xs_pos]
    s.extend(c.hatch(poly_pos, angle_deg=45.0, spacing_scale=1.15, pressure_scale=0.80))

    # Solid y = sin(x)
    xs = np.linspace(0.0, 2.0 * np.pi, 44)
    sin_pts = np.column_stack([xs, np.sin(xs)])
    s.append(c.curve(sin_pts, samples_per_seg=4, speed_scale=0.92, pressure_scale=1.08))

    # Dashed y = cos(x)
    for k in range(8):
        a = k * (2.0 * np.pi / 8.0) + 0.06
        b = (k + 1) * (2.0 * np.pi / 8.0) - 0.14
        xd = np.linspace(a, b, 6)
        s.append(c.curve(np.column_stack([xd, np.cos(xd)]), samples_per_seg=4, pressure_scale=0.84))

    # Axis ticks
    s.append(c.line((np.pi, -0.09), (np.pi, 0.09), bow=0.0))
    s.append(c.line((2.0 * np.pi, -0.09), (2.0 * np.pi, 0.09), bow=0.0))
    s.append(c.line((-0.10, 1.0), (0.10, 1.0), bow=0.0))

    # Labels
    s.extend(c.label("x", (6.50, -0.25), scale_factor=0.9))
    s.extend(c.label("y", (0.24, 1.24), scale_factor=0.9))
    s.extend(c.label(r"\pi", (np.pi, -0.28), scale_factor=0.88))
    s.extend(c.label(r"2\pi", (2.0 * np.pi - 0.12, -0.28), scale_factor=0.88))
    s.extend(c.label("1", (-0.28, 1.0), scale_factor=0.85))
    s.extend(c.label("sin(x)", (1.60, 1.24), scale_factor=0.88))

    return "Sine & Cosine Waves", s


def _preset_unit_circle(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-1.42, -1.35, 1.48, 1.38), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # X / Y axes
    s.extend(c.arrow((-1.30, 0.0), (1.36, 0.0)))
    s.extend(c.arrow((0.0, -1.25), (0.0, 1.28)))

    # Unit circle
    s.append(c.circle((0.0, 0.0), 1.0, n_pts=28))

    # Angle vector & projection triangle at 42 deg
    th = float(np.deg2rad(42.0))
    px, py = float(np.cos(th)), float(np.sin(th))
    s.extend(c.arrow((0.0, 0.0), (px, py)))
    s.append(c.line((px, py), (px, 0.0), bow=0.00025))
    s.append(c.right_angle((0.0, 0.0), (px, 0.0), (px, py)))
    s.append(c.arc((0.0, 0.0), 0.28, 0.0, th))
    s.append(c.circle((px, py), 0.042, n_pts=10))

    # Labels
    s.extend(c.label("x", (1.28, -0.18), scale_factor=0.88))
    s.extend(c.label("y", (0.16, 1.20), scale_factor=0.88))
    s.extend(c.label(r"\theta", (0.38, 0.14), scale_factor=0.85))
    s.extend(c.label("1", (0.28, 0.44), scale_factor=0.85))
    s.extend(c.label("cos", (0.38, -0.19), scale_factor=0.78))
    s.extend(c.label("sin", (1.12, 0.34), scale_factor=0.78))

    return "Unit Circle", s


def _preset_cube(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-0.18, -0.24, 1.62, 1.48), box_xy, provider, rng)
    s: list[WorldStroke] = []

    dx, dy = 0.44, 0.34
    # Front face
    s.extend(c.poly([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], closed=True, separate_edges=True))
    # Visible top & right edges
    s.append(c.line((0.0, 1.0), (dx, 1.0 + dy)))
    s.append(c.line((dx, 1.0 + dy), (1.0 + dx, 1.0 + dy)))
    s.append(c.line((1.0 + dx, 1.0 + dy), (1.0, 1.0)))
    s.append(c.line((1.0, 0.0), (1.0 + dx, dy)))
    s.append(c.line((1.0 + dx, dy), (1.0 + dx, 1.0 + dy)))

    # Shaded right face
    s.extend(c.hatch([(1.0, 0.0), (1.0 + dx, dy), (1.0 + dx, 1.0 + dy), (1.0, 1.0)], angle_deg=60.0, spacing_scale=1.05, pressure_scale=0.78))

    # Hidden back edges (3 dashes each)
    for ha, hb in (((0.0, 0.0), (dx, dy)), ((dx, dy), (1.0 + dx, dy)), ((dx, dy), (dx, 1.0 + dy))):
        for k in range(3):
            t0 = k * 0.36
            t1 = t0 + 0.22
            p_a = (ha[0] + t0 * (hb[0] - ha[0]), ha[1] + t0 * (hb[1] - ha[1]))
            p_b = (ha[0] + t1 * (hb[0] - ha[0]), ha[1] + t1 * (hb[1] - ha[1]))
            s.append(c.line(p_a, p_b, bow=0.00015, pressure_scale=0.82))

    s.extend(c.label("a", (0.50, -0.14), scale_factor=0.92))
    s.extend(c.label("a", (1.53, 0.80), scale_factor=0.92))

    return "3D Isometric Cube", s


def _preset_star_spiral(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-1.15, -1.15, 1.15, 1.15), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # Outer 5-pointed star outline (10 vertices, keeping interior clear for spiral)
    star_verts: list[tuple[float, float]] = []
    r_out, r_in = 1.05, 0.54
    for i in range(10):
        ang = 0.5 * np.pi + i * (np.pi / 5.0)
        rad = r_out if i % 2 == 0 else r_in
        star_verts.append((float(rad * np.cos(ang)), float(rad * np.sin(ang))))
    s.extend(c.poly(star_verts, closed=True, separate_edges=False, bow=0.00035, speed_scale=0.95))

    # Inner subtle pentagon connecting inner vertices + delicate corner ticks
    inner_pent = [star_verts[i] for i in range(1, 10, 2)]
    s.extend(c.poly(inner_pent, closed=True, separate_edges=True, bow=0.0003, pressure_scale=0.82))

    # Smooth 3.5-turn Archimedean spiral inside central disk (clean margin from pentagon chords)
    th = np.linspace(0.0, 7.0 * np.pi, 96)
    rad = 0.02 + 0.34 * (th / th[-1])
    spiral_pts = np.column_stack([rad * np.cos(th), rad * np.sin(th)])
    s.append(c.curve(spiral_pts, samples_per_seg=2, speed_scale=0.90, pressure_scale=1.02))

    return "Star & Golden Spiral", s


def _preset_parabola_area(
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    c = _BoxCanvas((-0.85, -0.55, 2.75, 4.65), box_xy, provider, rng)
    s: list[WorldStroke] = []

    # Coordinate axes
    s.extend(c.arrow((-0.70, 0.0), (2.55, 0.0)))
    s.extend(c.arrow((0.0, -0.40), (0.0, 4.45)))

    # Shaded region under y = x^2 from x=0 to x=2
    xs_fill = np.linspace(0.0, 2.0, 20)
    poly_area = [(float(x), float(x * x)) for x in xs_fill] + [(2.0, 0.0), (0.0, 0.0)]
    s.extend(c.hatch(poly_area, angle_deg=45.0, spacing_scale=1.1, pressure_scale=0.82))

    # Parabola y = x^2
    xs_curve = np.linspace(-0.65, 2.08, 36)
    s.append(c.curve(np.column_stack([xs_curve, xs_curve * xs_curve]), samples_per_seg=4, speed_scale=0.92, pressure_scale=1.08))

    # Vertical bound at x = 2 + intersection dot
    s.append(c.line((2.0, 0.0), (2.0, 4.0), bow=0.00025))
    s.append(c.circle((2.0, 4.0), 0.055, n_pts=10))

    # Labels
    s.extend(c.label("x", (2.48, -0.26), scale_factor=0.88))
    s.extend(c.label("y", (0.24, 4.30), scale_factor=0.88))
    s.extend(c.label("0", (-0.18, -0.28), scale_factor=0.82))
    s.extend(c.label("2", (2.00, -0.28), scale_factor=0.82))
    s.extend(c.label("y=x^2", (1.05, 3.55), scale_factor=0.86))

    return "Area Under Parabola", s


_PRESETS = {
    "house": _preset_house,
    "geometry": _preset_geometry,
    "sine_wave": _preset_sine_wave,
    "unit_circle": _preset_unit_circle,
    "cube": _preset_cube,
    "star_spiral": _preset_star_spiral,
    "parabola_area": _preset_parabola_area,
}


def list_drawing_presets() -> list[str]:
    """Return sorted list of supported built-in drawing preset names."""
    return sorted(_PRESETS.keys())


def compose_drawing_preset(
    name: str,
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    """Generate a titled list of organic WorldStrokes for a named preset inside box_xy."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _PRESETS:
        raise ValueError(f"Unknown drawing preset '{name}'. Available presets: {', '.join(list_drawing_presets())}")
    return _PRESETS[key](box_xy, provider, rng)


# ---------------------------------------------------------------------------
# 3. Declarative Custom Drawing Spec Parser
# ---------------------------------------------------------------------------

def _parse_bounds(raw_bounds: object) -> tuple[float, float, float, float]:
    if raw_bounds is None:
        return (0.0, 0.0, 1.0, 1.0)
    if isinstance(raw_bounds, dict):
        xr = raw_bounds.get("x", [0.0, 1.0])
        yr = raw_bounds.get("y", [0.0, 1.0])
        return (float(xr[0]), float(yr[0]), float(xr[1]), float(yr[1]))
    arr = np.asarray(raw_bounds, dtype=float)
    if arr.shape == (2, 2):
        return (float(arr[0, 0]), float(arr[0, 1]), float(arr[1, 0]), float(arr[1, 1]))
    flat = arr.reshape(-1)
    if flat.size == 4:
        return (float(flat[0]), float(flat[1]), float(flat[2]), float(flat[3]))
    raise ValueError(f"Invalid bounds specification: {raw_bounds!r}")


def compose_custom_drawing(
    spec: dict,
    box_xy: tuple[float, float, float, float],
    provider: AllographProvider,
    rng: np.random.Generator,
) -> tuple[str, list[WorldStroke]]:
    """Parse a declarative dict/JSON drawing spec and emit WorldStrokes inside box_xy."""
    title = str(spec.get("title", "Custom Sketch"))
    bounds = _parse_bounds(spec.get("bounds"))
    c = _BoxCanvas(bounds, box_xy, provider, rng)
    strokes: list[WorldStroke] = []

    for item in spec.get("lines", []):
        if isinstance(item, dict):
            p0, p1 = tuple(item["p0"][:2]), tuple(item["p1"][:2])
            is_arrow = bool(item.get("arrow", False))
            bow = float(item.get("bow", 0.0005))
        elif len(item) == 4 and not isinstance(item[0], (list, tuple, np.ndarray)):
            p0, p1 = (float(item[0]), float(item[1])), (float(item[2]), float(item[3]))
            is_arrow, bow = False, 0.0005
        else:
            p0, p1 = (float(item[0][0]), float(item[0][1])), (float(item[1][0]), float(item[1][1]))
            is_arrow, bow = False, 0.0005
        if is_arrow:
            strokes.extend(c.arrow(p0, p1))
        else:
            strokes.append(c.line(p0, p1, bow=bow))

    for item in spec.get("arrows", []):
        if isinstance(item, dict):
            p0, p1 = tuple(item["p0"][:2]), tuple(item["p1"][:2])
        else:
            p0, p1 = (float(item[0][0]), float(item[0][1])), (float(item[1][0]), float(item[1][1]))
        strokes.extend(c.arrow(p0, p1))

    for item in spec.get("polylines", []):
        if isinstance(item, dict):
            pts = item["points"]
            closed = bool(item.get("closed", False))
            sep = bool(item.get("separate_edges", True))
        else:
            pts = item
            closed, sep = False, True
        strokes.extend(c.poly(pts, closed=closed, separate_edges=sep))

    for item in spec.get("polygons", []):
        if isinstance(item, dict):
            pts = item["points"]
            sep = bool(item.get("separate_edges", True))
        else:
            pts = item
            sep = True
        strokes.extend(c.poly(pts, closed=True, separate_edges=sep))

    for item in spec.get("circles", []):
        if isinstance(item, dict):
            center = tuple(item["center"][:2])
            rad = float(item["radius"])
            n_pts = int(item.get("n_pts", 24))
        else:
            center = (float(item[0]), float(item[1]))
            rad = float(item[2])
            n_pts = 24
        strokes.append(c.circle(center, rad, n_pts=n_pts))

    for item in spec.get("arcs", []):
        if isinstance(item, dict):
            center = tuple(item["center"][:2])
            rad = float(item["radius"])
            if "theta0_deg" in item or "theta1_deg" in item:
                t0 = float(np.deg2rad(item.get("theta0_deg", 0.0)))
                t1 = float(np.deg2rad(item.get("theta1_deg", 90.0)))
            else:
                t0 = float(item["theta0"])
                t1 = float(item["theta1"])
        else:
            center = (float(item[0]), float(item[1]))
            rad = float(item[2])
            t0, t1 = float(item[3]), float(item[4])
        strokes.append(c.arc(center, rad, t0, t1))

    for item in spec.get("curves", []):
        if isinstance(item, dict):
            pts = item["points"]
            cusps = tuple(int(i) for i in item.get("cusps", ()))
        else:
            pts = item
            cusps = ()
        strokes.append(c.curve(pts, cusps=cusps))

    for item in spec.get("shaded_regions", []):
        if isinstance(item, dict):
            poly = item["polygon"]
            ang = float(item.get("angle_deg", 45.0))
        else:
            poly = item[0]
            ang = float(item[1]) if len(item) > 1 else 45.0
        strokes.extend(c.hatch(poly, angle_deg=ang))

    for item in spec.get("labels", []):
        if isinstance(item, dict):
            txt = str(item["text"])
            pos = tuple(item["pos"][:2])
            scale_fac = float(item.get("scale", 1.0))
            align = str(item.get("align", "center"))
        elif len(item) >= 3 and isinstance(item[2], str):
            pos = (float(item[0]), float(item[1]))
            txt = item[2]
            scale_fac, align = 1.0, "center"
        else:
            txt = str(item[0])
            pos = (float(item[1]), float(item[2]))
            scale_fac, align = 1.0, "center"
        strokes.extend(c.label(txt, pos, scale_factor=scale_fac, align=align))

    return title, strokes
