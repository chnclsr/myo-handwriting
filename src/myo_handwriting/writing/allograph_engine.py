"""Human allograph stroke repertoire, writer-style variation, and 2/3-Power-Law kinematics.

Provides an extensible AllographProvider interface so Phase 3 learned neural stroke
models (e.g., MathWriting / CROHME) can drop straight into the same motor pipeline.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np


@dataclass
class StrokeSpec:
    """A single continuous pen-down stroke in normalized glyph space (y=0 baseline, y=1 cap height)."""

    points: np.ndarray  # shape (M, 2)
    cusps: tuple[int, ...] = ()  # vertex indices with sharp C0 corners rather than C1 spline smoothing
    is_closed: bool = False
    speed_scale: float = 1.0
    pressure_scale: float = 1.0


@dataclass
class WriterStyle:
    """Personal handwriting style parameters controlling slant, rhythm, and organic jitter."""

    slant_rad: float = 0.11
    width_jitter: float = 0.035
    height_jitter: float = 0.025
    ctrl_jitter: float = 0.016
    baseline_jitter: float = 0.020
    base_speed_mps: float = 0.058
    base_pressure_n: float = 0.56


@dataclass
class TimedTrajectory:
    """500 Hz 3D pen trajectory with pen-down flags and target contact forces."""

    targets: np.ndarray  # (N, 3)
    pen_down: np.ndarray  # (N,) bool
    forces: np.ndarray  # (N,) float
    events: list[tuple[int, str]] = field(default_factory=list)


class AllographProvider(ABC):
    """Abstract base class for human allograph stroke generators (analytical or neural)."""

    @abstractmethod
    def get_glyph(self, symbol: str, rng: np.random.Generator) -> tuple[list[StrokeSpec], float]:
        """Return (list of StrokeSpecs in normalized [0, aspect]x[0, 1] coords, advance_width)."""


def _catmull_rom_segment(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int) -> np.ndarray:
    """Evaluate a centripetal-like Catmull-Rom cubic spline segment from p1 to p2."""
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def eval_catmull_rom(
    ctrl_pts: np.ndarray,
    cusps: tuple[int, ...] = (),
    samples_per_seg: int = 12,
) -> np.ndarray:
    """Evaluate smooth Catmull-Rom spline with optional C0 sharp corners at cusp indices."""
    pts = np.asarray(ctrl_pts, dtype=float)
    n_pts = len(pts)
    if n_pts <= 2:
        if n_pts < 2:
            return pts.copy()
        u = np.linspace(0.0, 1.0, samples_per_seg)[:, None]
        return pts[0] + u * (pts[1] - pts[0])

    # Split polyline at interior cusp indices so smooth arcs meet cleanly at crisp corners
    splits = sorted({i for i in cusps if 0 < i < n_pts - 1})
    bounds = [0] + splits + [n_pts - 1]

    out_chunks: list[np.ndarray] = []
    for seg_idx in range(len(bounds) - 1):
        a, b = bounds[seg_idx], bounds[seg_idx + 1]
        sub = pts[a : b + 1]
        m = len(sub)
        if m == 2:
            u = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(seg_idx == len(bounds) - 2))[:, None]
            chunk = sub[0] + u * (sub[1] - sub[0])
        else:
            # Reflected ghost endpoints preserve natural entry/exit tangents
            p_start = 2.0 * sub[0] - sub[1]
            p_end = 2.0 * sub[-1] - sub[-2]
            ext = np.vstack([p_start, sub, p_end])
            pieces = [
                _catmull_rom_segment(ext[i], ext[i + 1], ext[i + 2], ext[i + 3], samples_per_seg)
                for i in range(m - 1)
            ]
            chunk = np.vstack(pieces)
            if seg_idx == len(bounds) - 2:
                chunk = np.vstack([chunk, sub[-1:]])
        out_chunks.append(chunk)

    return np.vstack(out_chunks)


def _compute_discrete_curvature(pts: np.ndarray) -> np.ndarray:
    """Estimate unsigned discrete curvature kappa (1/m) at each curve sample."""
    n = len(pts)
    kappa = np.zeros(n, dtype=float)
    if n < 3:
        return kappa
    v1 = pts[1:-1] - pts[:-2]
    v2 = pts[2:] - pts[1:-1]
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    l3 = np.linalg.norm(pts[2:] - pts[:-2], axis=1)
    cross = np.abs(v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0])
    denom = np.maximum(l1 * l2 * l3, 1e-12)
    kappa[1:-1] = 2.0 * cross / denom
    kappa[0] = kappa[1]
    kappa[-1] = kappa[-2]
    return kappa


def resample_human_stroke(
    pts_world: np.ndarray,
    dt: float = 0.002,
    base_speed: float = 0.058,
    pressure_base: float = 0.56,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a 2D world-space curve using the human 2/3 Power Law & bell-shaped velocity.

    Returns (xy [M, 2], target_forces [M]).
    """
    pts = np.asarray(pts_world, dtype=float)
    if len(pts) < 2:
        return pts.copy(), np.full(len(pts), pressure_base, dtype=float)

    diffs = np.diff(pts, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    keep = np.concatenate([[True], ds > 1e-7])
    pts = pts[keep]
    if len(pts) < 2:
        return pts.copy(), np.full(len(pts), pressure_base, dtype=float)

    diffs = np.diff(pts, axis=0)
    ds = np.linalg.norm(diffs, axis=1)
    s_arc = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(s_arc[-1])
    if total_len < 1e-6:
        return pts[:1].copy(), np.array([pressure_base], dtype=float)

    # 2/3 Power Law: v(s) slows naturally on high-curvature bends & cusps
    kappa = _compute_discrete_curvature(pts)
    v_curve = base_speed / np.power(1.0 + 0.015 * kappa, 1.0 / 3.0)

    # Smooth start/end bell envelope (never zero to avoid infinite time integral, modulated smoothly)
    u = s_arc / total_len
    envelope = 0.32 + 0.68 * np.sin(np.pi * u) ** 0.55
    v_prof = np.maximum(v_curve * envelope, 0.015)

    # Integrate dt_seg = ds / v_mid to obtain exact physical time timestamps
    v_mid = 0.5 * (v_prof[:-1] + v_prof[1:])
    t_cum = np.concatenate([[0.0], np.cumsum(ds / v_mid)])
    total_dur = max(float(t_cum[-1]), 0.06)
    n_steps = max(int(np.ceil(total_dur / dt)), 6)
    t_grid = np.linspace(0.0, t_cum[-1], n_steps)

    x_out = np.interp(t_grid, t_cum, pts[:, 0])
    y_out = np.interp(t_grid, t_cum, pts[:, 1])
    xy = np.column_stack([x_out, y_out])

    # Pen pressure: ramp-in/out over ~18 ms + slightly firmer downstrokes (dy < 0)
    phase = np.linspace(0.0, 1.0, n_steps)
    ramp_steps = min(max(int(0.018 / dt), 2), max(n_steps // 4, 2))
    ramp = np.ones(n_steps, dtype=float)
    ramp[:ramp_steps] = np.linspace(0.65, 1.0, ramp_steps)
    ramp[-ramp_steps:] = np.linspace(1.0, 0.65, ramp_steps)

    dy = np.gradient(xy[:, 1])
    ds_out = np.maximum(np.hypot(np.gradient(xy[:, 0]), dy), 1e-7)
    downstroke_bias = -0.09 * (dy / ds_out)
    arch_mod = 0.05 * np.sin(np.pi * phase)
    forces = np.clip((pressure_base + downstroke_bias + arch_mod) * ramp, 0.35, 0.85)
    return xy, forces


def plan_air_travel(
    p0: np.ndarray,
    p1: np.ndarray,
    dt: float,
    paper_z: float,
    lift_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate C1 zero-velocity takeoff/landing pen-up travel from p0 to p1."""
    dist_xy = float(np.linalg.norm(p1[:2] - p0[:2]))
    if lift_z is None:
        lift_z = 0.0040 if dist_xy < 0.025 else 0.0060
    dur = float(np.clip(dist_xy / 0.16, 0.10, 0.28))
    n_steps = max(int(np.ceil(dur / dt)), 10)

    u = np.linspace(0.0, 1.0, n_steps)
    mj = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    xy = p0[:2][None, :] + mj[:, None] * (p1[:2] - p0[:2])[None, :]
    z_base = p0[2] + mj * (p1[2] - p0[2])
    z_arc = np.maximum(z_base, paper_z) + lift_z * (np.sin(np.pi * u) ** 2)

    pts = np.column_stack([xy, z_arc])
    down = np.zeros(n_steps, dtype=bool)
    forces = np.zeros(n_steps, dtype=float)
    return pts, down, forces


def _g_entry(pts: list[tuple[float, float]], cusps: tuple[int, ...] = (), speed: float = 1.0) -> tuple[np.ndarray, tuple[int, ...], float]:
    return np.asarray(pts, dtype=float), cusps, speed


# Rich human cursive/print hybrid stroke library in [0, aspect] x [0, 1] (y=0 baseline)
# Designed with natural stroke direction, curved shapes, and explicit cusps where sharp corners belong.
_RAW_GLYPHS: dict[str, tuple[float, list[tuple[np.ndarray, tuple[int, ...], float]]]] = {
    # Digits (cap height ~ 0.95)
    "0": (0.82, [_g_entry([(0.46, 0.94), (0.18, 0.80), (0.10, 0.45), (0.24, 0.06), (0.50, 0.00), (0.72, 0.20), (0.74, 0.62), (0.58, 0.92), (0.44, 0.94)])]),
    "1": (0.62, [_g_entry([(0.16, 0.72), (0.42, 0.95), (0.42, 0.00)], cusps=(1,)), _g_entry([(0.18, 0.00), (0.56, 0.00)])]),
    "2": (0.80, [_g_entry([(0.14, 0.76), (0.34, 0.95), (0.62, 0.93), (0.72, 0.74), (0.54, 0.46), (0.12, 0.00), (0.46, -0.01), (0.74, 0.01)], cusps=(5,))]),
    "3": (0.80, [_g_entry([(0.16, 0.82), (0.44, 0.95), (0.68, 0.82), (0.62, 0.56), (0.34, 0.48), (0.66, 0.38), (0.70, 0.14), (0.42, 0.00), (0.14, 0.12)], cusps=(4,))]),
    "4": (0.82, [_g_entry([(0.54, 0.95), (0.10, 0.30), (0.76, 0.30)], cusps=(1,)), _g_entry([(0.58, 0.64), (0.58, 0.00)])]),
    "5": (0.80, [_g_entry([(0.22, 0.94), (0.18, 0.54), (0.52, 0.58), (0.72, 0.36), (0.64, 0.08), (0.36, 0.00), (0.14, 0.12)], cusps=(1,)), _g_entry([(0.22, 0.94), (0.72, 0.95)])]),
    "6": (0.80, [_g_entry([(0.66, 0.88), (0.44, 0.96), (0.18, 0.74), (0.12, 0.32), (0.28, 0.02), (0.58, 0.02), (0.72, 0.26), (0.58, 0.48), (0.24, 0.42)])]),
    "7": (0.76, [_g_entry([(0.14, 0.94), (0.70, 0.94), (0.30, 0.00)], cusps=(1,)), _g_entry([(0.26, 0.48), (0.58, 0.48)])]),
    "8": (0.80, [_g_entry([(0.44, 0.50), (0.18, 0.68), (0.24, 0.92), (0.58, 0.94), (0.68, 0.72), (0.44, 0.50), (0.14, 0.28), (0.20, 0.02), (0.58, 0.02), (0.70, 0.26), (0.44, 0.50)])]),
    "9": (0.80, [_g_entry([(0.68, 0.68), (0.52, 0.46), (0.22, 0.50), (0.14, 0.74), (0.34, 0.95), (0.64, 0.90), (0.70, 0.62), (0.58, 0.20), (0.36, 0.00)])]),

    # Lowercase letters (x-height ~ 0.60)
    "a": (0.76, [_g_entry([(0.60, 0.46), (0.42, 0.58), (0.18, 0.48), (0.14, 0.18), (0.32, 0.00), (0.54, 0.14), (0.60, 0.54), (0.60, 0.04), (0.70, 0.00)], cusps=(6,))]),
    "b": (0.76, [_g_entry([(0.18, 0.96), (0.18, 0.00), (0.22, 0.36), (0.46, 0.56), (0.66, 0.42), (0.64, 0.14), (0.40, 0.00), (0.18, 0.10)], cusps=(1,))]),
    "c": (0.68, [_g_entry([(0.60, 0.48), (0.40, 0.58), (0.16, 0.44), (0.14, 0.16), (0.36, 0.00), (0.60, 0.10)])]),
    "d": (0.76, [_g_entry([(0.58, 0.46), (0.38, 0.58), (0.16, 0.44), (0.14, 0.14), (0.36, 0.00), (0.58, 0.18), (0.62, 0.96), (0.60, 0.04), (0.70, 0.00)], cusps=(6,))]),
    "e": (0.72, [_g_entry([(0.16, 0.30), (0.56, 0.34), (0.58, 0.52), (0.38, 0.58), (0.16, 0.42), (0.14, 0.14), (0.38, 0.00), (0.62, 0.10)])]),
    "f": (0.60, [_g_entry([(0.54, 0.88), (0.38, 0.96), (0.28, 0.78), (0.26, 0.00)]), _g_entry([(0.10, 0.54), (0.48, 0.54)])]),
    "g": (0.76, [_g_entry([(0.58, 0.48), (0.38, 0.58), (0.16, 0.44), (0.14, 0.14), (0.36, 0.00), (0.58, 0.22), (0.60, 0.54), (0.58, -0.22), (0.38, -0.34), (0.18, -0.22)], cusps=(6,))]),
    "h": (0.76, [_g_entry([(0.18, 0.96), (0.18, 0.00), (0.24, 0.38), (0.46, 0.56), (0.62, 0.42), (0.62, 0.02), (0.70, 0.00)], cusps=(1,))]),
    "i": (0.42, [_g_entry([(0.20, 0.56), (0.20, 0.02), (0.28, 0.00)]), _g_entry([(0.19, 0.78), (0.23, 0.78)])]),
    "j": (0.46, [_g_entry([(0.28, 0.56), (0.28, -0.20), (0.14, -0.32), (0.04, -0.22)]), _g_entry([(0.27, 0.78), (0.31, 0.78)])]),
    "k": (0.72, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.58, 0.54), (0.20, 0.26), (0.62, 0.00)], cusps=(1,))]),
    "l": (0.42, [_g_entry([(0.20, 0.96), (0.20, 0.04), (0.32, 0.00)])]),
    "m": (1.02, [_g_entry([(0.14, 0.56), (0.14, 0.00), (0.20, 0.40), (0.36, 0.56), (0.50, 0.38), (0.50, 0.00), (0.56, 0.40), (0.74, 0.56), (0.86, 0.38), (0.86, 0.02), (0.94, 0.00)], cusps=(1, 5))]),
    "n": (0.76, [_g_entry([(0.16, 0.56), (0.16, 0.00), (0.24, 0.38), (0.46, 0.56), (0.60, 0.40), (0.60, 0.02), (0.68, 0.00)], cusps=(1,))]),
    "o": (0.72, [_g_entry([(0.40, 0.58), (0.18, 0.46), (0.14, 0.18), (0.34, 0.00), (0.58, 0.14), (0.58, 0.44), (0.38, 0.58)])]),
    "p": (0.76, [_g_entry([(0.18, 0.56), (0.18, -0.32)]), _g_entry([(0.18, 0.42), (0.42, 0.58), (0.62, 0.44), (0.60, 0.14), (0.38, 0.00), (0.18, 0.12)])]),
    "q": (0.76, [_g_entry([(0.58, 0.48), (0.38, 0.58), (0.16, 0.44), (0.14, 0.14), (0.36, 0.00), (0.58, 0.22), (0.60, 0.54), (0.60, -0.32), (0.70, -0.18)], cusps=(6, 7))]),
    "r": (0.58, [_g_entry([(0.16, 0.56), (0.16, 0.00), (0.22, 0.40), (0.42, 0.56), (0.52, 0.50)], cusps=(1,))]),
    "s": (0.66, [_g_entry([(0.56, 0.48), (0.36, 0.58), (0.16, 0.46), (0.26, 0.32), (0.52, 0.24), (0.56, 0.08), (0.34, 0.00), (0.14, 0.08)])]),
    "t": (0.56, [_g_entry([(0.26, 0.86), (0.26, 0.08), (0.38, 0.00), (0.48, 0.06)]), _g_entry([(0.10, 0.54), (0.46, 0.54)])]),
    "u": (0.76, [_g_entry([(0.16, 0.56), (0.16, 0.14), (0.34, 0.00), (0.54, 0.16), (0.58, 0.56), (0.58, 0.02), (0.68, 0.00)], cusps=(4,))]),
    "v": (0.70, [_g_entry([(0.12, 0.56), (0.35, 0.00), (0.60, 0.56)], cusps=(1,))]),
    "w": (0.96, [_g_entry([(0.10, 0.56), (0.28, 0.00), (0.48, 0.46), (0.68, 0.00), (0.86, 0.56)], cusps=(1, 2, 3))]),
    # Handwritten curved math 'x' (back-to-back C curves, distinct from multiplication ×)
    "x": (0.74, [_g_entry([(0.14, 0.52), (0.32, 0.56), (0.38, 0.28), (0.26, 0.02), (0.10, 0.04)]), _g_entry([(0.62, 0.52), (0.44, 0.54), (0.38, 0.28), (0.48, 0.02), (0.66, 0.04)])]),
    "y": (0.74, [_g_entry([(0.14, 0.56), (0.20, 0.14), (0.38, 0.02), (0.56, 0.24), (0.60, 0.56), (0.56, -0.22), (0.36, -0.34), (0.18, -0.22)], cusps=(4,))]),
    "z": (0.70, [_g_entry([(0.14, 0.56), (0.58, 0.56), (0.14, 0.00), (0.60, 0.00)], cusps=(1, 2))]),

    # Uppercase letters
    "A": (0.86, [_g_entry([(0.12, 0.00), (0.44, 0.96), (0.76, 0.00)], cusps=(1,)), _g_entry([(0.24, 0.34), (0.64, 0.34)])]),
    "B": (0.84, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.18, 0.96), (0.56, 0.94), (0.68, 0.74), (0.52, 0.52), (0.20, 0.50), (0.60, 0.44), (0.72, 0.20), (0.54, 0.00), (0.18, 0.00)], cusps=(4,))]),
    "C": (0.82, [_g_entry([(0.70, 0.82), (0.46, 0.96), (0.18, 0.74), (0.14, 0.28), (0.38, 0.00), (0.70, 0.14)])]),
    "D": (0.84, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.18, 0.96), (0.58, 0.88), (0.74, 0.50), (0.58, 0.10), (0.18, 0.00)])]),
    "E": (0.78, [_g_entry([(0.66, 0.96), (0.18, 0.96), (0.18, 0.00), (0.68, 0.00)], cusps=(1, 2)), _g_entry([(0.18, 0.50), (0.56, 0.50)])]),
    "F": (0.76, [_g_entry([(0.66, 0.96), (0.18, 0.96), (0.18, 0.00)], cusps=(1,)), _g_entry([(0.18, 0.50), (0.56, 0.50)])]),
    "G": (0.86, [_g_entry([(0.70, 0.82), (0.46, 0.96), (0.18, 0.72), (0.14, 0.26), (0.40, 0.00), (0.70, 0.16), (0.72, 0.44), (0.48, 0.44)], cusps=(6,))]),
    "H": (0.84, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.68, 0.96), (0.68, 0.00)]), _g_entry([(0.18, 0.50), (0.68, 0.50)])]),
    "I": (0.48, [_g_entry([(0.24, 0.96), (0.24, 0.00)]), _g_entry([(0.12, 0.96), (0.36, 0.96)]), _g_entry([(0.12, 0.00), (0.36, 0.00)])]),
    "J": (0.68, [_g_entry([(0.52, 0.96), (0.52, 0.24), (0.34, 0.00), (0.14, 0.14)])]),
    "K": (0.82, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.68, 0.96), (0.20, 0.46), (0.70, 0.00)], cusps=(1,))]),
    "L": (0.74, [_g_entry([(0.18, 0.96), (0.18, 0.00), (0.64, 0.00)], cusps=(1,))]),
    "M": (0.98, [_g_entry([(0.14, 0.00), (0.18, 0.96), (0.49, 0.34), (0.80, 0.96), (0.84, 0.00)], cusps=(1, 2, 3))]),
    "N": (0.86, [_g_entry([(0.18, 0.00), (0.18, 0.96), (0.70, 0.00), (0.70, 0.96)], cusps=(1, 2))]),
    "O": (0.86, [_g_entry([(0.44, 0.96), (0.16, 0.76), (0.14, 0.28), (0.42, 0.00), (0.72, 0.26), (0.70, 0.76), (0.44, 0.96)])]),
    "P": (0.80, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.18, 0.96), (0.58, 0.92), (0.68, 0.70), (0.52, 0.48), (0.18, 0.48)])]),
    "Q": (0.86, [_g_entry([(0.44, 0.96), (0.16, 0.76), (0.14, 0.28), (0.42, 0.00), (0.72, 0.26), (0.70, 0.76), (0.44, 0.96)]), _g_entry([(0.50, 0.22), (0.76, -0.06)])]),
    "R": (0.82, [_g_entry([(0.18, 0.96), (0.18, 0.00)]), _g_entry([(0.18, 0.96), (0.58, 0.92), (0.68, 0.70), (0.52, 0.48), (0.18, 0.48), (0.70, 0.00)], cusps=(4,))]),
    "S": (0.78, [_g_entry([(0.66, 0.84), (0.42, 0.96), (0.18, 0.80), (0.28, 0.56), (0.60, 0.40), (0.66, 0.14), (0.40, 0.00), (0.14, 0.12)])]),
    "T": (0.78, [_g_entry([(0.10, 0.96), (0.68, 0.96)]), _g_entry([(0.39, 0.96), (0.39, 0.00)])]),
    "U": (0.84, [_g_entry([(0.16, 0.96), (0.16, 0.28), (0.38, 0.00), (0.66, 0.24), (0.68, 0.96)])]),
    "V": (0.82, [_g_entry([(0.12, 0.96), (0.41, 0.00), (0.70, 0.96)], cusps=(1,))]),
    "W": (1.06, [_g_entry([(0.10, 0.96), (0.32, 0.00), (0.53, 0.62), (0.74, 0.00), (0.96, 0.96)], cusps=(1, 2, 3))]),
    "X": (0.82, [_g_entry([(0.14, 0.96), (0.68, 0.00)]), _g_entry([(0.68, 0.96), (0.14, 0.00)])]),
    "Y": (0.80, [_g_entry([(0.12, 0.96), (0.40, 0.46), (0.68, 0.96)], cusps=(1,)), _g_entry([(0.40, 0.46), (0.40, 0.00)])]),
    "Z": (0.80, [_g_entry([(0.14, 0.96), (0.68, 0.96), (0.14, 0.00), (0.68, 0.00)], cusps=(1, 2))]),

    # Math operators, delimiters, Greek symbols
    "+": (0.78, [_g_entry([(0.39, 0.68), (0.39, 0.12)]), _g_entry([(0.12, 0.40), (0.66, 0.40)])]),
    "-": (0.72, [_g_entry([(0.12, 0.40), (0.60, 0.40)])]),
    "=": (0.78, [_g_entry([(0.12, 0.50), (0.66, 0.50)]), _g_entry([(0.12, 0.28), (0.66, 0.28)])]),
    "/": (0.56, [_g_entry([(0.12, -0.06), (0.44, 0.96)])]),
    "*": (0.64, [_g_entry([(0.32, 0.68), (0.32, 0.24)]), _g_entry([(0.12, 0.56), (0.52, 0.36)]), _g_entry([(0.52, 0.56), (0.12, 0.36)])]),
    "·": (0.42, [_g_entry([(0.18, 0.40), (0.24, 0.42), (0.20, 0.38)])]),
    "±": (0.80, [_g_entry([(0.40, 0.78), (0.40, 0.26)]), _g_entry([(0.14, 0.52), (0.66, 0.52)]), _g_entry([(0.14, 0.14), (0.66, 0.14)])]),
    "×": (0.74, [_g_entry([(0.14, 0.62), (0.60, 0.16)]), _g_entry([(0.60, 0.62), (0.14, 0.16)])]),
    "÷": (0.78, [_g_entry([(0.12, 0.40), (0.66, 0.40)]), _g_entry([(0.37, 0.62), (0.41, 0.62)]), _g_entry([(0.37, 0.18), (0.41, 0.18)])]),
    "(": (0.44, [_g_entry([(0.34, 1.02), (0.16, 0.68), (0.16, 0.22), (0.34, -0.14)])]),
    ")": (0.44, [_g_entry([(0.10, 1.02), (0.28, 0.68), (0.28, 0.22), (0.10, -0.14)])]),
    "[": (0.46, [_g_entry([(0.34, 1.02), (0.14, 1.02), (0.14, -0.14), (0.34, -0.14)], cusps=(1, 2))]),
    "]": (0.46, [_g_entry([(0.12, 1.02), (0.32, 1.02), (0.32, -0.14), (0.12, -0.14)], cusps=(1, 2))]),
    "{": (0.50, [_g_entry([(0.38, 1.02), (0.22, 0.88), (0.24, 0.54), (0.10, 0.44), (0.24, 0.34), (0.22, 0.00), (0.38, -0.14)], cusps=(3,))]),
    "}": (0.50, [_g_entry([(0.12, 1.02), (0.28, 0.88), (0.26, 0.54), (0.40, 0.44), (0.26, 0.34), (0.28, 0.00), (0.12, -0.14)], cusps=(3,))]),
    ",": (0.36, [_g_entry([(0.20, 0.10), (0.18, -0.08), (0.08, -0.22)])]),
    ".": (0.34, [_g_entry([(0.14, 0.04), (0.18, 0.04)])]),
    ":": (0.36, [_g_entry([(0.16, 0.48), (0.20, 0.48)]), _g_entry([(0.16, 0.08), (0.20, 0.08)])]),
    ";": (0.38, [_g_entry([(0.18, 0.48), (0.22, 0.48)]), _g_entry([(0.20, 0.12), (0.18, -0.06), (0.08, -0.20)])]),
    "?": (0.64, [_g_entry([(0.14, 0.78), (0.34, 0.95), (0.54, 0.82), (0.50, 0.60), (0.32, 0.44), (0.32, 0.24)]), _g_entry([(0.30, 0.04), (0.34, 0.04)])]),
    "!": (0.38, [_g_entry([(0.19, 0.95), (0.19, 0.24)]), _g_entry([(0.17, 0.04), (0.21, 0.04)])]),
    "<": (0.72, [_g_entry([(0.58, 0.68), (0.14, 0.40), (0.58, 0.12)], cusps=(1,))]),
    ">": (0.72, [_g_entry([(0.14, 0.68), (0.58, 0.40), (0.14, 0.12)], cusps=(1,))]),
    "≤": (0.76, [_g_entry([(0.62, 0.74), (0.14, 0.48), (0.62, 0.24)], cusps=(1,)), _g_entry([(0.14, 0.10), (0.62, 0.10)])]),
    "≥": (0.76, [_g_entry([(0.14, 0.74), (0.62, 0.48), (0.14, 0.24)], cusps=(1,)), _g_entry([(0.14, 0.10), (0.62, 0.10)])]),
    "≠": (0.78, [_g_entry([(0.12, 0.50), (0.66, 0.50)]), _g_entry([(0.12, 0.28), (0.66, 0.28)]), _g_entry([(0.20, 0.06), (0.58, 0.72)])]),
    "→": (1.02, [_g_entry([(0.10, 0.40), (0.90, 0.40)]), _g_entry([(0.68, 0.58), (0.90, 0.40), (0.68, 0.22)], cusps=(1,))]),
    "⇒": (1.10, [_g_entry([(0.10, 0.50), (0.86, 0.50)]), _g_entry([(0.10, 0.30), (0.86, 0.30)]), _g_entry([(0.66, 0.64), (0.96, 0.40), (0.66, 0.16)], cusps=(1,))]),
    "π": (0.82, [_g_entry([(0.10, 0.54), (0.44, 0.58), (0.74, 0.58)]), _g_entry([(0.28, 0.56), (0.24, 0.00)]), _g_entry([(0.56, 0.56), (0.56, 0.10), (0.64, 0.00), (0.72, 0.08)])]),
    "Δ": (0.86, [_g_entry([(0.12, 0.04), (0.44, 0.94), (0.74, 0.04), (0.12, 0.04)], cusps=(1, 2))]),
    "α": (0.80, [_g_entry([(0.64, 0.52), (0.42, 0.04), (0.20, 0.02), (0.12, 0.26), (0.24, 0.54), (0.44, 0.50), (0.56, 0.12), (0.68, 0.02)])]),
    "β": (0.74, [_g_entry([(0.18, -0.24), (0.22, 0.80), (0.44, 0.96), (0.62, 0.80), (0.46, 0.54), (0.30, 0.52), (0.58, 0.42), (0.62, 0.12), (0.38, 0.00), (0.20, 0.12)], cusps=(5,))]),
    "θ": (0.72, [_g_entry([(0.42, 0.94), (0.18, 0.72), (0.16, 0.22), (0.34, 0.00), (0.56, 0.22), (0.56, 0.74), (0.42, 0.94)]), _g_entry([(0.18, 0.48), (0.56, 0.48)])]),
    "∞": (1.00, [_g_entry([(0.50, 0.38), (0.28, 0.56), (0.12, 0.38), (0.28, 0.18), (0.50, 0.38), (0.72, 0.56), (0.88, 0.38), (0.72, 0.18), (0.50, 0.38)])]),
    "∫": (0.56, [_g_entry([(0.46, 0.96), (0.34, 1.04), (0.28, 0.82), (0.26, 0.04), (0.20, -0.22), (0.08, -0.14)])]),
    "∑": (0.84, [_g_entry([(0.70, 0.94), (0.14, 0.94), (0.46, 0.48), (0.14, 0.00), (0.72, 0.00)], cusps=(1, 2, 3))]),
    # Greek letters used throughout statistics solutions (Poisson MGF etc.)
    "λ": (0.74, [_g_entry([(0.44, 0.96), (0.30, 0.48), (0.12, 0.04)], cusps=(1,)),
                 _g_entry([(0.30, 0.48), (0.46, 0.56), (0.62, 0.28), (0.64, 0.04)], cusps=(1,))]),
    "Σ": (0.84, [_g_entry([(0.70, 0.94), (0.14, 0.94), (0.46, 0.48), (0.14, 0.00), (0.72, 0.00)], cusps=(1, 2, 3))]),
    "μ": (0.78, [_g_entry([(0.16, 0.56), (0.16, 0.14), (0.34, 0.00), (0.54, 0.16), (0.58, 0.56), (0.58, 0.02), (0.68, 0.00)], cusps=(4,)),
                _g_entry([(0.16, 0.10), (0.22, -0.14), (0.36, -0.24)])]),
    "Π": (0.86, [_g_entry([(0.16, 0.96), (0.16, 0.00)]), _g_entry([(0.66, 0.96), (0.66, 0.00)]), _g_entry([(0.16, 0.96), (0.66, 0.96)])]),
}

# Turkish character extensions built cleanly from base glyphs + diacritics
_TURKISH_DIACRITICS: dict[str, tuple[str, list[tuple[np.ndarray, tuple[int, ...], float]]]] = {
    "ç": ("c", [_g_entry([(0.38, 0.00), (0.32, -0.16), (0.44, -0.18)])]),
    "Ç": ("C", [_g_entry([(0.44, 0.00), (0.38, -0.16), (0.50, -0.18)])]),
    "ğ": ("g", [_g_entry([(0.24, 0.72), (0.38, 0.66), (0.52, 0.72)])]),
    "Ğ": ("G", [_g_entry([(0.30, 1.08), (0.44, 1.02), (0.58, 1.08)])]),
    "ı": ("i", []),
    "İ": ("I", [_g_entry([(0.22, 1.12), (0.26, 1.12)])]),
    "ö": ("o", [_g_entry([(0.26, 0.74), (0.30, 0.74)]), _g_entry([(0.46, 0.74), (0.50, 0.74)])]),
    "Ö": ("O", [_g_entry([(0.30, 1.10), (0.34, 1.10)]), _g_entry([(0.54, 1.10), (0.58, 1.10)])]),
    "ş": ("s", [_g_entry([(0.36, 0.00), (0.30, -0.16), (0.42, -0.18)])]),
    "Ş": ("S", [_g_entry([(0.42, 0.00), (0.36, -0.16), (0.48, -0.18)])]),
    "ü": ("u", [_g_entry([(0.24, 0.74), (0.28, 0.74)]), _g_entry([(0.46, 0.74), (0.50, 0.74)])]),
    "Ü": ("U", [_g_entry([(0.28, 1.10), (0.32, 1.10)]), _g_entry([(0.52, 1.10), (0.56, 1.10)])]),
}

_EXTRA_GLYPHS: dict[str, tuple[float, list[tuple[np.ndarray, tuple[int, ...], float]]]] = {
    "^": (0.56, [_g_entry([(0.12, 0.72), (0.28, 0.96), (0.44, 0.72)], cusps=(1,))]),
    "~": (0.72, [_g_entry([(0.08, 0.42), (0.24, 0.56), (0.48, 0.34), (0.64, 0.48)])]),
    "≈": (0.76, [
        _g_entry([(0.08, 0.54), (0.24, 0.66), (0.50, 0.46), (0.68, 0.58)]),
        _g_entry([(0.08, 0.30), (0.24, 0.42), (0.50, 0.22), (0.68, 0.34)]),
    ]),
    "%": (0.86, [
        _g_entry([(0.20, 0.86), (0.10, 0.80), (0.12, 0.68), (0.24, 0.66), (0.30, 0.78), (0.20, 0.86)]),
        _g_entry([(0.70, 0.90), (0.18, 0.04)]),
        _g_entry([(0.66, 0.28), (0.56, 0.22), (0.58, 0.10), (0.70, 0.08), (0.76, 0.20), (0.66, 0.28)]),
    ]),
    "'": (0.26, [_g_entry([(0.14, 0.96), (0.10, 0.72)])]),
    "′": (0.26, [_g_entry([(0.16, 0.98), (0.08, 0.70)])]),
    "_": (0.64, [_g_entry([(0.08, 0.02), (0.56, 0.02)])]),
}

_SUPERSCRIPT_DIGITS = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}

_SYMBOL_ALIASES = {
    "cdot": "·",
    "pm": "±",
    "times": "×",
    "div": "÷",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "neq": "≠",
    "approx": "≈",
    "to": "→",
    "rightarrow": "→",
    "implies": "⇒",
    "Rightarrow": "⇒",
    "pi": "π",
    "Delta": "Δ",
    "alpha": "α",
    "beta": "β",
    "theta": "θ",
    "infty": "∞",
    "int": "∫",
    "sum": "∑",
    "lambda": "λ",
    "Sigma": "Σ",
    "mu": "μ",
    "Pi": "Π",
    "prod": "Π",
}


class HumanStyleAllographProvider(AllographProvider):
    """Generates natural human-style curved glyphs with consistent personal style & organic jitter."""

    def __init__(self, style: WriterStyle | None = None):
        self.style = style or WriterStyle()

    def _lookup_raw(self, symbol: str) -> tuple[float, list[tuple[np.ndarray, tuple[int, ...], float]]]:
        sym = _SYMBOL_ALIASES.get(symbol, symbol)
        if sym in (" ", "\t", "space"):
            return 0.45, []
        if sym == ";":
            return _RAW_GLYPHS[";"]
        if sym in _RAW_GLYPHS:
            return _RAW_GLYPHS[sym]
        if sym in _EXTRA_GLYPHS:
            return _EXTRA_GLYPHS[sym]
        if sym in _SUPERSCRIPT_DIGITS:
            w, base_strokes = _RAW_GLYPHS[_SUPERSCRIPT_DIGITS[sym]]
            sup_strokes = [
                (pts * np.array([0.55, 0.55]) + np.array([0.04, 0.52]), cusps, spd)
                for pts, cusps, spd in base_strokes
            ]
            return w * 0.60, sup_strokes
        if sym == "ı":
            # Dotless lowercase i: only the stem stroke
            w, strokes = _RAW_GLYPHS["i"]
            return w, strokes[:1]
        if sym in _TURKISH_DIACRITICS:
            base_ch, extra = _TURKISH_DIACRITICS[sym]
            w, base_strokes = _RAW_GLYPHS[base_ch]
            return w, list(base_strokes) + list(extra)
        # Fallback unknown glyph to small dash
        return 0.60, [_g_entry([(0.15, 0.35), (0.45, 0.35)])]

    def get_glyph(self, symbol: str, rng: np.random.Generator) -> tuple[list[StrokeSpec], float]:
        aspect, raw_strokes = self._lookup_raw(symbol)
        if not raw_strokes:
            return [], aspect

        sx = 1.0 + float(rng.normal(0.0, self.style.width_jitter))
        sy = 1.0 + float(rng.normal(0.0, self.style.height_jitter))
        dy_base = float(rng.normal(0.0, self.style.baseline_jitter))
        tan_slant = float(np.tan(self.style.slant_rad + rng.normal(0.0, 0.015)))

        specs: list[StrokeSpec] = []
        for pts_raw, cusps, spd in raw_strokes:
            pts = pts_raw.copy()
            if len(pts) > 2:
                jitter = rng.normal(0.0, self.style.ctrl_jitter, size=pts.shape)
                # Preserve exact cusp closure if closed
                pts = pts + jitter
            else:
                pts = pts + rng.normal(0.0, self.style.ctrl_jitter * 0.5, size=pts.shape)

            pts[:, 0] *= sx
            pts[:, 1] = pts[:, 1] * sy + dy_base
            # Apply human right slant around mid-x-height
            pts[:, 0] += tan_slant * pts[:, 1]

            specs.append(StrokeSpec(points=pts, cusps=cusps, speed_scale=spd))

        return specs, aspect * sx
