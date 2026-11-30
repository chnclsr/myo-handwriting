"""Backwards-compatible motor trajectory planner interface.

Delegates glyph generation, 2D LaTeX layout, and 2/3-Power-Law human stroke kinematics
to allograph_engine.py and math_composer.py.
"""

import numpy as np

from myo_handwriting.writing.allograph_engine import HumanStyleAllographProvider
from myo_handwriting.writing.math_composer import DiagramSpec, PageComposer


def plan_math_solution(
    lines: list[str],
    paper_pos: np.ndarray,
    dt: float = 0.002,
    char_w: float = 0.010,
    char_h: float = 0.010,
    line_spacing: float = 0.026,
    lift_z: float = 0.004,
    diagram: DiagramSpec | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (targets [N, 3], pen_down [N]) for multi-line 2D math writing."""
    composer = PageComposer(
        paper_pos=paper_pos,
        dt=dt,
        provider=HumanStyleAllographProvider(),
        seed=seed,
    )
    traj = composer.compose(
        latex_lines=lines,
        diagram=diagram,
        char_h=char_h,
        start_hover_z=lift_z,
    )
    return traj.targets, traj.pen_down
