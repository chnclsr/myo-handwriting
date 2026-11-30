"""Gate progress along a planned stroke using the simulated nib's feedback."""


INK_FORCE_N = 0.05


class StrokePacer:
    """Hold the current sample during touchdown, loss of ink, or excessive XY lag."""

    def __init__(self, dt: float):
        self.dt = dt
        self.hold_ticks = 0
        self.corrections = 0
        self.extra_steps = 0

    def needs_hold(self, sample: int, pen_down: bool, xy_error_m: float, force_n: float) -> bool:
        # Hysteresis lets the nib settle before restarting a suspended stroke.
        tolerance_m = 0.0004 if self.hold_ticks else 0.001
        if not pen_down or (force_n > INK_FORCE_N and xy_error_m <= tolerance_m):
            self.hold_ticks = 0
            return False

        if self.hold_ticks * self.dt >= 0.4:
            raise RuntimeError(
                f"Pen could not recover at sample {sample} after 0.4 s "
                f"(XY error {xy_error_m * 1000:.2f} mm, nib force {force_n:.3f} N)."
            )
        if self.hold_ticks == 0:
            self.corrections += 1
        self.hold_ticks += 1
        self.extra_steps += 1
        return True
