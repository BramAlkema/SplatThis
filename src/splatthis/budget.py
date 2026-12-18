"""Soft time limits for greedy placement and synchronized refinement."""

import math
import time


class FitBudget:
    """Stop adding work while there is still time to write the result.

    Wall time starts when convert() starts. Each shape and gradient update
    is indivisible. A slow first kernel, diagnostics or I/O can overrun.
    """

    def __init__(
        self,
        seconds: float,
        start: float,
        fmt: str,
        diagnostics: bool,
        refine: bool,
        *,
        fast: bool = False,
        rescale: bool = False,
    ):
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be finite and positive")
        self.end = start + seconds
        self.start = start
        self.fmt = fmt
        self.diagnostics = diagnostics
        self.fast = fast
        self.rescale = rescale
        self.placement_fraction = 0.55 if refine else 1.0
        self.count = 0
        self.placement_limited = False
        self.refinement_limited = False
        self.last_check = None
        self.step_seconds = 0.0

    def reserve(self, count: int) -> float:
        # Rounded-up per-shape estimates from the 500-shape corpus runs.
        # EPUB's raster cover accounts for most of the cost of 'all'.
        per_shape = {"epub": 0.0012, "all": 0.0015, "pptx": 0.0001}.get(
            self.fmt, 0.00006
        )
        # Scoring also has a fixed cost, especially for short conversions.
        diagnostics = 0.16 + count * 0.00035 if self.diagnostics else 0.0
        fixed = 0.0
        if self.fast:
            # Rebuild the fitted scene once, map back to the output canvas
            # and leave time for the writer (including gzip for SVGZ).
            fixed = 0.01
            if self.fmt in ("svg", "svgz"):
                per_shape = 0.00004
                if self.fmt == "svgz":
                    fixed += 0.05
            elif self.fmt == "pptx":
                per_shape = 0.00009
            if self.rescale:
                per_shape += 0.000025
        return fixed + count * per_shape + diagnostics

    def stop_placement(self, count: int) -> bool:
        self.count = count
        elapsed = time.perf_counter() - self.start
        available = self.end - self.start - self.reserve(count)
        self.placement_limited = elapsed >= available * self.placement_fraction
        return self.placement_limited

    def begin_stage(self, count: int) -> bool:
        self.count = count
        self.last_check = None
        return not self.stop_refinement()

    def stop_pass(self, durations: list[float] | None = None) -> bool:
        """Predict a whole learned pass at its start, then check time per tile."""
        estimate = 1.05 * max(durations[-2:]) if durations else 0.0
        self.refinement_limited = (
            time.perf_counter() + estimate + self.reserve(self.count) >= self.end
        )
        return self.refinement_limited

    def stop_refinement(self) -> bool:
        now = time.perf_counter()
        if self.last_check is not None:
            duration = now - self.last_check
            self.step_seconds = (
                duration
                if not self.step_seconds
                else 0.7 * self.step_seconds + 0.3 * duration
            )
        self.last_check = now
        # Budget for the next update and final evaluation of its parameters.
        self.refinement_limited = (
            now + 2 * self.step_seconds + self.reserve(self.count) >= self.end
        )
        return self.refinement_limited
