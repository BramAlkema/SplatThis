"""Shared MLX import and Metal-device availability checks.

Importing :mod:`mlx.core` is not sufficient to prove that MLX can execute.
Headless, virtualized, or sandboxed macOS sessions can have the package
installed while exposing no Metal device.  Keep that distinction in one place
so the CLI can fall back to Torch before starting a long optimization run.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - import depends on the host platform.
    import mlx.core as mx
except Exception:  # pragma: no cover - optional dependency guard.
    mx = None  # type: ignore[assignment]


def is_mlx_imported() -> bool:
    """Return whether the optional MLX package imported successfully."""

    return mx is not None


def is_mlx_available() -> bool:
    """Return whether MLX can execute on an available Metal device."""

    if mx is None:
        return False
    metal = getattr(mx, "metal", None)
    probe = getattr(metal, "is_available", None)
    try:
        if mx.default_device() != mx.gpu:
            return False
        if probe is not None and not bool(probe()):
            return False
    except Exception:
        return False
    # Some sandboxed sessions report Metal as present but fail on allocation.
    try:
        probe_array = mx.ones((2, 2), dtype=mx.float32)
        mx.eval(probe_array @ probe_array)
        return True
    except Exception:
        return False


def require_mlx(feature: str) -> Any:
    """Return ``mlx.core`` or raise an actionable environment error."""

    if mx is None:
        raise RuntimeError(
            f"MLX is not installed. Install `splatthis[mlx]` to use {feature}."
        )
    if not is_mlx_available():
        raise RuntimeError(
            "MLX is installed but no Metal device is available. "
            f"{feature} requires an Apple-Silicon Metal session; use "
            "`--optimizer-backend torch` in headless, sandboxed, or virtualized "
            "environments."
        )
    return mx
