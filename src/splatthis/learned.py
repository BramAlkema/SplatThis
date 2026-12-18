"""Greedy alpha-over fitting with circular or learned ellipse proposals."""

import logging
from collections.abc import Callable
from functools import lru_cache
from importlib.resources import files
from math import atan2, cos, hypot, sin, sqrt

import numpy as np

from . import hardware
from .color import linear_to_srgb_float32, srgb_to_linear_float32
from .splat import GaussianSplat, RawSplat

_BLOCK = 8
_PATCH = np.arange(-4, 5)


Layers = tuple[tuple[np.ndarray, np.ndarray], ...]
Predictor = Callable[[np.ndarray, Layers], np.ndarray]


@lru_cache(maxsize=3)
def load_model(name: str, sizes: tuple[int, ...]) -> Layers:
    """Load consecutive row-major weight matrices and biases once, in FP32."""
    blob = files("splatthis").joinpath("data", name).read_bytes()
    dtype = "<f2" if name.endswith(".f16") else "<f4"
    weights = np.frombuffer(blob, dtype=dtype).astype(np.float32, copy=False)
    if (
        weights.size != sum((a + 1) * b for a, b in zip(sizes, sizes[1:]))
        or not np.isfinite(weights).all()
    ):
        raise ValueError(f"Invalid model weights in {name}")
    layers = []
    for inputs, outputs in zip(sizes, sizes[1:]):
        end = inputs * outputs
        layers.append(
            (weights[:end].reshape(outputs, inputs), weights[end : end + outputs])
        )
        weights = weights[end + outputs :]
    return tuple(layers)


def network(x: np.ndarray, layers: Layers) -> np.ndarray:
    """Dense ReLU layers with a linear output. Check results directly because
    Accelerate can set spurious floating-point flags during matrix products.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i, (weight, bias) in enumerate(layers):
            x = x @ weight.T + bias
            if not np.isfinite(x).all():
                raise FloatingPointError("Non-finite model activation")
            if i < len(layers) - 1:
                np.maximum(x, 0, out=x)
    return x


def batched_predictor(backend: str = "auto") -> tuple[str, Predictor]:
    """Select once per fit. Small sequential placement calls stay on NumPy."""
    if backend == "numpy":
        return "numpy", network
    if backend not in ("auto", "mlx"):
        raise ValueError(f"Unknown inference backend: {backend}")

    if backend == "auto" and hardware.apple_chip() != "M5":
        return "numpy", network

    from .mlx_runtime import is_mlx_available, mx

    if not is_mlx_available():
        logging.getLogger(__name__).warning("MLX GPU unavailable. Using NumPy.")
        return "numpy", network

    def predict(x: np.ndarray, layers: Layers) -> np.ndarray:
        z = mx.array(x, dtype=mx.float32)
        for i, (weight, bias) in enumerate(layers):
            # M5 can truncate FP32 inputs to TF32 for matrix products. Our
            # weights already fit in FP16. Multiply the rounded activations
            # and their remainder separately to keep the low bits locally.
            w = mx.array(weight).T
            high = z.astype(mx.float16).astype(mx.float32)
            z = (high @ w) + ((z - high) @ w) + mx.array(bias)
            if i < len(layers) - 1:
                z = mx.maximum(z, 0)
        result = np.asarray(z)
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite MLX model activation")
        return result

    return "mlx", predict


def _layers() -> Layers:
    return load_model("ellipse.f32", (81, 32, 32, 5))


def _predict(patches: np.ndarray) -> np.ndarray:
    return np.tanh(network(patches, _layers()))


def _patches(target, pixels, x, y, steps):
    height, width = pixels.shape[:2]
    offsets = np.outer(steps, _PATCH)
    xs = (x + offsets[:, None, :]).clip(0, width - 1)
    ys = (y + offsets[:, :, None]).clip(0, height - 1)
    center = target[y, x] - pixels[y, x]
    samples = target[ys, xs] - pixels[ys, xs]
    patches = np.einsum("...c,c->...", samples, center) / max(center @ center, 1e-5)
    return patches.reshape(-1, 81).clip(-1.5, 1.5)


def _geometry(width, height, x, y, steps, predictions):
    for step, row in zip(steps, predictions):
        dx, dy, a, b, c = map(float, row)
        # Diagonalize L Lᵀ for the predicted Cholesky factor [[p, 0], [r, q]].
        p, q, r = 1.2 + 0.9 * a, 1.2 + 0.9 * b, 1.8 * c
        xx, yy, xy = p * p, q * q + r * r, p * r
        major = sqrt(0.5 * (xx + yy + hypot(xx - yy, 2 * xy)))
        yield (
            min(max(x + 1.5 * step * dx, 0), width - 1),
            min(max(y + 1.5 * step * dy, 0), height - 1),
            step * major,
            step * p * q / major,
            0.5 * atan2(2 * xy, xx - yy),
        )


def _proposals(target, pixels, x, y, steps, learned, model=None, *, sample=None):
    if not learned:
        for step in steps:
            yield x, y, step, step, 0.0
        return
    patches = (
        _patches(target, pixels, x, y, steps) if sample is None else sample(x, y, steps)
    )
    predictions = (
        _predict(patches) if model is None else np.tanh(network(patches, model))
    )
    yield from _geometry(pixels.shape[1], pixels.shape[0], x, y, steps, predictions)


def _fit(target, pixels, geometry):
    """Solve the bounded RGB least-squares problem on the rotated footprint."""
    x, y, sx, sy, angle = geometry
    h, w = pixels.shape[:2]
    c, s = cos(angle), sin(angle)
    rx, ry = 3 * hypot(sx * c, sy * s), 3 * hypot(sx * s, sy * c)
    xs = slice(max(0, int(x - rx)), min(w, int(x + rx) + 1))
    ys = slice(max(0, int(y - ry)), min(h, int(y + ry) + 1))
    dx = np.arange(xs.start, xs.stop, dtype=np.float32) - x
    dy = np.arange(ys.start, ys.stop, dtype=np.float32)[:, None] - y
    u, v = (c * dx + s * dy) / sx, (c * dy - s * dx) / sy
    alpha = -np.expm1(-np.exp(-0.5 * (u * u + v * v)))
    dest = pixels[ys, xs]
    error = target[ys, xs] - dest
    rhs = np.einsum(
        "ij,ijc->c", alpha, error + alpha[..., None] * dest, dtype=np.float64
    )
    weight = np.einsum("ij,ij->", alpha, alpha, dtype=np.float64)
    color = (rhs / max(weight, 1e-16)).clip(0, 1).astype(np.float32)
    update = alpha[..., None] * (color - dest)
    gain = np.einsum("ijk,ijk->", update, 2 * error - update, dtype=np.float64)
    return gain, geometry, color, ys, xs, update


def _scorer(target, pixels):
    from ._native import scorer

    def numpy_best(proposals):
        return max((_fit(target, pixels, p) for p in proposals), key=lambda p: p[0])

    best = scorer(target, pixels, numpy_best)
    backend = "NumPy" if best is numpy_best else "Rust"
    logging.getLogger(__name__).info("Candidate scoring with %s", backend)
    return best


def _steps(w, h, n):
    pitch = sqrt(w * h / (n + 16))
    return sorted(
        {min(24, max(1, int(f * pitch + 0.5))) for f in (0.0, 0.25, 0.65, 1.6)}
    )


def initialize_splats(
    image: np.ndarray,
    background: np.ndarray,
    cap: int,
    mode: str,
    compositing_space: str,
    stop_placement: Callable[[int], bool] | None = None,
    *,
    model: Layers | None = None,
    select_fit: Callable | None = None,
) -> list[GaussianSplat]:
    """Place up to cap shapes, optionally delegating candidate selection.

    A selector receives the current residual maps and returns one _fit result.
    Application, rescoring, ordering and stopping remain common to both paths.
    """
    if mode not in {"residual", "learned"} or cap < 1:
        raise ValueError("Expected residual or learned and a positive shape budget")
    srgb = compositing_space == "srgb"
    target = np.asarray(image[..., :3], dtype=np.float32)
    if srgb:
        target = linear_to_srgb_float32(target)
        background = linear_to_srgb_float32(background)
    pixels = np.full_like(target, background)
    h, w = pixels.shape[:2]
    block = _BLOCK
    scores = np.empty(((h + block - 1) // block, (w + block - 1) // block), np.float32)
    # Padded margins make the last, partial blocks behave like full 8×8 tiles.
    errors = np.zeros((scores.shape[0] * block, scores.shape[1] * block), np.float32)

    def rescore(ys, xs):
        residual = target[ys, xs] - pixels[ys, xs]
        errors[ys, xs] = np.einsum("ijc,ijc->ij", residual, residual)
        top, bottom = ys.start // block, (ys.stop + block - 1) // block
        left, right = xs.start // block, (xs.stop + block - 1) // block
        region = errors[top * block : bottom * block, left * block : right * block]
        tiles = region.reshape(bottom - top, block, right - left, block)
        scores[top:bottom, left:right] = tiles.sum((1, 3)) + 4 * tiles.max((1, 3))

    rescore(slice(0, h), slice(0, w))
    shapes = []
    sample = None
    if select_fit is None and mode == "learned":
        from ._native import patch_sampler

        sample = patch_sampler(target, pixels)
    if select_fit is None:
        score = _scorer(target, pixels)
    for n in range(cap):
        if n and stop_placement is not None and stop_placement(n):
            break
        # Resolve equal scores in favour of the last block, then the first pixel.
        index = scores.size - 1 - int(scores.ravel()[::-1].argmax())
        by, bx = divmod(index, scores.shape[1])
        if n and scores[by, bx] < 1e-8:
            break
        y, x = by * block, bx * block
        dy, dx = divmod(int(errors[y : y + block, x : x + block].argmax()), block)
        x, y = x + dx, y + dy
        steps = _steps(w, h, n)
        if select_fit is None:
            proposals = _proposals(
                target, pixels, x, y, steps, mode == "learned", model, sample=sample
            )
            best = score(proposals)
        else:
            best = select_fit(target, pixels, scores, errors, x, y, steps, n, model)
        if best[0] <= 0:
            best = _fit(target, pixels, (x, y, 0.35, 0.35, 0.0))
        _, geometry, color, ys, xs, update = best
        pixels[ys, xs] += update
        rescore(ys, xs)
        if srgb:
            color = srgb_to_linear_float32(color)
        # The renderer consumes shapes front to back, newest first.
        raw = RawSplat(
            *geometry, *color, a=1.0, importance=(cap - n) / cap, source=mode
        )
        shapes.append(GaussianSplat.from_raw_splat(raw))
    return shapes
