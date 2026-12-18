"""Learned corrections for an sRGB alpha-over population.

Compute local image derivatives in tiles, solve one small system per ellipse,
then adjust the proposed steps with a frozen network. All steps are applied
simultaneously, preserving the original drawing order and shape count.
"""

import math
import time
from collections.abc import Callable

import numpy as np

from .budget import FitBudget
from .color import linear_to_srgb_float32, srgb_to_linear_float32
from .learned import Layers, Predictor, load_model, network
from .splat import GaussianSplat, RawSplat

# Position in local ellipse coordinates, log radii, scaled rotation, log
# density and three sRGB channels. These units are part of the training recipe.
_SCALE = np.array([0.35, 0.35, 0.30, 0.30, 0.45, 0.28, 0.14, 0.14, 0.14], np.float32)


def fit_size(canvas: tuple[int, int]) -> tuple[int, int]:
    """Keep the placement model's receptive field large enough for photographs."""
    ratio = min(1.0, 768 / max(canvas))
    return max(1, round(canvas[0] * ratio)), max(1, round(canvas[1] * ratio))


def on_canvas(
    shapes: list[GaussianSplat], size: tuple[int, int], canvas: tuple[int, int]
) -> list[GaussianSplat]:
    """Map pixel centres and full rotated covariance matrices to the export grid."""
    if size == canvas:
        return shapes
    scale = np.asarray(canvas, dtype=np.float32) / np.asarray(size, dtype=np.float32)
    covariance_scale = np.outer(scale, scale)
    result = []
    for shape in shapes:
        scaled = GaussianSplat(
            mu=(shape.mu + 0.5) * scale - 0.5,
            sigma=shape.sigma * covariance_scale,
            color=shape.color,
            alpha=shape.alpha,
            importance=shape.importance,
            layer=shape.layer,
        )
        old = shape.to_raw_splat()
        raw = scaled.to_raw_splat()
        raw.source, raw.score = old.source, old.score
        result.append(scaled)
    return result


def placement_model() -> Layers:
    return load_model("placement.f16", (81, 224, 240, 5))


def _mean(values):
    """Separable 7 by 7 box average, replicating pixels at the canvas edge."""
    h, w = values.shape[-2:]
    tmp = np.pad(values, [(0, 0)] * (values.ndim - 2) + [(0, 0), (3, 3)], mode="edge")
    result = tmp[..., :w].copy()
    for i in range(1, 7):
        result += tmp[..., i : i + w]
    tmp = np.pad(result, [(0, 0)] * (values.ndim - 2) + [(3, 3), (0, 0)], mode="edge")
    result[:] = tmp[..., :h, :]
    for i in range(1, 7):
        result += tmp[..., i : i + h, :]
    result *= 1 / 49
    return result


def _errors(target, img):
    """RGB residual, SSIM ascent direction and a robust error, in training order."""
    x, y = _mean(img), _mean(target)
    vx = np.maximum(_mean(img * img) - x * x, 0)
    vy = np.maximum(_mean(target * target) - y * y, 0)
    cov = _mean(img * target) - x * y
    d1 = 1 / (x * x + y * y + 0.0001)
    d2 = 1 / (vx + vy + 0.0009)
    lum = (2 * x * y + 0.0001) * d1
    cs = (2 * cov + 0.0009) * d2
    sim = _mean((y - x * lum) * cs * d1 + (x * cs - y) * lum * d2)
    sim += target * _mean(lum * d2)
    sim -= img * _mean(cs * lum * d2)
    error = target - img
    return np.stack((error, sim * 0.01, 0.06 * error / (0.025 + abs(error))))


def _accumulate(out, uv, depth, weight, delta, errors, ratio):
    """Accumulate J transpose J and three J transpose error vectors."""
    u, v = uv
    f = np.stack([u, v, u * u, v * v, ratio * u * v, np.ones_like(u)]).reshape(6, -1)
    # The derivative with respect to log optical depth includes transmission
    # through the nearer shapes and the colour hidden by this ellipse.
    q = (depth * delta).reshape(3, -1)
    e = errors.reshape(3, 3, -1)
    _reduce(out, f, q, e, weight.ravel())


def _reduce(out, f, q, e, z):
    """Use the same reduction order for the NumPy and native sweeps."""
    length = np.einsum("ij,ij->j", q, q)
    out[:6, :6] += (f * length) @ f.T
    out[:6, 6:] += f @ (q * z).T
    out[6, 6] += z @ z
    out[9:, :6] += np.einsum("ijk,jk->ik", e, q) @ f.T
    out[9:, 6:] += np.einsum("ijk,k->ij", e, z)


def _sweep(p, geom, indices, box, img=None, errors=None, out=None):
    """Alpha composite front to back, optionally accumulating visible derivatives."""
    from ._native import composite

    native = composite(p, geom, indices, box, img, errors, out, _reduce)
    if native is not None:
        return native
    return _sweep_numpy(p, geom, indices, box, img, errors, out)


def _sweep_numpy(p, geom, indices, box, img=None, errors=None, out=None):
    x0, y0, x1, y1 = box
    color = np.zeros((3, y1 - y0, x1 - x0), np.float32)
    trans = np.ones((y1 - y0, x1 - x0), np.float32)
    for k in indices:
        x, y, a, b = p[k, :4]
        c, s, left, top, right, bottom = geom[k]
        xmin, xmax = max(x0, int(left)), min(x1, int(right))
        ymin, ymax = max(y0, int(top)), min(y1, int(bottom))
        if xmin >= xmax or ymin >= ymax:
            continue
        xs = np.arange(xmin, xmax, dtype=np.float32) - x
        ys = np.arange(ymin, ymax, dtype=np.float32)[:, None] - y
        u = xs * (c / a) + ys * (s / a)
        v = ys * (c / b) - xs * (s / b)
        radius = u * u + v * v
        depth = p[k, 8] * np.exp(-0.5 * radius)
        depth[radius > 22] = 0
        region = (Ellipsis, slice(ymin - y0, ymax - y0), slice(xmin - x0, xmax - x0))
        foreground = color[region]
        transmission = trans[region]
        rgb = p[k, 5:8, None, None]
        attenuation = np.exp(-depth)
        weight = transmission * (1 - attenuation)
        if out is not None:
            ratio = a / b - b / a
            delta = foreground + transmission * rgb - img[region]
            _accumulate(
                out[k],
                (u, v),
                depth,
                weight,
                delta,
                errors[region],
                ratio / max(1, abs(ratio)),
            )
        foreground += weight * rgb
        transmission *= attenuation
    return color, trans


def _moments(p, bg, image, stop=None, *, tile=512):
    """Use a six-pixel halo for two successive 7 by 7 filters."""
    h, w = image.shape[:2]
    x, y, a, b, theta = p.T[:5]
    c, s = np.cos(theta), np.sin(theta)
    dx = np.ceil(3 * np.hypot(a * c, b * s))
    dy = np.ceil(3 * np.hypot(a * s, b * c))
    left, top = np.floor(x) - dx, np.floor(y) - dy
    right, bottom = np.ceil(x) + dx + 1, np.ceil(y) + dy + 1
    geom = np.stack((c, s, left, top, right, bottom), axis=1)
    out = np.zeros((len(p), 12, 9), np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            if stop is not None and stop():
                # Do not apply partial corrections when the budget expires.
                return None
            x1, y1 = min(w, x0 + tile), min(h, y0 + tile)
            halo_left, halo_top, halo_right, halo_bottom = (
                max(0, x0 - 6),
                max(0, y0 - 6),
                min(w, x1 + 6),
                min(h, y1 + 6),
            )
            indices = np.flatnonzero(
                (right > halo_left)
                & (left < halo_right)
                & (bottom > halo_top)
                & (top < halo_bottom)
            )
            if not len(indices):
                continue
            img, trans = _sweep(
                p, geom, indices, (halo_left, halo_top, halo_right, halo_bottom)
            )
            img += bg[:, None, None] * trans
            target = (
                linear_to_srgb_float32(
                    image[halo_top:halo_bottom, halo_left:halo_right, :3]
                )
                .transpose(2, 0, 1)
                .copy()
            )
            errors = _errors(target, img)
            core = (
                Ellipsis,
                slice(y0 - halo_top, y1 - halo_top),
                slice(x0 - halo_left, x1 - halo_left),
            )
            # Check the result directly, as for the model's matrix products.
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                _sweep(p, geom, indices, (x0, y0, x1, y1), img[core], errors[core], out)
    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite ellipse derivatives")
    out[:, 6:9, :6] = out[:, :6, 6:9].transpose(0, 2, 1)
    out[:, 7, 7] = out[:, 8, 8] = out[:, 6, 6]
    return out


def _features(p, out):
    """Solve 9D damped least-squares systems for three local error signals.

    Use shape-relative units to avoid large ellipses dominating learning.
    Include off-diagonal correlations and visibility to inform the residual.
    """
    h = out[:, :9] * _SCALE[:, None] * _SCALE[None, :]
    b = out[:, 9:] * _SCALE
    d = np.diagonal(h, axis1=1, axis2=2).copy()
    reg = 0.10 * d + 0.015 * d.max(axis=1, keepdims=True) + 1e-5
    i = np.arange(9)
    h[:, i, i] += reg
    inv = 1 / (d + reg)
    sol = np.linalg.solve(h, b.transpose(0, 2, 1)).transpose(0, 2, 1)
    a, c = np.triu_indices(9, 1)
    rho = h[:, a, c] * np.sqrt(inv[:, a] * inv[:, c])
    n = len(p)
    x = np.concatenate(
        [
            np.tanh(sol).reshape(n, -1),
            np.tanh(b * inv[:, None, :]).reshape(n, -1),
            rho,
            np.log(d + 1e-6) * 0.25,
            np.log(p[:, 2:4]) * 0.5,
            p[:, 5:9] * 2 - 1,
            np.linspace(-1, 1, n, dtype=np.float32)[:, None],
            (np.log((d[:, 6:7] + 1e-8) / (p[:, 2:3] * p[:, 3:4])) + 4) * 0.5,
        ],
        axis=1,
    )
    return x, sol


def _update(p, step, w, h):
    # Ordered as local shifts, log axis lengths, scaled turn, log depth, RGB.
    du, dv, _, _, turn, da, *_ = step.T
    x, y, a, b, theta = p.T[:5]
    c, s = np.cos(theta), np.sin(theta)
    q = p.copy()
    q[:, 0] = np.clip(x + c * a * du - s * b * dv, 0, w - 1)
    q[:, 1] = np.clip(y + s * a * du + c * b * dv, 0, h - 1)
    q[:, 2:4] = np.clip(p[:, 2:4] * np.exp(step[:, 2:4]), 0.14, max(w, h))
    q[:, 4] += turn / np.maximum(1, np.abs(a / b - b / a))
    q[:, 8] = np.minimum(1, p[:, 8] * np.exp(da))
    q[:, 5:8] = np.clip(p[:, 5:8] + step[:, 6:9], 0, 1)
    return q


def _proposal(sol):
    return 0.50 * sol[:, 0] + 0.095 * np.tanh(sol[:, 1]) + 0.14 * sol[:, 2]


def refine(
    shapes: list[GaussianSplat],
    image: np.ndarray,
    background: np.ndarray,
    stop: Callable[[], bool] | None = None,
    *,
    on_features: Callable[[np.ndarray], None] | None = None,
    predict: Predictor = network,
) -> list[GaussianSplat]:
    """Correct once and optionally expose the network inputs in placement order.

    An interrupted pass returns the original shapes without invoking the hook.
    """
    result, _ = refine_passes(
        shapes,
        image,
        background,
        1,
        stop=stop,
        on_features=on_features,
        predict=predict,
    )
    return result


def _strength(n: int) -> float:
    """Damp later corrections from the network trained for the first pass."""
    if n == 1:
        return 1.0
    if n == 2:
        return 0.8
    return min(0.5, 1.45 / math.sqrt(n))


def refine_passes(
    shapes: list[GaussianSplat],
    image: np.ndarray,
    background: np.ndarray,
    passes: int,
    *,
    budget: FitBudget | None = None,
    stop: Callable[[], bool] | None = None,
    on_features: Callable[[np.ndarray], None] | None = None,
    predict: Predictor = network,
) -> tuple[list[GaussianSplat], list[float]]:
    """Place no new shapes. Return the last complete fit and per-pass times.

    Keep the parameters in sRGB and in front-to-back order between passes.
    Abandoning a tile sweep leaves the previous parameters intact.
    """
    if type(passes) is not int or passes < 1:
        raise ValueError("passes must be a positive integer")
    if budget is not None and stop is not None:
        raise ValueError("Choose either a time budget or a cancellation callback")
    if not shapes:
        return shapes, []
    h, w = image.shape[:2]
    # Greedy placement appends the front-most ellipse last.
    raw = [s.to_raw_splat() for s in reversed(shapes)]
    p = np.asarray(
        [[s.x, s.y, s.sx, s.sy, s.theta, s.r, s.g, s.b, s.a] for s in raw], np.float32
    )
    p[:, 5:8] = linear_to_srgb_float32(p[:, 5:8])
    bg = linear_to_srgb_float32(background)
    model = load_model("refine.f16", (107, 216, 216, 9))
    durations = []
    for n in range(1, passes + 1):
        if budget and budget.stop_pass(durations):
            break
        start = time.perf_counter()
        out = _moments(p, bg, image, budget.stop_pass if budget else stop)
        if out is None:
            break
        features, sol = _features(p, out)
        step = _SCALE * np.tanh(_proposal(sol) + predict(features, model))
        step *= _strength(n)
        p = _update(p, step, w, h)
        if not np.isfinite(p).all():
            raise FloatingPointError("Non-finite ellipse parameters")
        if on_features is not None:
            on_features(features[::-1].copy())
        durations.append(time.perf_counter() - start)
    if not durations:
        return shapes, []
    p[:, 5:8] = srgb_to_linear_float32(p[:, 5:8])
    result = [
        GaussianSplat.from_raw_splat(
            RawSplat(
                *row,
                importance=s.importance,
                source=s.source,
                score=s.score,
                layer=s.layer,
            )
        )
        for s, row in zip(raw, p, strict=True)
    ][::-1]
    return result, durations
