"""Experimental learned assignment of complete ellipse styles and their parts."""

import re
from dataclasses import dataclass

import numpy as np

from splatthis import fast, learned

# Proposed copies of both axes and the rotation, RGB and opacity, a mixture
# from two donors, or one complete style.
GEOMETRY, PAINT, MIXED, WHOLE = range(4)
DIMS = (79, 64, 32, 1)
STRENGTH = 0.12


@dataclass(frozen=True)
class Model:
    mean: np.ndarray
    scale: np.ndarray
    layers: learned.Layers


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("Unsupported style model")

        def read(name, shape):
            arr = data[name].astype("f")
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"Bad array {name}")
            return arr

        layers = tuple(
            (read(f"w{i}", (b, a)), read(f"b{i}", (b,)))
            for i, (a, b) in enumerate(zip(DIMS, DIMS[1:]))
        )
        scale = read("scale", (DIMS[0],))
        if (scale <= 0).any():
            raise ValueError("Nonpositive feature scale")
        return Model(read("mean", (DIMS[0],)), scale, layers)


def coordinates(q):
    """Covariance coordinates invariant to half turns and axis swaps."""
    u, v = np.log(q[:, 2:4]).T
    t = 2 * q[:, 4]
    r = (u - v) / np.sqrt(2.0)
    return np.column_stack(
        ((u + v) / np.sqrt(2.0), r * np.cos(t), r * np.sin(t), q[:, 5:8] * 5.0, q[:, 8])
    ).astype("f")


def neighbors(q, score):
    """Nearest higher-ranked style by geometry, paint and combined distance."""
    order = np.argsort(-score, kind="stable")
    coords = coordinates(q[order])
    refs = np.empty((len(q), 3), int)
    for start in range(0, len(q), 256):
        stop = min(len(q), start + 256)
        # Bound work for unusually large budgets.
        low = max(0, start - 4096)
        gallery = coords[low:stop]
        query = coords[start:stop]

        def distance(cols):
            a, b = query[:, cols], gallery[:, cols]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                return (
                    np.sum(a * a, axis=1)[:, None]
                    + np.sum(b * b, axis=1)
                    - 2 * (a @ b.T)
                ).clip(min=0)

        geometry = distance(slice(0, 3))
        paint = distance(slice(3, 7))
        invalid = np.arange(low, stop) >= np.arange(start, stop)[:, None]
        geometry[invalid] = paint[invalid] = np.inf
        for i, dist in enumerate((geometry, paint, geometry + paint)):
            refs[order[start:stop], i] = order[low + dist.argmin(axis=1)]
    return refs


def offers(q, refs):
    geo, paint, both = refs.T
    result = np.broadcast_to(q[:, None], (len(q), 4, 9)).copy()
    result[:, [GEOMETRY, MIXED], 2:5] = q[geo, None, 2:5]
    result[:, [PAINT, MIXED], 5:] = q[paint, None, 5:]
    result[:, WHOLE, 2:] = q[both, 2:]
    return result


def changes(p, candidates):
    """Shortest rotation modulo 180 degrees, in local derivative units."""
    a, b = p[:, 2:4].T
    out = candidates[:, :, 2:].copy()
    delta = (out[:, :, 2] - p[:, None, 4] + np.pi / 2) % np.pi - np.pi / 2
    swap = abs(delta) > np.pi / 4
    axes = np.where(swap[:, :, None], out[:, :, :2][:, :, ::-1], out[:, :, :2])
    out[:, :, :2] = np.log(axes / p[:, None, 2:4])
    delta = np.where(swap, delta - np.sign(delta) * (np.pi / 2), delta)
    out[:, :, 2] = delta * np.maximum(1, abs(a / b - b / a))[:, None]
    out[:, :, 3] = np.log(candidates[:, :, 8] / p[:, None, 8])
    out[:, :, 4:] = candidates[:, :, 5:8] - p[:, None, 5:8]
    return out


def features(p, x, score, change):
    """Use pre-refinement visibility to estimate distortion at conversion time."""
    diag = np.maximum(np.exp(x[:, 92:99] * 4) - 1.0e-6, 0) / fast._SCALE[2:] ** 2
    weighted = change * np.sqrt(diag[:, None, :])
    prior = np.sum(weighted**2, axis=2)
    aggregate = np.log1p(100 * prior)
    context = np.column_stack(
        (x[:, :27], x[:, 90:], score, p[:, 5:8], np.log(p[:, 2:4]))
    )
    n, k = prior.shape
    z = np.concatenate(
        (
            np.broadcast_to(context[:, None], (n, k, context.shape[1])),
            change,
            abs(change),
            np.arcsinh(10 * weighted),
            np.log1p(100 * weighted**2),
            aggregate[:, :, None],
        ),
        axis=2,
    )
    return z.reshape(n * k, -1).astype("f"), prior


def allocate(q, score, refs, options, cost, strength):
    """Pin donors so every promised repeat survives subsequent assignments."""
    order = np.argsort(-score, kind="stable")
    # A full style gives the longest repeated string. Keep the two component
    # rewards separate if only one component actually changes.
    geometry = np.any(options[:, :, 2:5] != q[:, None, 2:5], axis=2)
    paint = np.any(options[:, :, 5:] != q[:, None, 5:], axis=2)
    reward = geometry * 0.7 + paint * 0.30
    reward[:, WHOLE] += 0.65 * (geometry[:, WHOLE] | paint[:, WHOLE])
    utility = strength * reward - cost
    utility[~(geometry | paint)] = -np.inf
    selected = utility.argmax(axis=1)
    benefit = utility[np.arange(len(q)), selected]
    fixed = np.zeros(len(q), bool)
    result = q.copy()
    # Process the lowest ranks first. A donor always outranks its recipient,
    # so pruning a ranked suffix cannot orphan a retained reference.
    for i in order[::-1]:
        if fixed[i] or benefit[i] <= 0:
            continue
        j = selected[i]
        result[i] = options[i, j]
        if j == WHOLE:
            fixed[refs[i, 2]] = True
        else:
            if geometry[i, j]:
                fixed[refs[i, 0]] = True
            if paint[i, j]:
                fixed[refs[i, 1]] = True
    return result


def assign(model, p, q, x, score, strength, *, predict=learned.network):
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Use nonnegative style strength")
    if not strength:
        return q.copy()
    refs = neighbors(q, score)
    options = offers(q, refs)
    delta = changes(p, np.concatenate((q[:, None], options), axis=1))
    inputs, prior = features(p, x, score, delta)
    if model is not None:
        z = np.clip((inputs - model.mean) / model.scale, -6, 6)
        pred = predict(z, model.layers).reshape(len(q), 5)
        estimates = np.sinh(pred.clip(-14, 14)) * 0.01
    else:
        estimates = prior
    cost = estimates[:, 1:] - estimates[:, :1]
    return allocate(q, score, refs, options, cost, strength)


def paint_last(svg):
    return re.sub(rb'(fill="[^"]+" mask="[^"]+") (transform="[^"]+")', rb"\2 \1", svg)


def group_attributes(scene):
    """Put rotation and scale next to paint in the compressed stream."""
    scene.items = [paint_last(item) for item in scene.items]
    return scene
