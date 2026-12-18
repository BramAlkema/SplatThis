"""Measure omission error on the Gaussian preview and amortized SVGZ byte costs."""

import re

import numpy as np

if __package__:
    from .ellipse_value import Source, compress
else:
    from ellipse_value import Source, compress


def footprint_layers(p, width, height):
    """Match the 3-sigma rectangles in the internal sRGB reference renderer."""
    x, y, a, b, theta = p.T[:5]
    c, s = np.cos(theta), np.sin(theta)
    dx = np.ceil(3 * np.hypot(a * c, b * s))
    dy = np.ceil(3 * np.hypot(a * s, b * c))
    left = np.maximum(0, np.floor(x - dx)).astype(int)
    top = np.maximum(0, np.floor(y - dy)).astype(int)
    right = np.minimum(width, np.ceil(x + dx + 1)).astype(int)
    bottom = np.minimum(height, np.ceil(y + dy + 1)).astype(int)
    for i in reversed(range(len(p))):
        xs = np.arange(left[i], right[i], dtype=np.float32) - x[i]
        ys = np.arange(top[i], bottom[i], dtype=np.float32)[:, None] - y[i]
        u = (c[i] * xs + s[i] * ys) / a[i]
        v = (-s[i] * xs + c[i] * ys) / b[i]
        depth = p[i, 8] * np.exp(-0.5 * (u * u + v * v))
        region = (slice(top[i], bottom[i]), slice(left[i], right[i]))
        yield i, region, depth, p[i, 5:8]


def removal_error(p, target, background):
    """Increase in squared sRGB error when each ellipse alone is removed.

    In one front-to-back sweep, record each ellipse's transmission, its
    colour and the foreground already drawn. Given final colour C, foreground
    F and transmission T immediately before that ellipse, removing the layer
    subtracts expm1(depth) * (F + T * rgb - C) from C. This includes occlusion
    and avoids division by tiny transmission through many layers.
    """
    h, w = target.shape[:2]
    image = np.zeros_like(target)
    trans = np.ones((h, w), np.float32)
    for _, region, d, rgb in footprint_layers(p, w, h):
        attenuation = np.exp(-d)
        image[region] += (trans[region] * (1 - attenuation))[..., None] * rgb
        trans[region] *= attenuation
    image += trans[..., None] * background
    error = target - image
    foreground = np.zeros_like(image)
    trans.fill(1)
    gain = np.empty(len(p), np.float64)
    for i, region, d, rgb in footprint_layers(p, w, h):
        color = trans[region][..., None] * rgb
        delta = np.expm1(d)[..., None] * (foreground[region] + color - image[region])
        gain[i] = np.sum(delta * (delta + 2 * error[region]), dtype=np.float64)
        attenuation = np.exp(-d)
        foreground[region] += (1 - attenuation)[..., None] * color
        trans[region] *= attenuation
    return gain


def byte_costs(svg, group_size=16):
    """Measure the marginal compressed cost of similarly sized elements.

    DEFLATE dictionaries and masks are shared. Delete small groups to average
    bitstream noise, hold definitions fixed, then distribute the byte change
    within each group in proportion to actual serialized element length.
    """
    items = list(re.finditer(rb"<ellipse [^>]+/>", svg))
    if not items or group_size < 1:
        raise ValueError("Need compact SVG ellipses and a positive group size")
    lengths = np.array([m.end() - m.start() for m in items])
    result = np.zeros(len(items))
    full = len(compress(svg, 2))
    for group in np.array_split(
        np.argsort(lengths, kind="stable"), (len(items) + group_size - 1) // group_size
    ):
        parts = []
        start = 0
        for i in sorted(group):
            parts.append(svg[start : items[i].start()])
            start = items[i].end()
        parts.append(svg[start:])
        saving = full - len(compress(b"".join(parts), 2))
        result[group] = max(len(group), saving) * lengths[group] / lengths[group].sum()
    return result


def label_archive(path, checksum, directory, count):

    from splatthis.color import linear_to_srgb_float32
    from splatthis.storage import atomic_output_path

    scene = directory / "scenes" / (path.stem + ".npz")
    labels = directory / "labels" / (path.stem + ".npz")
    if labels.exists():
        with np.load(labels, allow_pickle=False) as data:
            if data["checksum"].item() != checksum or data["count"].item() != count:
                raise ValueError(f"Stale label cache for {path.name}")
        return
    with np.load(scene, allow_pickle=False) as data:
        if data["checksum"].item() != checksum or data["count"].item() != count:
            raise ValueError(f"Incompatible scene for {path.name}")
        src = Source.load(path)
        errors = removal_error(
            data["params"],
            linear_to_srgb_float32(src.image),
            linear_to_srgb_float32(data["background"]),
        )
        costs = byte_costs(data["svg"].item())
        if len(errors) != len(costs) or not np.all(np.isfinite(errors)):
            raise ValueError(f"Invalid labels for {path.name}")
        with atomic_output_path(labels) as tmp, tmp.open("wb") as f:
            np.savez(f, checksum=checksum, count=count, gain=errors, cost=costs)
