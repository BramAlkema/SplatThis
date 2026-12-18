"""Experimental shared colours, axis lengths, orientations and opacity for SVGZ."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis import learned
from splatthis.storage import atomic_output_path

if __package__:
    from . import joint_svgz
else:
    import joint_svgz

# The three colour channels always move together.
BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1
GROUPS = np.array([0, 1, 2, 3, 3, 3, 4])
DIMS = (135, 96, 64, 32)


@dataclass(frozen=True)
class Levels:
    sizes: np.ndarray
    angles: np.ndarray
    opacity: np.ndarray


@dataclass(frozen=True)
class Reuse:
    levels: Levels
    mean: np.ndarray
    scale: np.ndarray
    layers: learned.Layers


def load_model(path):
    def read(key, shape):
        value = data[key].astype(np.float32)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid shared value array {key}")
        return value

    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("Unsupported reuse model")
        layers = tuple(
            (read(f"w{i}", (b, a)), read(f"b{i}", (b,)))
            for i, (a, b) in enumerate(zip(DIMS, DIMS[1:]))
        )
        levels = Levels(
            *(read(key, (len(data[key]),)) for key in ("sizes", "angles", "opacity"))
        )
        for book in (levels.sizes, levels.angles, levels.opacity):
            if len(book) < 2 or not (np.diff(book) > 0).all():
                raise ValueError("Expected ordered shared levels")
        scale = read("scale", (DIMS[0],))
        if (
            levels.sizes[0] <= 0
            or levels.angles[0] < 0
            or levels.angles[-1] >= np.pi
            or levels.opacity[0] <= 0
            or levels.opacity[-1] > 1
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid shared levels or feature scale")
        return Reuse(levels, read("mean", (DIMS[0],)), scale, layers)


def distances(rgb, centers):
    # Squared sRGB distances. Avoid an N by K by 3 temporary.
    d = (rgb[:, 0, None] - centers[:, 0]) ** 2
    for j in (1, 2):
        d += (rgb[:, j, None] - centers[:, j]) ** 2
    return d


def palette(p, score):
    """Learn a small RGB dictionary per image, prioritizing visible large regions."""
    rgb = p[:, 5:8]
    n = len(p)
    count = min(n, max(2, round(4.5 * np.sqrt(n))))
    weight = np.sqrt(p[:, 2] * p[:, 3]) * (1 + 0.5 * score.clip(-1, 1))
    first = weight.argmax()
    centers = [rgb[first]]
    closest = np.full(n, np.inf, "f")
    for _ in range(count - 1):
        diff = rgb - centers[-1]
        np.minimum(closest, np.einsum("ij,ij->i", diff, diff), out=closest)
        i = (closest * weight).argmax()
        if closest[i] < 1.0e-10:
            break
        centers.append(rgb[i])
    centers = np.array(centers)
    for _ in range(4):
        idx = distances(rgb, centers).argmin(axis=1)
        total = np.bincount(idx, weights=weight, minlength=len(centers))
        for j in range(3):
            sums = np.bincount(idx, weights=weight * rgb[:, j], minlength=len(centers))
            np.divide(sums, total, out=centers[:, j], where=total > 0)
    return np.unique(np.rint(centers * 255) / 255, axis=0)


def nearest_two(dist):
    first = dist.argmin(axis=1)
    if dist.shape[1] == 1:
        return np.stack((first, first), axis=1)
    dist[np.arange(len(dist)), first] = np.inf
    return np.stack((first, dist.argmin(axis=1)), axis=1)


def choices(p, score, x, levels):
    """Two nearby values per property. Features also include relative frequency."""
    colors = palette(p, score)
    angle = (levels.angles - p[:, 4, None] + np.pi / 2) % np.pi - np.pi / 2
    ids = [nearest_two(abs(np.log(levels.sizes / p[:, j, None]))) for j in (2, 3)]
    ids.extend(
        (
            nearest_two(abs(angle)),
            nearest_two(distances(p[:, 5:8], colors)),
            nearest_two(abs(levels.opacity - p[:, 8, None])),
        )
    )
    options = np.concatenate(
        (
            levels.sizes[ids[0]][:, :, None],
            levels.sizes[ids[1]][:, :, None],
            levels.angles[ids[2]][:, :, None],
            colors[ids[3]],
            levels.opacity[ids[4]][:, :, None],
        ),
        axis=2,
    )
    diff = options - p[:, None, 2:]
    diff[:, :, :2] = np.log(options[:, :, :2] / p[:, None, 2:4])
    diff[:, :, 2] = (diff[:, :, 2] + np.pi / 2) % np.pi - np.pi / 2
    diff[:, :, 6] = np.log(options[:, :, 6] / p[:, 8, None])
    penalty = []
    for idx in ids:
        freq = np.bincount(idx[:, 0], minlength=int(idx.max()) + 1) + 1
        penalty.append(np.log(freq[idx[:, 0]] / freq[idx[:, 1]]))
    penalty = np.stack(penalty, axis=1).astype("f")
    attrs = np.column_stack(
        (np.log(p[:, 2:4]), np.sin(2 * p[:, 4]), np.cos(2 * p[:, 4]), p[:, 5:], score)
    )
    features = np.column_stack((x, attrs, diff.reshape(len(p), -1), penalty))
    return options, diff, penalty, features


def apply(p, options, labels):
    q = p.copy()
    q[:, 2:] = options[
        np.arange(len(p))[:, None], BITS[labels][:, GROUPS], np.arange(7)
    ]
    return q


def share(model, p, score, x, *, nearest=False, predict=learned.network):
    options, _, _, features = choices(p, score, x, model.levels)
    if nearest:
        return apply(p, options, np.zeros(len(p), int))
    z = np.clip((features - model.mean) / model.scale, -6, 6)
    labels = predict(z, model.layers).argmax(axis=1)
    return apply(p, options, labels)


def compact(src, shared):
    """Scale the whole drawing once so resizing cannot split shared values."""
    if src.grid == src.canvas:
        return joint_svgz.compact(src, shared)
    # The SVG group already centres each ellipse. Scaling the viewBox
    # gives (x + .5) * scale, exactly as on_canvas followed by export.
    grid = joint_svgz.Source(src.grid, src.image, src.background)
    scene = joint_svgz.compact(grid, shared)
    width, height = src.canvas
    scene.head = (
        f'<svg width="{width}" height="{height}" preserveAspectRatio="none" '.encode()
        + scene.head[scene.head.index(b"viewBox=") :]
    )
    return scene


def convert(path, output, joint, model, count, limit):
    if output.suffix.lower() != ".svgz" or output.resolve() == path.resolve():
        raise ValueError("Use a separate SVGZ destination")
    start = perf_counter()
    level = joint_svgz.budget(limit, count)
    src = joint_svgz.Source.load(path)
    p, score, x = joint_svgz.candidates(src, joint, count, level)
    shared = share(model, p, score, x)
    packed, n = compact(src, shared).fit(score, limit)
    with atomic_output_path(output) as temp:
        temp.write_bytes(packed)
    return dict(
        candidates=len(p), kept=n, bytes=len(packed), seconds=perf_counter() - start
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--joint", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--splats", type=int, default=640)
    parser.add_argument("--max-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    try:
        result = convert(
            args.source,
            args.output,
            joint_svgz.load_model(args.joint),
            load_model(args.model),
            args.splats,
            args.max_bytes,
        )
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
