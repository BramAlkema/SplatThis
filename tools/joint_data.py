"""Cache selected placement inputs, refinement systems and measured gzip curves."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis.color import linear_to_srgb_float32
from splatthis.storage import atomic_output_path

if __package__:
    from .early_placement import Selector, load_model
    from .ellipse_value import (
        CompactScene,
        Source,
        correct,
        load_weights,
        parameters,
        predict,
    )
    from .joint_svgz import systems
    from .train_ellipse_value import digest, sources
else:
    from early_placement import Selector, load_model
    from ellipse_value import (
        CompactScene,
        Source,
        correct,
        load_weights,
        parameters,
        predict,
    )
    from joint_svgz import systems
    from train_ellipse_value import digest, sources


def samples(p, target, seed, count=384):
    """Gather 7 by 7 patches with sparse lists of nearby ellipses, front first."""
    h, w = target.shape[:2]
    rng = np.random.default_rng(seed)
    xs = rng.integers(3, w - 3, size=(count, 1))
    ys = rng.integers(3, h - 3, size=(count, 1))
    x, y, a, b, angle = p.T[:5]
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = xs - x, ys - y
    # Extra margin for the bounded movement and scale change during refinement.
    pad = 3 * (abs(c) + abs(s))
    u = np.maximum(0, abs(dx * c + dy * s) - pad) / a
    v = np.maximum(0, abs(dy * c - dx * s) - pad) / b
    mask = (u * u + v * v < 5.0**2)[:, ::-1]
    ids = np.full((count, max(1, mask.sum(1).max())), -1, np.int16)
    row, col = np.nonzero(mask)
    ids[row, np.cumsum(mask, axis=1)[row, col] - 1] = len(p) - 1 - col
    yoff, xoff = np.mgrid[-3:4, -3:4]
    xs, ys = xs + xoff.ravel(), ys + yoff.ravel()
    return dict(xs=xs.astype("f"), ys=ys.astype("f"), target=target[ys, xs], ids=ids)


def prepare(path, checksum, placement, ranker, count=640):
    src = Source.load(path)
    inputs = np.zeros((count, 330), np.float32)
    outputs = np.zeros((count, 5), np.float32)

    def record(n, x, y):
        inputs[n] = x
        outputs[n] = y

    initial = src.place(cap=count, selector=Selector(placement, record=record))
    p = parameters(initial)
    if len(p) != count:
        raise ValueError(f"Incomplete scene for {path.name}")
    x, base = systems(src, p)
    shapes, par, features = correct(src, initial)
    if not np.allclose(x, features[:, :107], atol=1.0e-5):
        raise ValueError(f"Misaligned systems for {path.name}")
    scores = predict(features, ranker)
    order = np.argsort(-scores, kind="stable")
    scene = CompactScene(src.svg(shapes))
    counts = np.unique(np.linspace(1, len(p), 13, dtype=int))
    sizes = np.array([len(scene.pack(order[:n])) for n in counts])
    if not np.all(np.diff(sizes) > 0):
        raise ValueError(f"Nonmonotonic size calibration for {path.name}")
    target = linear_to_srgb_float32(src.image)
    return dict(
        p=p,
        x=x,
        base=base,
        early=inputs,
        teacher=outputs,
        scores=scores,
        counts=counts,
        sizes=sizes,
        grid=src.grid,
        bg=linear_to_srgb_float32(src.background),
        **samples(par, target, int(checksum[:8], 16)),
    )


def collect(photos, placement, ranker, out):
    start = perf_counter()
    layers = load_model(placement)
    weights = load_weights(ranker)
    for i, (path, checksum) in enumerate(sources(photos, "train"), 1):
        dest = out / "scenes" / (path.stem + ".npz")
        key = "1:" + checksum + ":" + digest(placement) + ":" + digest(ranker)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as data:
                if data["key"].item() != key:
                    raise ValueError(f"Stale joint cache {dest}")
        else:
            data = prepare(path, checksum, layers, weights)
            with atomic_output_path(dest) as tmp, tmp.open("wb") as f:
                np.savez(f, key=key, **data)
        if i == 1 or i % 20 == 0:
            print("Prepared", i, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "placement", "ranker", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    collect(args.photos, args.placement, args.ranker, args.out)
