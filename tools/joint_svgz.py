"""Experimental byte-conditioned placement, refinement and selection for SVGZ."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis import fast, learned
from splatthis.color import linear_to_srgb_float32, srgb_to_linear_float32
from splatthis.splat import GaussianSplat, RawSplat
from splatthis.storage import atomic_output_path

if __package__:
    from .early_placement import Selector
    from .ellipse_value import CompactScene, Source, parameters
else:
    from early_placement import Selector
    from ellipse_value import CompactScene, Source, parameters

SIZES = {
    "place": (331, 64, 32, 5),
    "refine": (113, 216, 216, 9),
    "rank": (123, 48, 16, 1),
}


def budget(limit, count):
    """Normalize compressed bytes per proposed shape, for any candidate count."""
    if limit < 1 or count < 1:
        raise ValueError("Use positive limits")
    return max(-1.5, min(1.5, (limit / count - 16) / 8))


@dataclass(frozen=True)
class Model:
    place: learned.Layers
    refine: learned.Layers
    rank: learned.Layers
    mean: np.ndarray
    scale: np.ndarray


def load_model(path):
    def read(name, shape):
        value = data[name].astype(np.float32)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid joint weight {name}")
        return value

    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("Unsupported joint model")
        layers = {}
        for name, dims in SIZES.items():
            layers[name] = tuple(
                (read(f"{name}_w{i}", (b, a)), read(f"{name}_b{i}", (b,)))
                for i, (a, b) in enumerate(zip(dims, dims[1:]))
            )
        scale = read("scale", (117,))
        if (scale <= 0).any():
            raise ValueError("Invalid feature scale")
        return Model(**layers, mean=read("mean", (117,)), scale=scale)


def systems(source, p):
    """Accumulate derivatives front-to-back, then restore placement order."""
    moments = fast._moments(
        p[::-1], linear_to_srgb_float32(source.background), source.image
    )
    x, sol = fast._features(p[::-1], moments)
    return x[::-1].copy(), fast._proposal(sol)[::-1].copy()


def finish(model, p, x, base, signals, level, grid, *, predict=learned.network):
    """Use placement predictions in both the correction and keep score."""
    w, h = grid
    context = np.column_stack((np.tanh(signals * 0.5), np.full(len(p), level, "f")))
    correction = predict(np.column_stack((x, context)), model.refine)
    q = fast._update(p, fast._SCALE * np.tanh(base + correction), w, h)
    extra = np.column_stack(
        (
            q[:, 0] / w,
            q[:, 1] / h,
            np.log(q[:, 2:4]),
            np.sin(2 * q[:, 4]),
            np.cos(2 * q[:, 4]),
            q[:, 5:],
        )
    )
    features = np.clip((np.column_stack((x, extra)) - model.mean) / model.scale, -6, 6)
    scores = predict(np.column_stack((features, context)), model.rank)[:, 0]
    return q, scores


def candidates(source, model, count, level, *, predict=learned.network):
    """Expose the ordered refined parameters and features before SVG encoding."""
    # The budget is constant throughout the image. Fold it into the first
    # bias once so the batched sampler still takes 330 inputs.
    (w, b), *tail = model.place
    layers = ((w[:, :-1], b + w[:, -1] * level), *tail)
    signals = np.zeros((count, 5), "f")

    def record(n, inputs, values):
        signals[n] = values

    initial = source.place(cap=count, selector=Selector(layers, record=record))
    p = parameters(initial)
    x, base = systems(source, p)
    q, scores = finish(
        model, p, x, base, signals[: len(p)], level, source.grid, predict=predict
    )
    return q, scores, x


def splats(q):
    """Materialize refined parameters in the original placement order."""
    q = q.copy()
    q[:, 5:8] = srgb_to_linear_float32(q[:, 5:8])
    return [
        GaussianSplat.from_raw_splat(
            RawSplat(*row, importance=(len(q) - i) / len(q), source="learned")
        )
        for i, row in enumerate(q)
    ]


def compact(source, q):
    return CompactScene(source.svg(splats(q)))


def propose(source, model, count, level):
    q, scores, _ = candidates(source, model, count, level)
    return compact(source, q), scores


def convert(path, output, model, count, limit, *, fixed_level=None):
    if output.suffix.lower() != ".svgz" or output.resolve() == path.resolve():
        raise ValueError("Use a separate SVGZ destination")
    start = perf_counter()
    level = budget(limit, count)
    if fixed_level is not None:
        level = fixed_level
    source = Source.load(path)
    scene, scores = propose(source, model, count, level)
    packed, n = scene.fit(scores, limit)
    with atomic_output_path(output) as temp:
        temp.write_bytes(packed)
    return dict(
        candidates=len(scores),
        kept=n,
        bytes=len(packed),
        seconds=perf_counter() - start,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--splats", type=int, default=640)
    parser.add_argument("--max-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    try:
        model = load_model(args.model)
        result = convert(args.source, args.output, model, args.splats, args.max_bytes)
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
