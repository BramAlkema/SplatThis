"""Experimental per-ellipse utility model for fast compact SVGZ conversions."""

from pathlib import Path

import numpy as np

from splatthis import fast
from splatthis.color import linear_to_srgb_float32

if __package__:
    from .budget_controller import Source, compress
    from .early_placement import Selector, load_model
else:
    from budget_controller import Source, compress
    from early_placement import Selector, load_model


def parameters(shapes):
    """Geometry, display colour and optical depth, in placement order."""
    rows = [s.to_raw_splat() for s in shapes]
    p = np.asarray(
        [[s.x, s.y, s.sx, s.sy, s.theta, s.r, s.g, s.b, s.a] for s in rows], np.float32
    )
    p[:, 5:8] = linear_to_srgb_float32(p[:, 5:8])
    return p


def proposals(source, count):
    return correct(source, source.place(cap=count))


def correct(source, initial):
    inputs = []
    shapes = fast.refine(
        initial, source.image, source.background, on_features=inputs.append
    )
    p = parameters(shapes)
    width, height = source.grid
    extra = np.column_stack(
        (
            p[:, 0] / width,
            p[:, 1] / height,
            np.log(p[:, 2:4]),
            np.sin(2 * p[:, 4]),
            np.cos(2 * p[:, 4]),
            p[:, 5:],
        )
    )
    features = np.column_stack((inputs[0], extra)).astype(np.float32)
    return shapes, p, features


def load_weights(path):
    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("Unsupported ellipse value model")
        model = {
            k: data[k].astype(np.float32)
            for k in ("mean", "scale", "w1", "b1", "w2", "b2", "w3", "b3")
        }
    if (
        not all(np.isfinite(v).all() for v in model.values())
        or (model["scale"] <= 0).any()
    ):
        raise ValueError("Invalid ellipse value model")
    return model


def predict(x, model):
    """Estimate a rank in this scene. Higher scores should be kept first."""
    z = np.clip((x - model["mean"]) / model["scale"], -6, 6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in (1, 2, 3):
            z = z @ model[f"w{i}"].T + model[f"b{i}"]
            if i < 3:
                z = np.maximum(z, 0)
    if z.shape != (len(x), 1) or not np.isfinite(z).all():
        raise ValueError("Bad ellipse predictions")
    return z[:, 0]


class CompactScene:
    """Select an ordered subset of our compact SVG, retaining its original paints."""

    def __init__(self, svg):
        import re

        # The compact writer emits adjacent ellipses, all after the background.
        first = svg.index(b"<ellipse ")
        head = svg[:first]
        if b'<defs class="st-paints">' not in head:
            raise ValueError("Expected SplatThis compact SVG")
        self.items = re.findall(rb"<ellipse [^>]+/>", svg[first:])
        self.tail = svg[first + sum(map(len, self.items)) :]
        # Preserve the pixel-centre transform as well as older flat exports.
        grouped = head.endswith(b'<g transform="translate(.5 .5)">')
        expected = b"</g></svg>\n" if grouped else b"</svg>\n"
        if self.tail != expected or not self.items:
            raise ValueError("Unexpected compact SVG structure")
        self.head = head
        self.ids = [
            re.search(rb'mask="url\(#m(\d+)\)"', item)[1] for item in self.items
        ]
        self.paint = re.compile(rb'<radialGradient id="g(\d+)">.*?</mask>', re.S)

    def pack(self, indices):
        # Never change painter order or reassign a surviving mask.
        ids = {self.ids[i] for i in indices}
        head = self.paint.sub(lambda m: m[0] if m[1] in ids else b"", self.head)
        body = b"".join(self.items[i] for i in sorted(indices))
        return compress(head + body + self.tail, 2)

    def fit(self, scores, limit):
        """Check actual gzip bytes at every candidate; retain a verified fit."""
        scores = np.asarray(scores)
        if (
            scores.shape != (len(self.items),)
            or not np.isfinite(scores).all()
            or limit < 1
        ):
            raise ValueError("Invalid rank vector or byte budget")
        order = np.argsort(-scores, kind="stable")
        hi = len(order)
        data = self.pack(order)
        if len(data) <= limit:
            return data, hi
        lo = 0
        best = None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            data = self.pack(order[:mid])
            if len(data) <= limit:
                best = data
                lo = mid
            else:
                hi = mid
        if best is None:
            raise ValueError("Too few bytes for an ellipse and its paint")
        return best, lo


def convert(path, output, model, count, limit, *, selector=None):
    from time import perf_counter

    from splatthis.storage import atomic_output_path

    if output.suffix.lower() != ".svgz" or output.resolve() == path.resolve():
        raise ValueError("Use a separate SVGZ destination")
    if count < 1 or limit < 1:
        raise ValueError("Use positive limits")
    start = perf_counter()
    source = Source.load(path)
    placing = perf_counter()
    initial = source.place(cap=count, selector=selector)
    placement_sec = perf_counter() - placing
    shapes, _, x = correct(source, initial)
    scene = CompactScene(source.svg(shapes))
    scoring = perf_counter()
    values = predict(x, model)
    score_sec = perf_counter() - scoring
    packed, n = scene.fit(values, limit)
    with atomic_output_path(output) as temp:
        temp.write_bytes(packed)
    return dict(
        candidates=len(shapes),
        kept=n,
        bytes=len(packed),
        score_sec=score_sec,
        placement_sec=placement_sec,
        seconds=perf_counter() - start,
    )


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--placement-model",
        type=Path,
        help="Shortlist locations and scales before fitting",
    )
    parser.add_argument(
        "--splats", type=int, default=640, help="Number of candidate ellipses"
    )
    parser.add_argument("--max-bytes", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    try:
        model = load_weights(args.model)
        selector = (
            Selector(load_model(args.placement_model)) if args.placement_model else None
        )
        result = convert(
            args.source,
            args.output,
            model,
            args.splats,
            args.max_bytes,
            selector=selector,
        )
    except (OSError, ValueError, KeyError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
