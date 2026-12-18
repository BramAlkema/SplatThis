"""Experimental single-pass SplatThis controller for compact SVGZ files."""

from __future__ import annotations

import gzip
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from splatthis import SplatConverter, fast
from splatthis.color import linear_to_srgb_float32
from splatthis.io import generate_svg_content, load_png, srgb_to_linear
from splatthis.learned import initialize_splats

REFERENCE = Path(__file__).with_name("svgz_budget_model.json")
BLOCK = 32
CAP = 2432
ANGLE = re.compile(rb"rotate\(([-.0-9]+)\)")


@dataclass
class Source:
    canvas: tuple[int, int]
    image: np.ndarray
    background: np.ndarray

    @classmethod
    def load(cls, path: Path, *, scaled_jpeg=False) -> Source:
        with Image.open(path) as im:
            canvas = im.size
            grid = fast.fit_size(canvas)
            if scaled_jpeg and im.format == "JPEG":
                # Decode at least twice the fitting resolution where possible.
                # Preserve the original canvas even if the decoder downsamples.
                im.draft("RGB", tuple(2 * v for v in grid))
                pixels = im.convert("RGB").resize(grid, Image.Resampling.LANCZOS)
                image = srgb_to_linear(np.asarray(pixels, dtype=np.float32) / 255.0)
            else:
                image = None
        if image is None:
            image = load_png(path, grid)
        converter = SplatConverter(single_pass=True, seed=0)
        return cls(canvas, image, converter._estimate_background_color(image))

    @property
    def grid(self):
        return self.image.shape[1], self.image.shape[0]

    def features(self):
        w, h = self.grid
        # A regular sample of local differences cheaply distinguishes flat
        # backgrounds from textured regions. Include vertical and horizontal edges.
        rgb = linear_to_srgb_float32(self.image)
        diffs = [np.abs(np.diff(rgb, axis=i))[::4, ::4].ravel() for i in (0, 1)]
        edges = np.concatenate(diffs) if w * h > 1 else np.zeros(1)
        return [
            w * h / 1e6,
            float(self.canvas != self.grid),
            float(edges.mean()),
            float((edges < 0.01).mean()),
            float(rgb[::4, ::4].std()),
        ]

    def place(self, stop=None, cap=CAP, *, selector=None):
        return initialize_splats(
            self.image,
            self.background,
            cap,
            "learned",
            "srgb",
            stop_placement=stop,
            model=fast.placement_model(),
            select_fit=selector,
        )

    def correct(self, shapes):
        return fast.refine(shapes, self.image, self.background)

    def svg(self, shapes):
        native = fast.on_canvas(shapes, self.grid, self.canvas)
        return generate_svg_content(
            native,
            *self.canvas,
            background_linear_rgb=self.background,
            svg_compact=True,
        ).encode("utf-8")


def compress(svg: bytes, decimals: int) -> bytes:
    """Only reduce precision of rotation angles in the unit ellipse exporter."""
    if decimals not in (0, 1, 2):
        raise ValueError("Unsupported angle precision")
    if decimals < 2:

        def angle(m):
            return b"rotate(%g)" % round(float(m[1]), decimals)

        svg = ANGLE.sub(angle, svg)
    return gzip.compress(svg, compresslevel=9, mtime=0)


def design(features, count, refine, decimals, center, scale):
    """Interactions of image statistics with count, correction and precision."""
    z = np.clip((np.asarray(features) - center) / scale, -2.5, 2.5)
    x = np.column_stack((np.ones(len(z)), z))
    n = count / 1000
    log_count = np.log2(count / 256)
    # Per-image change in SSIM from the 256-ellipse uncorrected scene.
    quality = np.hstack(
        [x * term[:, None] for term in (log_count, refine, log_count * refine)]
    )
    # Time to finish and encoded length include a fixed cost and per-shape cost.
    cost = np.column_stack(
        (
            np.ones(len(x)),
            n,
            n * (2 - decimals),
            x[:, 1:] * n[:, None],
            x * refine[:, None],
            x * (n * refine)[:, None],
        )
    )
    return quality, cost


@dataclass(frozen=True)
class Action:
    n: int
    refine: bool
    decimals: int
    finish: float
    size: float


class Controller:
    """Replan after each block using actual elapsed time and recent placement rate."""

    def __init__(self, model, features, limit, deadline, clock):
        if not isinstance(model, dict) or model.get("schema") != 2:
            raise ValueError("Unsupported budget model")
        self.clock, self.deadline, self.limit = clock, deadline, limit
        self.n = np.repeat(np.arange(BLOCK, CAP + 1, BLOCK), 4)
        self.refine = np.tile([True, True, False, False], CAP // BLOCK)
        self.digits = np.tile([2, 1, 2, 1], CAP // BLOCK)
        q, c = design(
            np.tile(features, (len(self.n), 1)),
            self.n,
            self.refine,
            self.digits,
            model["center"],
            model["scale"],
        )
        self.gain = (
            np.einsum("ij,j->i", q, model["quality"])
            - (2 - self.digits) * model["rounding_loss"]
        )
        self.finish = np.maximum(0, np.einsum("ij,j->i", c, model["time"]))
        self.margin = model["time_margin"]
        stops = np.asarray(model["checkpoints"])
        rates = np.asarray(model["seconds_per_shape"])
        if (
            stops.ndim != 1
            or rates.shape != stops.shape
            or not len(stops)
            or stops[-1] != CAP
            or np.any(np.diff(stops) <= 0)
            or not np.isfinite(rates).all()
            or np.any(rates <= 0)
        ):
            raise ValueError("Invalid placement timings")
        # Assign measured interval rates to the centres of their intervals.
        self.reference = np.interp(
            self.n[::4], (stops + np.r_[0, stops[:-1]]) / 2, rates
        )
        self.slowdown = 1.0
        self.size = (
            np.maximum(0, np.einsum("ij,j->i", c, model["bytes"]))
            + model["byte_margin"]
        )
        if (
            not np.isfinite(self.margin)
            or not np.isfinite([self.gain, self.finish, self.size]).all()
        ):
            raise ValueError("Non-finite model predictions")
        self.rate = None
        self.last = clock()
        self.action = None

    def choose(self, placed, remaining, seconds_per_shape, *, terminal=False):
        extra = self.n - placed
        possible = (extra >= 0) & (self.size <= self.limit)
        # Scale the remaining CPU work under load. Keep a separate allowance
        # for publishing and for errors in the estimate.
        reserve = self.margin + 0.020 * (self.slowdown - 1)
        finish = self.finish * self.slowdown + reserve
        safe = possible & (
            finish + extra * seconds_per_shape <= remaining + 0.015 * (extra == 0)
        )
        if terminal:
            safe &= extra == 0
        if safe.any():
            i = np.argmax(np.where(safe, self.gain, -np.inf))
        else:
            # Even the cheapest prediction is over budget. Stop now and try
            # the cheapest completion. Publication always checks actual bytes.
            candidates = np.flatnonzero(self.n == placed)
            i = candidates[np.argmin(self.finish[candidates])]
        return Action(
            int(self.n[i]),
            bool(self.refine[i]),
            int(self.digits[i]),
            float(finish[i]),
            float(self.size[i]),
        )

    def stop(self, placed):
        if placed % BLOCK:
            return False
        now = self.clock()
        latest = (now - self.last) / BLOCK
        self.rate = latest if self.rate is None else 0.6 * latest + 0.4 * self.rate
        self.last = now
        # The first block includes setup and the widest ellipses. Use later
        # blocks to track sustained slowdowns relative to training.
        if placed >= 2 * BLOCK:
            ratio = self.rate / self.reference[placed // BLOCK - 1]
            self.slowdown = max(1.0, 0.55 * self.slowdown + 0.45 * ratio)
        self.action = self.choose(placed, self.deadline - now, self.rate)
        return self.action.n <= placed


def pack_to_limit(source, shapes, limit, decimals):
    """Try reducing rotation precision before giving up ellipses."""
    raw = source.svg(shapes)
    for digits in range(decimals, -1, -1):
        packed = compress(raw, digits)
        if len(packed) <= limit:
            return packed, len(shapes), digits
    # Greedy placement appends the most recent details last. Re-export a
    # bounded number of shorter prefixes, dropping unused gradient definitions.
    for _ in range(2):
        if len(shapes) <= 1:
            break
        n = max(1, int(len(shapes) * limit / len(packed) * 0.96))
        shapes = shapes[:n]
        packed = compress(source.svg(shapes), 0)
        if len(packed) <= limit:
            return packed, len(shapes), 0
    raise ValueError("Cannot fit the requested byte limit. No file published.")


def convert(
    path: Path,
    output: Path,
    model: dict,
    limit=50000,
    seconds=1.0,
    *,
    scaled_jpeg=False,
):
    """Run one conversion. The byte limit is enforced and a deadline miss is reported."""
    from math import isfinite
    from time import perf_counter

    from splatthis.storage import atomic_output_path

    start = perf_counter()
    if (
        not isinstance(limit, int)
        or limit <= 0
        or not isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("Expected positive byte and time limits")
    if output.suffix.lower() != ".svgz" or path.resolve() == output.resolve():
        raise ValueError("Use a separate .svgz destination")
    src = Source.load(path, scaled_jpeg=scaled_jpeg)
    policy = Controller(model, src.features(), limit, start + seconds, perf_counter)
    shapes = src.place(policy.stop)
    action = policy.action
    if action is None or action.n != len(shapes) or len(shapes) == CAP:
        # The residual vanished before the next block, or the cap was reached.
        action = policy.choose(
            ((len(shapes) + BLOCK - 1) // BLOCK) * BLOCK,
            start + seconds - perf_counter(),
            0.0,
            terminal=True,
        )
    placed = len(shapes)
    placement_end = perf_counter()
    if action.refine:
        shapes = src.correct(shapes)
    data, count, digits = pack_to_limit(src, shapes, limit, action.decimals)
    with atomic_output_path(output) as temp:
        temp.write_bytes(data)
    elapsed = perf_counter() - start
    return dict(
        n=count,
        placed=placed,
        refine=action.refine,
        decimals=digits,
        slowdown=policy.slowdown,
        predicted_finish=action.finish,
        predicted_bytes=action.size,
        placement_end=placement_end - start,
        bytes=len(data),
        sec=elapsed,
        hit=elapsed <= seconds,
    )


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=REFERENCE,
        help="Defaults to the experimental reference calibration",
    )
    parser.add_argument("--max-bytes", type=int, default=50000)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument(
        "--scaled-jpeg",
        action="store_true",
        help="Allow reduced-resolution JPEG decoding before the final resize",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file.")
    try:
        model = json.loads(args.model.read_text())
        result = convert(
            args.source,
            args.output,
            model,
            args.max_bytes,
            args.seconds,
            scaled_jpeg=args.scaled_jpeg,
        )
    except (OSError, ValueError, KeyError, TypeError) as e:
        parser.error(str(e))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
