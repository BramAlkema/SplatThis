"""Time fast SVG conversions and score the actual files with librsvg."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

from splatthis import SplatConverter, __version__, fast
from splatthis.cli import TIMED_FAST_PASSES

if __package__:
    from .train_budget_controller import digest, score
else:
    from train_budget_controller import digest, score


def convert(path, dest, count, backend, passes, seconds):
    converter = SplatConverter(
        max_splats=count,
        optimizer_backend="torch" if backend == "numpy" else backend,
        refinement_passes=passes,
        seed=0,
    )
    start = perf_counter()
    converter.convert(str(path), str(dest), seconds=seconds, verbose=False)
    elapsed = perf_counter() - start
    ref = converter.last_refinement
    if backend == "mlx" and ref["passes"] and ref["network_backend"] != "mlx":
        raise RuntimeError("Requested MLX but the correction network ran on CPU")
    data = dest.read_bytes()
    shapes = data.count(b"<ellipse ")
    if not shapes or b"<image" in data or b"<script" in data:
        raise ValueError(f"Unexpected SVG output in {dest}")
    if seconds is None and (shapes != count or ref["passes"] != passes):
        raise ValueError(f"{path} did not reach the requested shape or pass count")
    return dict(
        file=dest.name,
        bytes=len(data),
        sha256=digest(dest),
        splats=shapes,
        limit=passes,
        budget=seconds,
        seconds=elapsed,
        **ref,
    )


def unaligned(path):
    """Make a scoring control from the same shapes without changing the fit."""
    svg = path.read_bytes()
    group = b'<g transform="translate(.5 .5)">'
    if svg.count(group) != 1 or svg.count(b"</g></svg>") != 1:
        raise ValueError("Unexpected SVG grouping")
    dest = path.with_suffix(".unaligned.svg")
    dest.write_bytes(svg.replace(group, b"").replace(b"</g></svg>", b"</svg>"))
    return dict(file=dest.name)


def measure(args, index, path):
    with Image.open(path) as im:
        grid = fast.fit_size(im.size)
    jobs = [(n, None) for n in args.passes] + [
        (TIMED_FAST_PASSES, s) for s in args.seconds
    ]
    rows = []
    for rep in range(args.repeats):
        for n, seconds in jobs[:: (-1) ** (rep + index)]:
            label = f"{n}-passes" if seconds is None else f"{seconds}-seconds"
            dest = args.out / f"{index}-{path.stem}-{label}-{rep}.svg"
            row = convert(path, dest, args.splats, args.backend, n, seconds)
            row["control"] = unaligned(dest)
            rows.append(row)
    # Rendering and hashing are outside all conversion timings.
    files = [file for r in rows for file in (r, r["control"])]
    score(path, dict(rows=files, grid=grid), args.out)
    for n, seconds in jobs:
        samples = [r for r in rows if r["limit"] == n and r["budget"] == seconds]
        if seconds is None and len({r["sha256"] for r in samples}) != 1:
            raise RuntimeError(f"Non-repeatable fixed-pass export for {path}")
        label = f"{seconds}s budget" if seconds else f"{n} passes"
        print(
            path.name,
            label,
            f"{median(r['seconds'] for r in samples):.3f}s",
            f"{median(r['psnr'] for r in samples):.2f} dB",
            f"SSIM {median(r['ssim'] for r in samples):.4f}",
            "passes",
            [r["passes"] for r in samples],
            flush=True,
        )
    return dict(image=path.name, sha256=digest(path), grid=grid, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--splats", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--seconds", type=float, nargs="+", default=[])
    parser.add_argument("--backend", choices=["auto", "numpy", "mlx"], default="auto")
    args = parser.parse_args()
    if min(args.splats, args.repeats, *args.passes) < 1 or any(
        s <= 0 or not math.isfinite(s) for s in args.seconds
    ):
        parser.error("Use positive limits")
    if len(set(args.passes)) != len(args.passes) or len(set(args.seconds)) != len(
        args.seconds
    ):
        parser.error("Use distinct pass counts and distinct budgets")
    args.out.mkdir(parents=True, exist_ok=False)
    convert(args.images[0], args.out / "warmup.svg", args.splats, args.backend, 1, None)
    report = dict(version=__version__, splats=args.splats, images=[])
    for index, path in enumerate(args.images):
        report["images"].append(measure(args, index, path))
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
