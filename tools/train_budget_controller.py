"""Collect timing and rendered quality targets for the experimental SVGZ controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis.io import compute_quality_metrics, load_png

if __package__:
    from .budget_controller import CAP, Source, compress, design
else:
    from budget_controller import CAP, Source, compress, design

ROOT = Path(__file__).resolve().parents[1]
SPLIT = json.loads((ROOT / "src/splatthis/data/ellipse.json").read_text())
CHECKPOINTS = (256, 640, 1024, 1536, 2048, CAP)


def inputs(training, photos=None):
    names = SPLIT["train" if training else "held_out"]
    sources = [ROOT / "docs/corpus/src" / (name + ".png") for name in names]
    if photos:
        names = (
            ["gull.jpg", "cat.jpg", "bridge.jpg"]
            if training
            else [
                "forest.jpg",
                "lorikeet.png",
                "mountains.jpg",
                "portrait.jpg",
                "sunflower.png",
            ]
        )
        sources.extend(photos / name for name in names)
    return sources


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(path, out):
    src = Source.load(path)
    features = src.features()
    stamps = {}

    def checkpoint(n):
        if n in CHECKPOINTS:
            stamps[n] = perf_counter() - start
        return False

    start = perf_counter()
    population = src.place(checkpoint)
    stamps[len(population)] = perf_counter() - start
    rows = []
    for n, placement in stamps.items():
        shapes = population[:n]
        for refine in (False, True):
            start = perf_counter()
            corrected = src.correct(shapes) if refine else shapes
            raw = src.svg(corrected)
            setup = perf_counter() - start
            for decimals in (2, 1):
                start = perf_counter()
                data = compress(raw, decimals)
                duration = setup + perf_counter() - start
                file = f"{path.stem}-{n}-{int(refine)}-{decimals}.svgz"
                (out / file).write_bytes(data)
                rows.append(
                    dict(
                        n=n,
                        placement=placement,
                        refine=refine,
                        decimals=decimals,
                        finish=duration,
                        bytes=len(data),
                        file=file,
                    )
                )
    return dict(
        name=path.stem, sha256=digest(path), grid=src.grid, features=features, rows=rows
    )


def score(path, group, out):
    size = tuple(group["grid"])
    reference = load_png(path, size)

    def render(row):
        file = out / row["file"]
        png = file.with_suffix(".png")
        subprocess.run(
            [
                "rsvg-convert",
                "-w",
                str(size[0]),
                "-h",
                str(size[1]),
                "-o",
                str(png),
                str(file),
            ],
            check=True,
            timeout=60,
        )
        metrics = compute_quality_metrics(reference, load_png(png))
        row.update(ssim=metrics["ssim_srgb"], psnr=metrics["psnr_srgb"])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(render, group["rows"]))


def record(paths, out):
    out.mkdir(exist_ok=True, parents=True)
    warm = Source.load(paths[0])
    warm.svg(warm.correct(warm.place(cap=128)))
    data = []
    for path in paths:
        group = collect(path, out)
        print("Collected", path.stem, len(group["rows"]), flush=True)
        data.append(group)
        (out / "measurements.json").write_text(json.dumps(data, indent=2))
    for path, group in zip(paths, data, strict=True):
        score(path, group, out)
        print("Scored", path.stem, flush=True)
        (out / "training.json").write_text(json.dumps(data, indent=2))
    return data


def ridge(x, y, penalty):
    return np.linalg.solve(
        np.einsum("ij,ik->jk", x, x) + np.eye(x.shape[1]) * penalty,
        np.einsum("ij,i->j", x, y),
    )


def train(groups):
    """Learn utility relative to each image's own starting quality, plus two costs."""
    rows = []
    angle_changes = []
    rates = []
    for group in groups:
        pairs = {(r["n"], r["refine"], r["decimals"]): r for r in group["rows"]}
        base = pairs[CHECKPOINTS[0], False, 2]["ssim"]
        elapsed = [0.0] + [pairs[n, False, 2]["placement"] for n in CHECKPOINTS]
        rates.append(np.diff(elapsed) / np.diff([0, *CHECKPOINTS]))
        for r in group["rows"]:
            if r["decimals"] == 2:
                rounded = pairs[r["n"], r["refine"], 1]["ssim"]
                angle_changes.append(abs(r["ssim"] - rounded))
            rows.append(dict(r, features=group["features"], gain=r["ssim"] - base))

    def column(key):
        return np.array([r[key] for r in rows])

    features = column("features")
    center = features.mean(axis=0)
    scale = np.maximum(1e-5, features.std(axis=0))
    q, c = design(
        features, column("n"), column("refine"), column("decimals"), center, scale
    )
    full = column("decimals") == 2
    # With few distinct sources, shrink the per-image interactions more
    # strongly than the three common terms (count, refine and their product).
    penalty = np.full(q.shape[1], 64.0)
    penalty[:: features.shape[1] + 1] = 0.1
    quality = ridge(q[full], column("gain")[full], penalty)
    duration = ridge(c, column("finish"), 0.15)
    size = ridge(c, column("bytes"), 0.15)
    if not all(np.isfinite(v).all() for v in (quality, duration, size, angle_changes)):
        raise ValueError("Non-finite training targets")
    # Held back for publication, scheduling jitter, and a possible precision retry.
    time_margin = 0.105 + max(
        0.0,
        float(np.quantile(column("finish") - np.einsum("ij,j->i", c, duration), 0.95)),
    )
    byte_margin = max(
        0.0, float(np.quantile(column("bytes") - np.einsum("ij,j->i", c, size), 0.95))
    )
    return dict(
        schema=2,
        checkpoints=CHECKPOINTS,
        seconds_per_shape=np.median(rates, axis=0).tolist(),
        center=center.tolist(),
        scale=scale.tolist(),
        quality=quality.tolist(),
        time=duration.tolist(),
        bytes=size.tolist(),
        time_margin=time_margin,
        byte_margin=byte_margin,
        rounding_loss=float(np.quantile(angle_changes, 0.95)),
        training_images=[g["sha256"] for g in groups],
        examples=len(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos",
        type=Path,
        help="Directory with the eight optional validation photos",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--reuse", action="store_true", help="Refit from previously scored checkpoints"
    )
    args = parser.parse_args()
    paths = inputs(True, args.photos)
    if args.reuse:
        data = json.loads((args.out / "training.json").read_text())
        if [digest(p) for p in paths] != [g["sha256"] for g in data]:
            parser.error("Training images changed since measurement")
        if any("ssim" not in row for group in data for row in group["rows"]):
            parser.error("Some training examples are missing their rendered scores")
    else:
        data = record(paths, args.out)
    model = train(data)
    path = args.out / "model.json"
    path.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
    print(
        f"Fitted {model['examples']} examples from {len(paths)} images. Model saved to {path}"
    )


if __name__ == "__main__":
    main()
