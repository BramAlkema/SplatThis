"""Fit an experimental opacity codebook after the frozen fast refiner.

Run from the checkout with an installed SplatThis. Use --runs to reuse
an existing directory of per-image fast run directories. The exported
codebook and measurements stay separate from the installed model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

import numpy as np

from splatthis import FittedScene, SplatConverter
from splatthis.io import compute_quality_metrics, load_png
from splatthis.renderer import render_splats_numpy

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "corpus" / "src"


def nearest(values, levels):
    """Assign each prediction to the nearest ordered opacity level."""
    return np.searchsorted((levels[1:] + levels[:-1]) * 0.5, values)


def train(values, count):
    """One-dimensional Lloyd iteration with the saturated endpoint fixed."""
    if (
        count < 2
        or values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or values.min() < 0
        or values.max() > 1
    ):
        raise ValueError("Expected normalized opacities and at least two levels")
    uniform = np.linspace(values.min(), 1, count)
    levels = uniform.copy()
    for _ in range(100):
        indices = nearest(values, levels)
        weight = np.bincount(indices, minlength=count)
        sums = np.bincount(indices, weights=values, minlength=count)
        update = np.divide(sums, weight, out=levels.copy(), where=weight > 0)
        update[-1] = 1.0
        if np.array_equal(update, levels):
            break
        levels = update
    return uniform.astype("f4"), levels.astype("f4")


def scene_for(name, runs, destination):
    image = IMAGES / (name + ".png")
    folder = (runs or destination / "fits") / name
    if runs is None:
        folder.mkdir(parents=True, exist_ok=True)
        SplatConverter(max_splats=2000, single_pass=True, seed=0).convert(
            str(image),
            str(folder / "preview.svg"),
            artifacts_dir=str(folder),
            verbose=False,
        )
    meta = json.loads((folder / "run_manifest.json").read_text())
    scene = FittedScene.load(folder)
    if (
        meta["input_sha256"] != hashlib.sha256(image.read_bytes()).hexdigest()
        or meta["seed"] != 0
        or not meta["config"]["single_pass"]
        or len(scene.splats) != 2000
        or meta["refinement"]["passes"] != 1
        or meta["updates"] != 0
    ):
        raise ValueError(f"{folder} is not a completed 2,000-ellipse single pass")
    return scene


def measure(scene, target, out, render_svg):
    out.mkdir(parents=True, exist_ok=True)
    pixels = render_splats_numpy(
        scene.splats,
        scene.width,
        scene.height,
        scene.background_linear_rgb,
        compositing_space=scene.compositing_space,
    )
    metrics = compute_quality_metrics(target, pixels)
    svg = out / "art.svg"
    deck = out / "art.pptx"
    scene.export(svg, "svg")
    scene.export(deck, "pptx", target="powerpoint")
    compressed = out / "art.svgz"
    scene.export(compressed, "svg")
    result = dict(
        ssim=metrics["ssim_srgb"],
        psnr=metrics["psnr_srgb"],
        svg=svg.stat().st_size,
        svgz=compressed.stat().st_size,
        pptx=deck.stat().st_size,
    )
    if render_svg:
        png = out / "render.png"
        subprocess.run(
            ["rsvg-convert", "-o", str(png), str(svg)], check=True, timeout=60
        )
        rendered = compute_quality_metrics(target, load_png(png))
        result.update(
            rendered_ssim=rendered["ssim_srgb"], rendered_psnr=rendered["psnr_srgb"]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--levels", type=int, default=16)
    parser.add_argument(
        "--render-svg",
        action="store_true",
        help="also score rendered SVGs with rsvg-convert",
    )
    args = parser.parse_args()
    if args.levels < 2:
        parser.error("--levels must be at least two")
    args.output.mkdir(parents=True, exist_ok=True)
    split = json.loads((ROOT / "src/splatthis/data/ellipse.json").read_text())
    training = split["train"]
    testing = split["held_out"]
    if set(training) & set(testing):
        raise ValueError("Overlapping training and evaluation sets")

    def load(name):
        return scene_for(name, args.runs, args.output)

    values = np.asarray([s.alpha for name in training for s in load(name).splats])
    uniform, learned = train(values, args.levels)
    # Round-trip the actual portable model before evaluating it.
    path = args.output / "opacity.f32"
    learned.astype("<f4").tofile(path)
    learned = np.fromfile(path, dtype="<f4")
    report = dict(
        training=training,
        training_shapes=len(values),
        uniform=uniform.tolist(),
        learned=learned.tolist(),
        images={},
        median_changes={},
    )
    for name in testing:
        target = load_png(IMAGES / (name + ".png"))
        scene = load(name)
        original = np.array([s.alpha for s in scene.splats])
        rows = {}
        for label, table in [
            ("original", None),
            ("uniform", uniform),
            ("learned", learned),
        ]:
            alpha = original if table is None else table[nearest(original, table)]
            for s, a in zip(scene.splats, alpha, strict=True):
                s.alpha = float(a)
            rows[label] = measure(
                scene, target, args.output / name / label, args.render_svg
            )
            rows[label]["opacity_mse"] = float(np.mean((alpha - original) ** 2))
        report["images"][name] = rows
        print(name, rows["learned"]["svgz"], flush=True)
    for label in ("uniform", "learned"):
        diff = {}
        for metric in report["images"][testing[0]]["original"]:
            diffs = []
            for row in report["images"].values():
                a, b = row["original"][metric], row[label][metric]
                diffs.append(b / a - 1 if metric in ("svg", "svgz", "pptx") else b - a)
            diff[metric] = median(diffs)
        report["median_changes"][label] = diff
        print(label, diff)
    (args.output / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
