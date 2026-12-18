"""Interleave CPU budget trials. Verify and score the written SVGZs after timing."""

import argparse
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree as ET

from splatthis import fast
from splatthis.budget import FitBudget
from splatthis.storage import atomic_output_path

if __package__:
    from .budget_controller import REFERENCE, Source, convert, pack_to_limit
    from .train_budget_controller import digest, inputs, score
else:
    from budget_controller import REFERENCE, Source, convert, pack_to_limit
    from train_budget_controller import digest, inputs, score


def timer(path, output, limit, seconds, fraction):
    """Use the package FitBudget with the same encoder and file guard as the model."""
    start = perf_counter()
    budget = FitBudget(max(0.001, seconds - 0.05), start, "svg", False, True)
    if fraction is not None:
        budget.placement_fraction = fraction
    source = Source.load(path)
    shapes = source.place(budget.stop_placement, cap=2000)
    placement_end = perf_counter()
    corrected = shapes
    if budget.begin_stage(len(shapes)):
        corrected = fast.refine(
            shapes, source.image, source.background, stop=budget.stop_refinement
        )
    data, count, digits = pack_to_limit(source, corrected, limit, 2)
    with atomic_output_path(output) as temp:
        temp.write_bytes(data)
    elapsed = perf_counter() - start
    return dict(
        n=count,
        placed=len(shapes),
        refine=corrected is not shapes,
        decimals=digits,
        placement_end=placement_end - start,
        bytes=len(data),
        sec=elapsed,
        hit=elapsed <= seconds,
    )


def verify(path, rows, out, limit):
    from PIL import Image

    with Image.open(path) as im:
        size = im.size
    for row in rows:
        artifact = out / row["file"]
        xml = ET.fromstring(gzip.decompress(artifact.read_bytes()))
        if not (
            artifact.stat().st_size == row["bytes"] <= limit
            and len(xml.findall(".//{*}ellipse")) == row["n"] > 0
            and not xml.findall(".//{*}image")
            and not xml.findall(".//{*}script")
            and (int(xml.get("width")), int(xml.get("height"))) == size
        ):
            raise ValueError(f"Export verification failed for {artifact}")
    score(path, dict(grid=fast.fit_size(size), rows=rows), out)


def summarize(rows):
    by_method = defaultdict(dict)
    for r in rows:
        by_method[r["method"]][r["name"], r["repeat"]] = r
    results = {}
    for method, trials in by_method.items():
        group = list(trials.values())
        stats = {
            k: median(r[k] for r in group)
            for k in ("sec", "bytes", "n", "ssim", "psnr")
        }
        stats.update(
            hits=sum(r["hit"] for r in group),
            runs=len(group),
            worst_sec=max(r["sec"] for r in group),
            refined=sum(r["refine"] for r in group),
            rounded=sum(r["decimals"] < 2 for r in group),
            truncated=sum(r["placed"] != r["n"] for r in group),
        )
        if method != "controller":
            diffs = [
                by_method["controller"][k]["ssim"] - v["ssim"]
                for k, v in trials.items()
            ]
            matched = [
                by_method["controller"][k]["ssim"] - v["ssim"]
                for k, v in trials.items()
                if v["hit"] and by_method["controller"][k]["hit"]
            ]
            stats.update(
                matched_hits=len(matched),
                matched_controller_gain=median(matched) if matched else None,
                controller_ssim_gain=median(diffs),
                controller_ssim_wins=sum(d > 0 for d in diffs),
            )
        results[method] = stats
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--extra", type=Path, nargs="+", default=[])
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--max-bytes", type=int, default=50000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    paths = inputs(False, args.photos) + args.extra
    if len(set(p.stem for p in paths)) != len(paths):
        parser.error("Use a unique filename stem for each test image")
    if args.max_bytes <= 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("Expected positive byte and time limits")
    if any(digest(p) in model["training_images"] for p in paths):
        parser.error("Evaluation includes a training image")
    if args.repeats < 1:
        parser.error("Need at least one repeat")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    limit, seconds = args.max_bytes, args.seconds
    # Warm up both networks and SVGZ generation without using a test image.
    convert(inputs(True)[0], out / "warm.svgz", model, limit, seconds)
    rows = []
    for repeat in range(args.repeats):
        jobs = [
            (path, method)
            for path in paths
            for method in ("controller", "timer", "timer80")
        ]
        random.Random(repeat + 421).shuffle(jobs)
        for path, method in jobs:
            dest = out / f"{path.stem}-{method}-{repeat}.svgz"
            if method == "controller":
                d = convert(path, dest, model, limit, seconds)
            else:
                d = timer(
                    path, dest, limit, seconds, 0.8 if method == "timer80" else None
                )
            d.update(name=path.stem, method=method, repeat=repeat, file=dest.name)
            print(
                dest.stem, d["n"], d["bytes"], round(d["sec"], 3), d["hit"], flush=True
            )
            rows.append(d)
            (out / "timings.json").write_text(json.dumps(rows, indent=2))
    for path in paths:
        verify(path, [r for r in rows if r["name"] == path.stem], out, limit)
        print("Verified", path.stem, flush=True)
    report = dict(
        seconds=seconds,
        max_bytes=limit,
        model_sha256=digest(args.model),
        evaluation={p.stem: digest(p) for p in paths},
        summary=summarize(rows),
        runs=rows,
    )
    if args.extra:
        extra = {p.stem for p in args.extra}
        report["original"] = summarize([r for r in rows if r["name"] not in extra])
        report["extra"] = summarize([r for r in rows if r["name"] in extra])
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
