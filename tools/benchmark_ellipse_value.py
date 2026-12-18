"""Measure SVGZ pruning against ordered removal and a separately refined prefix."""

import argparse
import gzip
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np

from splatthis.color import linear_to_srgb_float32

if __package__:
    from .ellipse_dataset import digest
    from .ellipse_labels import byte_costs, removal_error
    from .ellipse_value import CompactScene, Source, correct, load_weights, predict
    from .train_budget_controller import score
    from .train_ellipse_value import rank, sources
else:
    from ellipse_dataset import digest
    from ellipse_labels import byte_costs, removal_error
    from ellipse_value import CompactScene, Source, correct, load_weights, predict
    from train_budget_controller import score
    from train_ellipse_value import rank, sources


def verify(data, count, canvas):
    xml = ET.fromstring(gzip.decompress(data))
    items = xml.findall(".//{*}ellipse")
    ids = {node.get("id") for node in xml.iter() if node.get("id")}
    if (
        len(items) != count
        or not count
        or xml.findall(".//{*}image")
        or xml.findall(".//{*}script")
        or canvas != (int(xml.get("width")), int(xml.get("height")))
    ):
        raise ValueError("Invalid SVGZ export")
    for node in xml.iter():
        for attr in ("fill", "mask"):
            value = node.get(attr, "")
            if value.startswith("url(#") and value[5:-1] not in ids:
                raise ValueError("Broken shared paint")


def compare(path, out, model, count, fraction):
    src = Source.load(path)
    initial = src.place(cap=count)
    shapes, params, x = correct(src, initial)
    svg = src.svg(shapes)
    scene = CompactScene(svg)
    start = perf_counter()
    values = predict(x, model)
    inference = perf_counter() - start
    full = scene.pack(range(len(shapes)))
    limit = int(len(full) * fraction)
    ranked = scene.fit(values, limit)
    prefix = scene.fit(-np.arange(len(shapes)), limit)
    # Placement is independent of the cap except for importance ordering.
    # Refine the shorter starting sequence separately, then check its bytes.
    shorter = src.correct(initial[: prefix[1]])
    refit = CompactScene(src.svg(shorter)).fit(-np.arange(len(shorter)), limit)
    error = removal_error(
        params,
        linear_to_srgb_float32(src.image),
        linear_to_srgb_float32(src.background),
    )
    target = rank(error / byte_costs(svg))
    rows = []
    for name, (data, n) in (
        ("full", (full, len(shapes))),
        ("prefix", prefix),
        ("refit", refit),
        ("ranked", ranked),
    ):
        verify(data, n, src.canvas)
        if name != "full" and len(data) > limit:
            raise ValueError("Byte limit exceeded")
        file = out / f"{path.stem}-{name}.svgz"
        file.write_bytes(data)
        rows.append(dict(file=file.name, method=name, bytes=len(data), n=n))
    group = dict(grid=src.grid, rows=rows)
    score(path, group, out)
    return dict(
        name=path.stem,
        sha256=digest(path),
        limit=limit,
        rank_correlation=float(np.corrcoef(target, rank(values))[0, 1]),
        score_sec=inference,
        methods={row["method"]: row for row in rows},
    )


def summarize(groups):
    summaries = {}
    for method in ("full", "prefix", "refit", "ranked"):
        rows = [g["methods"][method] for g in groups]
        stats = {k: median(r[k] for r in rows) for k in ("n", "bytes", "ssim", "psnr")}
        for metric in ("ssim", "psnr"):
            diffs = [
                g["methods"]["ranked"][metric] - g["methods"][method][metric]
                for g in groups
            ]
            stats["ranked_" + metric + "_wins"] = sum(d > 0 for d in diffs)
            stats["ranked_" + metric + "_gain"] = median(diffs)
        summaries[method] = stats
    return dict(
        images=len(groups),
        median_correlation=median(g["rank_correlation"] for g in groups),
        median_score_ms=median(g["score_sec"] for g in groups) * 1000,
        median_fraction=median(
            g["methods"]["ranked"]["bytes"] / g["methods"]["full"]["bytes"]
            for g in groups
        ),
        methods=summaries,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--images", type=int, default=24)
    parser.add_argument("--splats", type=int, default=640)
    parser.add_argument("--fraction", type=float, default=0.80)
    parser.add_argument(
        "--chameleon",
        action="store_true",
        help="Separate example instead of validation",
    )
    args = parser.parse_args()
    if not 0 < args.fraction < 1 or args.splats < 1 or args.images < 1:
        parser.error("Use positive counts and a fraction between zero and one")
    model = load_weights(args.model)
    if args.chameleon:
        paths = [Path("docs/corpus/src/chameleon.png")]
    else:
        paths = [path for path, _ in sources(args.photos, "val")]
        random.Random(421).shuffle(paths)
        paths = paths[: args.images]
    args.out.mkdir(exist_ok=True, parents=True)
    results = []
    for path in paths:
        r = compare(path, args.out, model, args.splats, args.fraction)
        results.append(r)
        print(
            len(results),
            path.stem,
            round(r["rank_correlation"], 3),
            {k: round(v["ssim"], 4) for k, v in r["methods"].items()},
            flush=True,
        )
        report = dict(
            model_sha256=digest(args.model),
            fraction=args.fraction,
            examples=results,
            summary=summarize(results),
        )
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
