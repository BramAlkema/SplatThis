"""Compare early placement policies at identical measured SVGZ byte limits."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

from splatthis.learned import _steps

if __package__:
    from .benchmark_ellipse_value import verify
    from .early_placement import Selector, load_model
    from .ellipse_value import Source, convert, load_weights
    from .train_budget_controller import score
    from .train_ellipse_value import digest, sources
else:
    from benchmark_ellipse_value import verify
    from early_placement import Selector, load_model
    from ellipse_value import Source, convert, load_weights
    from train_budget_controller import score
    from train_ellipse_value import digest, sources


def measure(path, out, ranker, model, full, limit, repeats, rng):
    reduced = full * 7 // 8
    methods = {
        "baseline": (full, None),
        "fewer": (reduced, None),
        "heuristic": (reduced, Selector(None)),
        "scale_only": (reduced, Selector(model, weight=0)),
        "early": (reduced, Selector(model)),
        "early_full": (full, Selector(model)),
    }
    source = Source.load(path)
    rows = {}
    order = list(methods)
    for rep in range(repeats):
        if rep % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for name in order:
            count, selector = methods[name]
            dest = out / f"{path.stem}-{name}.svgz"
            data = convert(path, dest, ranker, count, limit, selector=selector)
            if data["bytes"] > limit:
                raise ValueError(f"{dest} exceeds budget")
            checksum = digest(dest)
            if rep == 0:
                fits = (
                    selector.fits
                    if selector
                    else sum(
                        len(_steps(*source.grid, i)) for i in range(data["candidates"])
                    )
                )
                rows[name] = dict(
                    file=dest.name,
                    sha256=checksum,
                    scale_fits=fits,
                    candidates=data["candidates"],
                    kept=data["kept"],
                    bytes=data["bytes"],
                    times=[],
                    placement_times=[],
                )
            row = rows[name]
            if checksum != row["sha256"]:
                raise ValueError(f"Inconsistent repeat for {dest}")
            row["times"].append(data["seconds"])
            row["placement_times"].append(data["placement_sec"])
    for row in rows.values():
        row["seconds"] = median(row["times"])
        row["placement_sec"] = median(row["placement_times"])
        verify((out / row["file"]).read_bytes(), row["kept"], source.canvas)
    return dict(name=path.stem, sha256=digest(path), grid=source.grid, methods=rows)


def summarize(groups):
    summaries = {}
    for method in groups[0]["methods"]:
        rows = [g["methods"][method] for g in groups]
        pairs = list(zip(rows, [g["methods"]["baseline"] for g in groups]))
        stats = {
            k: median(r[k] for r in rows)
            for k in (
                "candidates",
                "kept",
                "scale_fits",
                "seconds",
                "placement_sec",
                "bytes",
                "ssim",
                "psnr",
            )
        }
        for key in ("seconds", "placement_sec", "scale_fits"):
            stats[key + "_saved"] = 1 - median(a[key] / b[key] for a, b in pairs)
        for key in ("ssim", "psnr"):
            deltas = [a[key] - b[key] for a, b in pairs]
            stats[key + "_gain"] = median(deltas)
            stats[key + "_worst"] = min(deltas)
            stats[key + "_wins"] = sum(x > 0 for x in deltas)
        summaries[method] = stats
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("ranker", type=Path)
    parser.add_argument("placement", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--chameleon", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    if args.chameleon:
        paths = [Path("docs/corpus/src/chameleon.png")]
        full, limit = 2000, 36688
    else:
        paths = [p for p, _ in sources(args.photos, "val")]
        random.Random(421).shuffle(paths)
        paths = paths[24:48]
        if len(paths) != 24:
            parser.error("Expected the BSDS500 validation partition")
        full, limit = 640, 12000
    ranker = load_weights(args.ranker)
    model = load_model(args.placement)
    args.out.mkdir(exist_ok=True, parents=True)
    warm = Source.load(paths[0])
    warm.svg(warm.correct(warm.place(cap=128, selector=Selector(model))))
    results = []
    report = dict(
        ranker_sha256=digest(args.ranker),
        placement_sha256=digest(args.placement),
        limit=limit,
        repeats=args.repeats,
        examples=results,
    )
    rng = random.Random(421)
    for i, path in enumerate(paths, 1):
        results.append(
            measure(path, args.out, ranker, model, full, limit, args.repeats, rng)
        )
        (args.out / "timings.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print("Timed", i, path.stem, flush=True)
    for i, (path, group) in enumerate(zip(paths, results), 1):
        score(
            path,
            dict(grid=group["grid"], rows=list(group["methods"].values())),
            args.out,
        )
        print("Rendered", i, path.stem, flush=True)
    report["summary"] = summarize(results)
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
