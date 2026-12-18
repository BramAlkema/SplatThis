"""Measure byte-conditioned SVGZ against the independent stages and a fixed input."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

if __package__:
    from . import early_placement, ellipse_value, joint_svgz
    from .benchmark_ellipse_value import verify
    from .train_budget_controller import score
    from .train_ellipse_value import digest, sources
else:
    import early_placement
    import ellipse_value
    import joint_svgz
    from benchmark_ellipse_value import verify
    from train_budget_controller import score
    from train_ellipse_value import digest, sources

METHODS = ("separate", "fixed", "joint")


def measure(path, out, placement, ranker, model, count, limit, rng, repeats):
    rows = {}
    order = list(METHODS)
    for rep in range(repeats):
        if rep % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for method in order:
            dest = out / f"{path.stem}-{limit}-{method}.svgz"
            if method == "separate":
                result = ellipse_value.convert(
                    path,
                    dest,
                    ranker,
                    count,
                    limit,
                    selector=early_placement.Selector(placement),
                )
            else:
                result = joint_svgz.convert(
                    path,
                    dest,
                    model,
                    count,
                    limit,
                    fixed_level=0.0 if method == "fixed" else None,
                )
            checksum = digest(dest)
            if rep == 0:
                rows[method] = dict(
                    file=dest.name,
                    kept=result["kept"],
                    bytes=result["bytes"],
                    sha256=checksum,
                    times=[],
                )
            row = rows[method]
            if checksum != row["sha256"] or result["bytes"] > limit:
                raise ValueError(f"Inconsistent repeat or oversize file {dest}")
            row["times"].append(result["seconds"])
    src = ellipse_value.Source.load(path)
    for row in rows.values():
        row["seconds"] = median(row["times"])
        verify((out / row["file"]).read_bytes(), row["kept"], src.canvas)
    return dict(
        name=path.stem, sha256=digest(path), limit=limit, grid=src.grid, methods=rows
    )


def summarize(groups):
    summaries = {}
    for limit in sorted({g["limit"] for g in groups}):
        rows = [g["methods"] for g in groups if g["limit"] == limit]
        stats = {}
        for name in METHODS:
            stat = {
                k: median(r[name][k] for r in rows)
                for k in ("kept", "bytes", "seconds", "ssim", "psnr")
            }
            if name != "joint":
                for key in ("ssim", "psnr"):
                    diff = [r["joint"][key] - r[name][key] for r in rows]
                    stat["joint_" + key + "_change"] = median(diff)
                    stat["joint_" + key + "_wins"] = sum(v > 0 for v in diff)
                    stat["joint_" + key + "_worst"] = min(diff)
                stat["joint_time_saved"] = 1 - median(
                    r["joint"]["seconds"] / r[name]["seconds"] for r in rows
                )
            stats[name] = stat
        summaries[str(limit)] = stats
    return summaries


def smaller(paths, report, model, out):
    """Re-encode with smaller limits, retaining the original baseline for comparison."""
    groups = []
    sources_by_hash = {digest(path): path for path in paths}
    for i, original in enumerate(report["examples"], 1):
        path = sources_by_hash[original["sha256"]]
        source = ellipse_value.Source.load(path)
        base = original["methods"]["separate"]
        rows = []
        for rate in (0.975, 0.95):
            limit = int(original["limit"] * rate)
            dest = out / f"{path.stem}-{limit}-joint.svgz"
            row = joint_svgz.convert(path, dest, model, report["count"], limit)
            verify(dest.read_bytes(), row["kept"], source.canvas)
            if row["bytes"] > limit:
                raise ValueError(f"Oversize file {dest}")
            row.update(file=dest.name, limit=limit, sha256=digest(dest))
            rows.append(row)
        score(path, dict(grid=source.grid, rows=rows), out)
        for row in rows:
            row.update(
                saved=1 - row["bytes"] / base["bytes"],
                ssim_change=row["ssim"] - base["ssim"],
                psnr_change=row["psnr"] - base["psnr"],
            )
        groups.append(dict(name=path.stem, baseline_limit=original["limit"], rows=rows))
        print("Smaller files", i, path.stem, flush=True)
    stats = {}
    for limit in sorted({r["limit"] for g in groups for r in g["rows"]}):
        rows = [r for g in groups for r in g["rows"] if r["limit"] == limit]
        stats[str(limit)] = {
            k: median(r[k] for r in rows)
            for k in ("bytes", "saved", "ssim_change", "psnr_change")
        }
        stats[str(limit)]["both_improved"] = sum(
            r["ssim_change"] > 0 and r["psnr_change"] > 0 for r in rows
        )
    result = dict(joint_sha256=report["joint_sha256"], examples=groups, summary=stats)
    (out / "smaller.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "placement", "ranker", "joint", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--chameleon", action="store_true")
    parser.add_argument(
        "--smaller",
        action="store_true",
        help="Also measure 2.5% and 5% lower byte limits",
    )
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use a positive repeat count")
    if args.chameleon:
        paths = [Path("docs/corpus/src/chameleon.png")]
        count, limits = 2000, (24000, 36688)
    else:
        paths = [p for p, _ in sources(args.photos, "val")]
        random.Random(421).shuffle(paths)
        paths = paths[48:72]
        if len(paths) != 24:
            parser.error("Expected the BSDS500 validation partition")
        count, limits = 640, (8000, 12000)
    placement = early_placement.load_model(args.placement)
    ranker = ellipse_value.load_weights(args.ranker)
    joint = joint_svgz.load_model(args.joint)
    args.out.mkdir(exist_ok=True, parents=True)
    src = ellipse_value.Source.load(paths[0])
    joint_svgz.propose(src, joint, 128, 0.0)
    ellipse_value.proposals(src, 128)
    groups = []
    report = dict(
        count=count,
        repeats=args.repeats,
        images=len(paths),
        placement_sha256=digest(args.placement),
        ranker_sha256=digest(args.ranker),
        joint_sha256=digest(args.joint),
        examples=groups,
    )
    rng = random.Random(421)
    for i, path in enumerate(paths, 1):
        for limit in limits:
            groups.append(
                measure(
                    path,
                    args.out,
                    placement,
                    ranker,
                    joint,
                    count,
                    limit,
                    rng,
                    args.repeats,
                )
            )
        (args.out / "timings.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print("Timed", i, path.stem, flush=True)
    for i, group in enumerate(groups):
        score(
            paths[i // len(limits)],
            dict(grid=group["grid"], rows=list(group["methods"].values())),
            args.out,
        )
        print("Rendered", i + 1, group["name"], group["limit"], flush=True)
    report["summary"] = summarize(groups)
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report["summary"], indent=2))
    if args.smaller:
        smaller(paths, report, joint, args.out)


if __name__ == "__main__":
    main()
