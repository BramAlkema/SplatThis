"""Measure SVGZ sharing with the same ellipses and with the same byte ceiling."""

import argparse
import gzip
import json
import random
import re
from pathlib import Path
from statistics import median

import numpy as np

if __package__:
    from . import joint_svgz, reuse_svgz
    from .benchmark_ellipse_value import verify
    from .train_budget_controller import score
    from .train_ellipse_value import digest, sources
else:
    import joint_svgz
    import reuse_svgz
    from benchmark_ellipse_value import verify
    from train_budget_controller import score
    from train_ellipse_value import digest, sources


def distinct(data):
    """Count actual serialized tokens, including zero for an omitted rotation."""
    xml = gzip.decompress(data)
    ellipses = re.findall(rb"<ellipse [^>]+/>", xml)

    def values(pattern, default=None):
        unique = set()
        for item in ellipses:
            match = re.search(pattern, item)
            if not match and default is None:
                raise ValueError(f"Unexpected compact ellipse {item!r}")
            unique.add(match[1] if match else default)
        return len(unique)

    return dict(
        colours=values(rb'fill="(#[0-9a-f]+)"'),
        angles=values(rb"rotate\(([^)]+)\)", b"0"),
        size_pairs=values(rb"scale\(([^)]+)\)"),
        masks=values(rb'mask="url\(#m(\d+)\)"'),
    )


def compare(path, out, joint, reuse, count, limit):
    src = joint_svgz.Source.load(path)
    p, scores, x = joint_svgz.candidates(
        src, joint, count, joint_svgz.budget(limit, count)
    )
    baseline = joint_svgz.compact(src, p)
    packed, n = baseline.fit(scores, limit)
    keep = np.argsort(-scores, kind="stable")[:n]
    if packed != baseline.pack(keep):
        raise ValueError("Baseline selection mismatch")
    rows = {}

    def write(method, data, kept):
        if len(data) > limit:
            raise ValueError("Exceeded byte limit")
        verify(data, kept, src.canvas)
        dest = out / f"{path.stem}-{limit}-{method}.svgz"
        dest.write_bytes(data)
        rows[method] = dict(
            file=dest.name,
            kept=kept,
            bytes=len(data),
            sha256=digest(dest),
            **distinct(data),
        )

    write("joint", packed, n)
    for name in ("nearest", "reuse"):
        q = reuse_svgz.share(reuse, p, scores, x, nearest=name == "nearest")
        scene = reuse_svgz.compact(src, q)
        write(name + "_matched", scene.pack(keep), n)
        write(name, *scene.fit(scores, limit))
    score(path, dict(grid=src.grid, rows=list(rows.values())), out)
    return dict(
        name=path.stem,
        sha256=digest(path),
        limit=limit,
        candidates=len(p),
        methods=rows,
    )


def summarize(groups):
    summaries = {}
    for limit in sorted({g["limit"] for g in groups}):
        rows = [g["methods"] for g in groups if g["limit"] == limit]
        stats = {}
        for name in rows[0]:
            stats[name] = {
                k: median(r[name][k] for r in rows)
                for k in (
                    "kept",
                    "bytes",
                    "colours",
                    "angles",
                    "size_pairs",
                    "masks",
                    "ssim",
                    "psnr",
                )
            }
            if name == "joint":
                continue
            for other in ["joint"] + (
                [name.replace("reuse", "nearest")] if name.startswith("reuse") else []
            ):
                pairs = [(r[name], r[other]) for r in rows]
                delta = {"saved": 1 - median(a["bytes"] / b["bytes"] for a, b in pairs)}
                for key in ("ssim", "psnr"):
                    changes = [a[key] - b[key] for a, b in pairs]
                    delta[key] = median(changes)
                    delta[key + "_wins"] = sum(v > 0 for v in changes)
                    delta[key + "_worst"] = min(changes)
                stats[name]["vs_" + other] = delta
        summaries[str(limit)] = stats
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "joint", "reuse", "out"):
        parser.add_argument(key, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--chameleon", action="store_true")
    group.add_argument(
        "--large",
        action="store_true",
        help="Use the local fast-validation photo directory",
    )
    args = parser.parse_args()
    joint = joint_svgz.load_model(args.joint)
    reuse = reuse_svgz.load_model(args.reuse)
    if args.large:
        paths = [
            args.photos / name
            for name in ("forest.jpg", "lorikeet.png", "mountains.jpg", "portrait.jpg")
        ]
        count, limits = 2000, (36688,)
    elif args.chameleon:
        paths = [Path("docs/corpus/src/chameleon.png")]
        count, limits = 2000, (24000, 36688, 60000)
    else:
        paths = [path for path, _ in sources(args.photos, "val")]
        random.Random(421).shuffle(paths)
        paths = paths[72:]
        if len(paths) != 28:
            parser.error("Expected the BSDS500 validation partition")
        count, limits = 640, (8000, 12000)
    args.out.mkdir(exist_ok=True, parents=True)
    results = []
    report = dict(
        joint_sha256=digest(args.joint),
        reuse_sha256=digest(args.reuse),
        examples=results,
    )
    for i, path in enumerate(paths, 1):
        for limit in limits:
            results.append(compare(path, args.out, joint, reuse, count, limit))
        print("Rendered", i, path.stem, flush=True)
        report["summary"] = summarize(results)
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
