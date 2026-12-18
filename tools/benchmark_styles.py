"""Measure joint style sharing with the same ellipses and with the same byte ceiling."""

import argparse
import gzip
import json
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

if __package__:
    from . import ellipse_styles, joint_svgz, reuse_svgz, style_export
    from .benchmark_ellipse_value import verify
    from .train_budget_controller import score
    from .train_ellipse_value import digest, sources
else:
    import ellipse_styles
    import joint_svgz
    import reuse_svgz
    import style_export
    from benchmark_ellipse_value import verify
    from train_budget_controller import score
    from train_ellipse_value import digest, sources


def distinct(data):
    """Count complete and partial styles in the actual serialized drawing."""
    geometry, paint = [], []
    for item in re.findall(rb"<ellipse [^>]+/>", gzip.decompress(data)):
        angle = re.search(rb"rotate\(([^)]+)\)", item)
        geometry.append(
            (angle[1] if angle else b"0", re.search(rb"scale\(([^)]+)\)", item)[1])
        )
        paint.append(
            (
                re.search(rb'fill="(#[0-9a-f]+)"', item)[1],
                re.search(rb'mask="url\(#m(\d+)\)"', item)[1],
            )
        )
    return dict(
        geometry=len(set(geometry)),
        paint=len(set(paint)),
        styles=len(set(zip(geometry, paint))),
    )


def compare(path, out, joint, reuse, model, count, limit):
    src = joint_svgz.Source.load(path)
    p, scores, x = joint_svgz.candidates(
        src, joint, count, joint_svgz.budget(limit, count)
    )
    q = reuse_svgz.share(reuse, p, scores, x)
    baseline = reuse_svgz.compact(src, q)
    packed, n = baseline.fit(scores, limit)
    keep = np.argsort(-scores, kind="stable")[:n]
    if packed != baseline.pack(keep):
        raise ValueError("Baseline selection mismatch")
    rows = {}

    def write(method, data, kept):
        if len(data) > limit and not method.endswith("_matched"):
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

    write("reuse", packed, n)
    write("layout_matched", ellipse_styles.group_attributes(baseline).pack(keep), n)
    for name, predictor in (("diagonal", None), ("styles", model)):
        z = ellipse_styles.assign(predictor, p, q, x, scores, ellipse_styles.STRENGTH)
        scene = reuse_svgz.compact(src, z)
        original_size = len(scene.pack(keep))
        ellipse_styles.group_attributes(scene)
        write(name + "_matched", scene.pack(keep), n)
        rows[name + "_matched"]["original_layout_bytes"] = original_size
        write(name, *scene.fit(scores, limit))
    score(path, dict(grid=src.grid, rows=list(rows.values())), out)
    return dict(
        name=path.stem,
        sha256=digest(path),
        limit=limit,
        candidates=len(p),
        methods=rows,
    )


def check_links(out, groups):
    """Check that introducing SVG 2 references preserves the rendered pixels."""

    def check(row):
        source = out / row["file"]
        xml = gzip.decompress(source.read_bytes())
        linked = style_export.linked_svg(xml)
        with Image.open(source.with_suffix(".png")) as im:
            expected = im.convert("RGBA")
        rendered = subprocess.run(
            ["rsvg-convert", "-w", str(expected.width), "-h", str(expected.height)],
            input=linked,
            capture_output=True,
            check=True,
            timeout=60,
        )
        with Image.open(BytesIO(rendered.stdout)) as im:
            if not np.array_equal(expected, im.convert("RGBA")):
                raise ValueError(f"Different linked rendering for {source}")
        row.update(
            svg_bytes=len(xml),
            linked_bytes=len(linked),
            linked_instances=linked.count(b"<use "),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                check,
                (
                    g["methods"][k]
                    for g in groups
                    for k in ("reuse", "styles", "styles_matched")
                ),
            )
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
                    "geometry",
                    "paint",
                    "styles",
                    "ssim",
                    "psnr",
                )
            }
            if name == "reuse":
                continue
            for other in ["reuse"] + (
                [name.replace("styles", "diagonal")]
                if name.startswith("styles")
                else []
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
    for key in ("photos", "joint", "reuse", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--check-links", action="store_true", help="Render and compare linked SVGs"
    )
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
    model = ellipse_styles.load_model(args.model)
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
        styles_sha256=digest(args.model),
        strength=ellipse_styles.STRENGTH,
        examples=results,
    )
    for i, path in enumerate(paths, 1):
        for limit in limits:
            result = compare(path, args.out, joint, reuse, model, count, limit)
            if args.check_links:
                check_links(args.out, [result])
            results.append(result)
        print("Rendered", i, path.stem, flush=True)
        report["summary"] = summarize(results)
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
