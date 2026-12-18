"""Fit each corpus image once, measure the emitters, and check output structure."""

import argparse
import gzip
import json
from email import policy
from email.parser import BytesParser
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from splatthis import FittedScene, SplatConverter
from splatthis.scene import output_files

ROOT = Path(__file__).resolve().parents[1]


def verify(fmt: str, file: Path, count: int) -> None:
    data = file.read_bytes()
    if file.suffix == ".svgz":
        data = gzip.decompress(data)
    if fmt in ("pptx", "epub"):
        with ZipFile(file) as package:
            assert package.testzip() is None
            if fmt == "pptx":
                slide = ET.fromstring(package.read("ppt/slides/slide1.xml"))
                assert len(slide.findall('.//{*}prstGeom[@prst="ellipse"]')) == count
                assert not slide.findall(".//{*}pic")
                assert not any(n.startswith("ppt/media/") for n in package.namelist())
                return
            assert package.read("mimetype") == b"application/epub+zip"
            data = package.read(
                next(n for n in package.namelist() if n.endswith(".svg"))
            )
    if fmt in ("epub", "svg"):
        assert len(ET.fromstring(data).findall(".//{*}ellipse")) == count
    elif fmt == "css":
        assert data.count(b'<i class="splat') == count
        assert all(
            tag not in data
            for tag in (
                b"<img",
                b"<script",
                b"<svg",
                b"<canvas",
                b"data:image",
                b"url(",
            )
        )
    elif fmt == "canvas":
        assert b"createRadialGradient" in data and b"data:image" not in data
    elif fmt == "eml":
        msg = BytesParser(policy=policy.default).parsebytes(data)
        html = msg.get_body(preferencelist=("html",)).get_content()
        assert 'data-compositor="css-splats-email"' in html and "<script" not in html
        assert len(html.encode()) < 102 * 1024


def benchmark(source: Path, args: argparse.Namespace) -> dict:
    run = args.output / source.stem
    run.mkdir(parents=True, exist_ok=True)
    converter = SplatConverter(
        max_splats=args.splats,
        initializer="learned",
        single_pass=args.single_pass,
        stages=[args.updates],
        optimizer_backend=args.backend,
        seed=0,
    )
    if (
        args.updates
        and args.backend in ("torch", "mlx")
        and converter.optimizer_backend != args.backend
    ):
        raise RuntimeError(
            f"Requested {args.backend}, got {converter.optimizer_backend}"
        )
    start = perf_counter()
    converter.convert(
        str(source), str(run / "fit.svg"), artifacts_dir=str(run), verbose=False
    )
    fit_seconds = perf_counter() - start
    scene = FittedScene.load(run)
    meta = json.loads((run / "run_manifest.json").read_text())
    if (
        args.single_pass
        and args.backend == "mlx"
        and meta["refinement"]["network_backend"] != "mlx"
    ):
        raise RuntimeError("Requested MLX inference but no MLX GPU was used")
    row = {
        "image": source.stem,
        "splats": len(scene.splats),
        "backend": meta["refinement"]["backend"]
        if args.single_pass
        else meta["config"]["optimizer_backend"],
        "updates": sum(s["iterations"] for s in meta["stages"]),
        "internal_ssim_srgb": meta["internal_metrics"]["ssim_srgb"],
        "fit_with_diagnostics_and_svg_s": fit_seconds,
        "exports": {},
    }
    jobs = [(fmt, fmt, path, {}) for fmt, path in output_files(run).items()]
    jobs.extend(
        [
            (
                "css_compact",
                "css",
                run / "compact.html",
                {"css_compact": True, "css_responsive": True},
            ),
            ("svgz", "svg", run / "artwork.svgz", {}),
            ("svg_compact", "svg", run / "compact.svg", {"svg_compact": True}),
            ("svgz_compact", "svg", run / "compact.svgz", {"svg_compact": True}),
            ("epub_compact", "epub", run / "compact.epub", {"svg_compact": True}),
        ]
    )
    for target in ("powerpoint", "eurooffice"):
        jobs.append((target, "pptx", run / (target + ".pptx"), {"target": target}))
    for label, fmt, path, options in jobs:
        start = perf_counter()
        scene.export(path, fmt, **options)
        elapsed = perf_counter() - start
        verify(fmt, path, len(scene.splats))
        entry = {"bytes": path.stat().st_size, "export_s": elapsed}
        if fmt in ("css", "canvas"):
            entry["gzip_bytes"] = len(gzip.compress(path.read_bytes(), mtime=0))
        row["exports"][label] = entry
    scene.save(run / "artwork.json")
    row["exports"]["scene_json"] = {"bytes": (run / "artwork.json").stat().st_size}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/corpus/src")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=("auto", "torch", "mlx"),
        help="Default follows the converter. Use torch for a CPU baseline.",
    )
    parser.add_argument("--splats", type=int, default=500)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument(
        "--single-pass", action="store_true", help="fit with the fast preset"
    )
    args = parser.parse_args()
    if args.single_pass and args.updates:
        parser.error("--single-pass uses no iterative updates")
    sources = sorted(args.source.glob("*.png"))
    if not sources:
        parser.error("No PNG files in the source directory")
    rows = []
    for src in sources:
        row = benchmark(src, args)
        rows.append(row)
        print(src.stem, row["splats"], row["backend"], row["updates"], flush=True)
    summary = {}
    for fmt in rows[0]["exports"]:
        summary[fmt] = {
            key: median(row["exports"][fmt][key] for row in rows)
            for key in rows[0]["exports"][fmt]
        }
    (args.output / "results.json").write_text(
        json.dumps({"medians": summary, "rows": rows}, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
