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
        stages=[args.updates],
        optimizer_backend=args.backend,
        seed=0,
    )
    if args.updates and converter.optimizer_backend != args.backend:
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
    row = {
        "image": source.stem,
        "splats": len(scene.splats),
        "backend": meta["config"]["optimizer_backend"],
        "updates": sum(s["iterations"] for s in meta["stages"]),
        "internal_ssim_srgb": meta["internal_metrics"]["ssim_srgb"],
        "fit_with_diagnostics_and_svg_s": fit_seconds,
        "exports": {},
    }
    jobs = [(fmt, path, {}) for fmt, path in output_files(run).items()]
    jobs.append(("css", run / "compact.html", {"css_compact": True}))
    for target in ("powerpoint", "eurooffice"):
        jobs.append(("pptx", run / (target + ".pptx"), {"target": target}))
    for fmt, path, options in jobs:
        label = options.get("target") or ("css_compact" if options else fmt)
        start = perf_counter()
        scene.export(path, fmt, **options)
        elapsed = perf_counter() - start
        verify(fmt, path, len(scene.splats))
        entry = {"bytes": path.stat().st_size, "export_s": elapsed}
        if fmt == "css":
            entry["gzip_bytes"] = len(gzip.compress(path.read_bytes(), mtime=0))
        row["exports"][label] = entry
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "docs/corpus/src")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("torch", "mlx"), default="torch")
    parser.add_argument("--splats", type=int, default=500)
    parser.add_argument("--updates", type=int, default=0)
    args = parser.parse_args()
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
