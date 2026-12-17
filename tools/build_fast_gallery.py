#!/usr/bin/env python3
"""Build and validate the SplatThis fast-mode comparison on GitHub Pages.

--emit measures and writes all populations. Ordinary builds read the saved
measurements and regenerate HTML only. --check is read-only and needs no GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
GALLERY = ROOT / "docs" / "corpus"
TEMPLATE = Path(__file__).with_name("fast_gallery.html")
MODELS = ROOT / "src" / "splatthis" / "data"
COUNTS = (500, 2000)
FORMATS = {
    "css": ("css", ".html", {"css_compact": True, "css_responsive": True}),
    "svg": ("svg", ".svg", {}),
    "powerpoint": ("pptx", ".pptx", {"target": "powerpoint"}),
    "eurooffice": ("pptx", "-eurooffice.pptx", {"target": "eurooffice"}),
    "epub": ("epub", ".epub", {}),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(name: str, count: int) -> dict[str, str]:
    base = f"{count}/{name}"
    return {
        "preview": base + ".png",
        **{key: base + suffix for key, (_, suffix, _) in FORMATS.items()},
    }


def sources() -> dict[str, str]:
    metadata = json.loads((MODELS / "ellipse.json").read_text())
    splits = {name: key for key in ("train", "held_out") for name in metadata[key]}
    if (
        len(splits) != 21
        or set(splits) != {p.stem for p in (GALLERY / "src").glob("*.png")}
        or len(metadata["train"]) != 13
        or len(metadata["held_out"]) != 8
    ):
        raise ValueError("Gallery source set differs from the 21-image model split")
    return dict(sorted(splits.items()))


def model_hashes():
    return {name: sha(MODELS / name) for name in ("placement.f16", "refine.f16")}


def measure(source: Path, count: int, dest: Path, scratch: Path) -> dict:
    from splatthis import FittedScene, SplatConverter

    paths = assets(source.stem, count)
    run = scratch / str(count) / source.stem
    run.mkdir(parents=True)
    converter = SplatConverter(max_splats=count, single_pass=True, seed=0)
    converter.convert(
        str(source),
        str(run / "fit.svg"),
        verbose=False,
        artifacts_dir=str(run),
        preview_png_path=str(dest / paths["preview"]),
    )
    meta = json.loads((run / "run_manifest.json").read_text())
    scene = FittedScene.load(run)
    passes = meta["refinement"]
    if (
        len(scene.splats) != count
        or passes["passes"] != 1
        or passes["backend"] != "numpy-cpu"
        or meta["updates"] != 0
        or meta["config"]["fit_size"] != [scene.width, scene.height]
    ):
        raise ValueError(f"{run} did not complete as a full-size fast fit")
    quality = meta["export_quality"]["metrics"]
    row = {
        "count": count,
        "size": [scene.width, scene.height],
        "placement_s": meta["initialization_sec"],
        "correction_s": passes["elapsed_sec"],
        "ssim": quality["ssim_srgb"],
        "psnr": quality["psnr_srgb"],
        "population_sha256": sha(run / "final.raw.json"),
        "files": {},
    }
    for key, relative in paths.items():
        path = dest / relative
        entry = {}
        if key != "preview":
            fmt, _, options = FORMATS[key]
            start = perf_counter()
            scene.export(path, fmt, **options)
            entry["export_s"] = perf_counter() - start
        row["files"][key] = dict(entry, bytes=path.stat().st_size, sha256=sha(path))
    return row


def emit(dest: Path, scratch: Path) -> None:
    from importlib.resources import files

    from splatthis import __version__

    hashes = model_hashes()
    for name, digest in hashes.items():
        if (
            hashlib.sha256(
                files("splatthis").joinpath("data", name).read_bytes()
            ).hexdigest()
            != digest
        ):
            raise ValueError(f"Installed weights differ for {name}")
    manifest = {
        "version": __version__,
        "preset": "fast",
        "seed": 0,
        "backend": "numpy-cpu",
        "machine": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "weights": hashes,
        "images": {},
    }
    for count in COUNTS:
        (dest / str(count)).mkdir(parents=True, exist_ok=True)
    for i, (name, split) in enumerate(sources().items()):
        path = GALLERY / "src" / f"{name}.png"
        record = {"source_sha256": sha(path), "split": split, "fits": {}}
        for count in COUNTS[:: (-1 if i % 2 else 1)]:
            row = measure(path, count, dest, scratch)
            record["fits"][str(count)] = row
            print(
                name,
                count,
                round(row["ssim"], 4),
                round(row["placement_s"] + row["correction_s"], 3),
                flush=True,
            )
        manifest["images"][name] = record
        (dest / "measurements.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def verify_files(folder: Path, name: str, count: int, row: dict) -> None:
    from PIL import Image

    paths = assets(name, count)
    if row["count"] != count or set(row["files"]) != set(paths):
        raise ValueError(f"{name} has an incomplete {count}-shape fit")
    if not (-1 <= row["ssim"] <= 1 and math.isfinite(row["psnr"])):
        raise ValueError(f"Invalid quality score for {name}")
    durations = [row["placement_s"], row["correction_s"]]
    for key, relative in paths.items():
        path = folder / relative
        entry = row["files"][key]
        if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError(f"Artifact differs from measurements: {path}")
        if key != "preview":
            durations.append(entry["export_s"])
    if not all(math.isfinite(value) and value > 0 for value in durations):
        raise ValueError(f"Invalid timing for {name}")
    with (
        Image.open(GALLERY / "src" / f"{name}.png") as source,
        Image.open(folder / paths["preview"]) as preview,
    ):
        if source.size != preview.size or list(source.size) != row["size"]:
            raise ValueError(f"Invalid canvas for {name}")
        preview.verify()
    css = (folder / paths["css"]).read_bytes().lower()
    if css.count(b'<i class="splat ') != count or any(
        tag in css
        for tag in (b"<img", b"<script", b"<canvas", b"<svg", b"data:image", b"url(")
    ):
        raise ValueError(f"Invalid CSS-only output for {name}")
    svg = (folder / paths["svg"]).read_bytes()
    xml = ET.fromstring(svg)
    if (
        len(xml.findall(".//{*}ellipse")) != count
        or xml.findall(".//{*}image")
        or xml.findall(".//{*}script")
    ):
        raise ValueError(f"Invalid SVG output for {name}")
    with ZipFile(folder / paths["epub"]) as z:
        if (
            z.testzip() is not None
            or z.namelist()[0] != "mimetype"
            or z.read("mimetype") != b"application/epub+zip"
            or z.read("EPUB/images/artwork.svg") != svg
        ):
            raise ValueError(f"EPUB artwork differs from SVG for {name}")
    slides = []
    for label in ("powerpoint", "eurooffice"):
        with ZipFile(folder / paths[label]) as z:
            slide = z.read("ppt/slides/slide1.xml")
            slides.append(slide)
            xml = ET.fromstring(slide)
            if (
                z.testzip() is not None
                or len(xml.findall('.//{*}prstGeom[@prst="ellipse"]')) != count
                or len(xml.findall(".//{*}gradFill")) != count
                or xml.findall(".//{*}pic")
                or any(p.startswith("ppt/media/") for p in z.namelist())
            ):
                raise ValueError(f"Invalid editable ellipses for {name} in {label}")
    if slides[0] == slides[1]:
        raise ValueError(f"Identical PowerPoint and EuroOffice slide XML for {name}")


def validate(folder: Path) -> dict:
    manifest = json.loads((folder / "measurements.json").read_text())
    split = sources()
    if (
        set(split) != set(manifest["images"])
        or manifest["weights"] != model_hashes()
        or manifest["backend"] != "numpy-cpu"
        or manifest["preset"] != "fast"
    ):
        raise ValueError("Gallery images, model weights or preset differ from the run")
    for name, item in manifest["images"].items():
        if (
            item["source_sha256"] != sha(GALLERY / "src" / f"{name}.png")
            or item["split"] != split[name]
            or set(item["fits"]) != set(map(str, COUNTS))
        ):
            raise ValueError(f"Invalid source or budgets for {name}")
        for count in COUNTS:
            verify_files(folder, name, count, item["fits"][str(count)])
    return manifest


def render(manifest: dict) -> str:
    # Inline the compact display data so the gallery also works over file://.
    images = []
    for name, item in manifest["images"].items():
        fits = {}
        for count in COUNTS:
            row = item["fits"][str(count)]
            fits[count] = {
                "ssim": row["ssim"],
                "psnr": row["psnr"],
                "time": row["placement_s"] + row["correction_s"],
                "exports": {
                    key: [
                        relative,
                        row["files"][key]["bytes"],
                        row["files"][key].get("export_s"),
                    ]
                    for key, relative in assets(name, count).items()
                },
            }
        images.append(
            dict(
                id=name,
                size=item["fits"]["500"]["size"],
                split=item["split"],
                fits=fits,
            )
        )
    data = json.dumps(images, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return (
        TEMPLATE.read_text(encoding="utf-8")
        .replace("__GALLERY_DATA__", data)
        .replace("__VERSION__", escape(manifest["version"]))
        .replace("__MACHINE__", escape(manifest["machine"]))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--emit",
        action="store_true",
        help="Recompute all 42 fits and export the five formats",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify all files, measurements and the generated page",
    )
    args = parser.parse_args()
    folder = GALLERY / "fast"
    index = GALLERY / "index.html"
    if args.emit:
        scratch = ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as area:
            dest = Path(area) / "fast"
            emit(dest, Path(area) / "fits")
            manifest = validate(dest)
            page = render(manifest)
            shutil.copytree(dest, folder, dirs_exist_ok=True)
    else:
        page = render(validate(folder))
    if args.check:
        if page != index.read_text(encoding="utf-8"):
            parser.error("Stale gallery. Run python tools/build_fast_gallery.py")
    else:
        index.write_text(page, encoding="utf-8")
    print("Verified 21 sources, 42 fits and 210 exports.")


if __name__ == "__main__":
    main()
