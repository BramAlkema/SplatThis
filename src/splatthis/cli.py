"""Command-line interface for SplatThis's direct output formats."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

from . import hardware
from ._version import __version__
from .converter import PNG2SVGConverter
from .pptx_export import PPTX_TARGETS
from .scene import OUTPUT_SUFFIXES, FittedScene, output_files

PRESETS = {
    "instant": (500, [0]),
    "fast": (500, [0]),
    "balanced": (2000, [20]),
    "quality": (4000, [500]),
}
TIMED_FAST_PASSES = 64


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _parse_stages(value: str) -> List[int]:
    try:
        stages = [int(part) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if stages != [0] and (not stages or any(stage <= 0 for stage in stages)):
        raise argparse.ArgumentTypeError(
            "use 0 alone or positive integers such as 200,150,100"
        )
    return stages


def _target_size(path: Path, max_edge: Optional[int]) -> Optional[Tuple[int, int]]:
    if max_edge is None:
        return None
    with Image.open(path) as image:
        width, height = image.size
    if max(width, height) <= max_edge:
        return None
    scale = max_edge / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splatthis",
        description=(
            "Fit 2D Gaussian splats to an image and export SVG, EPUB, PPTX, "
            "Canvas, CSS, or CSS-in-EML."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument(
        "input", type=Path, help="PNG, JPEG, saved scene JSON or run directory"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output artifact path (.svgz writes gzip-compressed SVG)",
    )
    parser.add_argument(
        "--format",
        choices=[*OUTPUT_SUFFIXES, "all"],
        help="artifact format (default: svg). With all, -o names a directory",
    )
    parser.add_argument(
        "--target",
        choices=PPTX_TARGETS,
        help="PPTX gradient calibration (implies --format pptx)",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="use compact masks in SVG, EPUB and CSS (small shading differences possible)",
    )
    parser.add_argument(
        "--svg-compact",
        action="store_true",
        help="share approximate opacity masks in SVG and EPUB",
    )
    parser.add_argument(
        "--css-compact",
        action="store_true",
        help="share CSS masks and quantize colours to 8 bits",
    )
    parser.add_argument(
        "--css-responsive",
        action="store_true",
        help="fit CSS artwork to its container width",
    )
    parser.add_argument(
        "--css-animate",
        action="store_true",
        help="reveal CSS splats once unless reduced motion is enabled",
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        help="fast uses learned corrections, instant does placement only, balanced and quality use iterative optimization",
    )
    parser.add_argument(
        "--passes",
        type=_positive_int,
        help=f"learned correction passes (implies fast, default 1 or up to {TIMED_FAST_PASSES} with --preset fast --seconds)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        help="soft conversion budget for learned or residual placement, including export",
    )
    parser.add_argument(
        "--splats", type=_positive_int, help="shape cap (default 2000, or preset value)"
    )
    parser.add_argument(
        "--initializer",
        choices=("classic", "residual", "learned"),
        help="Starting shapes. Residual and learned fit up to --splats before updates.",
    )
    parser.add_argument(
        "--stages",
        type=_parse_stages,
        help="Updates per stage. Use 0 with learned or residual for placement only.",
    )
    parser.add_argument("--max-edge", type=_positive_int)
    parser.add_argument(
        "--profile",
        choices=["fast", "balanced", "max-fidelity"],
    )
    parser.add_argument(
        "--device",
        help="Torch device (cpu, cuda or mps). Use cpu to disable automatic MLX selection.",
    )
    parser.add_argument(
        "--optimizer-backend",
        choices=["auto", "torch", "mlx"],
        help="M5 uses MLX automatically when available. With fast, an explicit backend selects iterative updates unless --passes is set.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument(
        "--save-json",
        action="store_true",
        help="save a reusable scene alongside the output",
    )
    parser.add_argument("--preview", type=Path, help="optional PNG preview path")
    parser.add_argument(
        "--capture",
        type=Path,
        help="capture SVG/CSS/Canvas with Chromium or PPTX with PowerPoint OSA",
    )
    parser.add_argument(
        "--capture-browser",
        type=Path,
        help="Chrome/Chromium executable for --capture",
    )
    parser.add_argument(
        "--embed-population",
        action="store_true",
        help="embed a recoverable population in SVG/EPUB/PPTX and any preview PNG",
    )
    parser.add_argument(
        "--embed-population-in-pixels",
        action="store_true",
        help="also hide the population in preview PNG low bits; requires steg extra",
    )
    parser.add_argument(
        "--epub-hover-probe",
        action="store_true",
        help="add a scriptless whole-artwork hover/touch motion probe to EPUB",
    )
    parser.add_argument(
        "--email-subject",
        default="Gaussian splats, drawn by your mail client",
        help="subject for --format eml",
    )
    parser.add_argument(
        "--email-from", default="splatthis@localhost", help="sender for EML output"
    )
    parser.add_argument(
        "--email-to", default="you@example.com", help="recipient for EML output"
    )
    parser.add_argument(
        "--email-splats",
        type=_positive_int,
        default=285,
        help="maximum CSS splats in EML output (default: 285)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def _fit(args, output, options):
    preset = args.preset
    if preset is None:
        if args.passes is not None:
            preset = "fast"
        elif args.seconds is not None:
            preset = "quality"
    if preset:
        limit, steps = PRESETS[preset]
        initializer = args.initializer or "learned"
        if args.preset == "quality" and args.seconds is None and args.stages is None:
            args.seconds = 20.0
    else:
        limit, steps = 2000, [200, 150, 100, 50]
        initializer = args.initializer or "classic"
    # An explicit backend retains the former fast schedule unless the caller
    # asks for learned passes. Explicit --stages 0 still means placement only.
    learned_passes = (
        preset == "fast"
        and initializer == "learned"
        and args.stages is None
        and (args.optimizer_backend is None or args.passes is not None)
        and args.device in (None, "cpu")
    )
    if args.passes is not None and not learned_passes:
        raise ValueError(
            "--passes requires fast learned placement without --stages or a non-CPU Torch device"
        )
    if preset == "fast" and not learned_passes:
        steps = [20]
    passes = None
    if learned_passes:
        passes = args.passes or (TIMED_FAST_PASSES if args.seconds is not None else 1)
    backend = args.optimizer_backend
    if (
        preset
        and backend is None
        and args.device is None
        and (args.stages or steps) != [0]
        and hardware.apple_chip()
    ):
        backend = "auto"
    target_size = _target_size(args.input, args.max_edge)
    converter = PNG2SVGConverter(
        max_splats=args.splats or limit,
        initializer=initializer,
        refinement_passes=passes,
        stages=args.stages or steps,
        target_size=target_size,
        quality_profile=args.profile or "max-fidelity",
        device=args.device,
        optimizer_backend=backend,
        seed=args.seed or 0,
        blend_mode="alpha-over",
    )
    converter.convert(
        str(args.input),
        str(output),
        save_json=args.save_json,
        seed=args.seed or 0,
        seconds=args.seconds,
        artifacts_dir=str(args.artifacts_dir) if args.artifacts_dir else None,
        preview_png_path=str(args.preview) if args.preview else None,
        embed_population_in_pixels=args.embed_population_in_pixels,
        verbose=args.verbose,
        **options,
    )
    return target_size


def _reexport(args, output, options):
    if (
        any(
            v is not None
            for v in (
                args.splats,
                args.passes,
                args.stages,
                args.initializer,
                args.profile,
                args.preset,
                args.max_edge,
                args.artifacts_dir,
                args.seconds,
                args.optimizer_backend,
                args.seed,
                args.device,
            )
        )
        or args.save_json
    ):
        raise ValueError(
            "A saved fit already contains the shapes. Remove fitting options to re-export it."
        )
    scene = FittedScene.load(args.input)
    scene.export(output, **options)
    if args.preview:
        from .io import render_splats_preview_png

        render_splats_preview_png(
            scene.splats,
            scene.width,
            scene.height,
            str(args.preview),
            background_linear_rgb=scene.background_linear_rgb,
            compositing_space=scene.compositing_space,
            embed_splats=scene.splats if args.embed_population else None,
            embed_in_pixels=args.embed_population_in_pixels,
        )
    return scene.width, scene.height


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )
    if not args.input.is_file() and not args.input.is_dir():
        print(f"error: input not found: {args.input}", file=sys.stderr)
        return 2
    css = args.css_compact or args.css_responsive or args.css_animate
    if args.format is None:
        args.format = "pptx" if args.target else ("css" if css else "svg")
    args.target = args.target or "standard"
    suffix = ".exports" if args.format == "all" else OUTPUT_SUFFIXES[args.format]
    output = args.output or args.input.with_suffix(suffix)
    try:
        if args.compact:
            if args.format not in {"all", "svg", "epub", "css"}:
                raise ValueError("--compact applies to SVG, EPUB, CSS or all formats")
            args.svg_compact |= args.format in {"svg", "epub", "all"}
            args.css_compact |= args.format in {"css", "all"}
        if args.format == "all" and output.exists() and not output.is_dir():
            raise ValueError("--format all needs a directory for -o")
        if args.capture and args.format not in {"svg", "css", "canvas", "pptx"}:
            raise ValueError("--capture supports --format svg, pptx, css, or canvas")
        if args.capture and args.format == "pptx" and args.capture_browser:
            raise ValueError("--capture-browser does not apply to PPTX capture")
        if args.embed_population_in_pixels and not (
            args.preview and args.embed_population
        ):
            raise ValueError(
                "--embed-population-in-pixels requires --embed-population and --preview"
            )
        if (
            args.embed_population
            and args.format not in {"svg", "epub", "pptx", "all"}
            and not args.preview
        ):
            raise ValueError("population embedding for this format requires --preview")
        saved = args.input.is_dir() or args.input.suffix.lower() == ".json"
        destinations = (
            list(output_files(output).values()) if args.format == "all" else [output]
        )
        if args.save_json:
            destinations.append(
                output / "artwork.json"
                if args.format == "all"
                else output.with_suffix(".json")
            )
        destinations.extend(p for p in (args.preview, args.capture) if p is not None)
        sources = (
            [args.input / "final.raw.json", args.input / "run_manifest.json"]
            if args.input.is_dir()
            else [args.input]
        )
        paths = {p.resolve() for p in destinations}
        if len(paths) != len(destinations) or any(
            p.resolve() in paths for p in sources
        ):
            raise ValueError("Choose distinct input, output, preview and capture paths")
        options = dict(
            output_format=args.format,
            target=args.target,
            svg_compact=args.svg_compact,
            css_compact=args.css_compact,
            css_responsive=args.css_responsive,
            css_animate=args.css_animate,
            email_subject=args.email_subject,
            email_sender=args.email_from,
            email_recipient=args.email_to,
            email_max_splats=args.email_splats,
            epub_hover_probe=args.epub_hover_probe,
            embed_population=args.embed_population,
        )
        target_size = (_reexport if saved else _fit)(args, output, options)
        if args.capture:
            if args.format == "pptx":
                from .powerpoint_osa import capture_pptx_with_powerpoint

                capture_pptx_with_powerpoint(output, args.capture)
            else:
                if target_size is None:
                    with Image.open(args.input) as source:
                        width, height = source.size
                else:
                    width, height = target_size
                from .browser_capture import capture_artifact_to_png

                capture_artifact_to_png(
                    output,
                    args.capture,
                    artifact_format=args.format,
                    width=width,
                    height=height,
                    browser_executable=args.capture_browser,
                )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
