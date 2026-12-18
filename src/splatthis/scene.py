"""Portable fitted scenes and one-pass export to one or all formats."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .browser_export import generate_css_splat_html, generate_native_canvas_html
from .email_export import save_css_email
from .epub_export import save_epub_with_splats
from .io import generate_svg_content, save_splats_json
from .pptx_export import PPTX_TARGETS, save_pptx_with_splats
from .splat import RAW_SPLAT_SCHEMA_VERSION, GaussianSplat, RawSplat
from .storage import atomic_write_text, write_svg_text

OUTPUT_SUFFIXES = {
    "svg": ".svg",
    "epub": ".epub",
    "pptx": ".pptx",
    "canvas": ".html",
    "css": ".html",
    "eml": ".eml",
}


def output_files(folder: Path) -> dict[str, Path]:
    """Distinct names for the two HTML renderers."""
    return {
        fmt: folder / (("artwork-" + fmt if ext == ".html" else "artwork") + ext)
        for fmt, ext in OUTPUT_SUFFIXES.items()
    }


def validate_export(
    fmt: str,
    target: str,
    css: bool,
    hover: bool,
    svg_compact: bool = False,
    output_path: str | Path | None = None,
) -> None:
    if fmt not in (*OUTPUT_SUFFIXES, "all"):
        raise ValueError(f"Unknown format: {fmt}")
    if target not in PPTX_TARGETS:
        raise ValueError(f"Unknown PPTX target: {target}")
    if target != "standard" and fmt not in ("all", "pptx"):
        raise ValueError("A PPTX target requires PPTX output or all formats")
    if css and fmt not in ("all", "css"):
        raise ValueError("CSS options require CSS output or all formats")
    if svg_compact and fmt not in ("all", "epub", "svg"):
        raise ValueError("Compact SVG requires SVG, EPUB or all formats")
    if (
        output_path
        and Path(output_path).suffix.lower() == ".svgz"
        and fmt not in ("svg", "all")
    ):
        raise ValueError("A .svgz filename requires SVG output")
    if hover and fmt not in ("all", "epub"):
        raise ValueError("epub_hover_probe requires EPUB output")


@dataclass
class FittedScene:
    """A fitted population with its original canvas and background."""

    splats: list[GaussianSplat]
    width: int
    height: int
    background_linear_rgb: np.ndarray
    k_sigma: float = 2.5
    compositing_space: str = "linear"

    def __post_init__(self):
        if not all(type(v) is int and v > 0 for v in (self.width, self.height)):
            raise ValueError("Scene dimensions must be positive integers")
        bg = np.asarray(self.background_linear_rgb, dtype=np.float32)
        if bg.shape != (3,) or not np.isfinite(bg).all() or np.any((bg < 0) | (bg > 1)):
            raise ValueError("Expected three finite linear RGB values in [0,1]")
        self.background_linear_rgb = bg
        if not math.isfinite(self.k_sigma) or self.k_sigma <= 0:
            raise ValueError("Expected positive k_sigma")
        if self.compositing_space not in ("linear", "srgb"):
            raise ValueError("Invalid compositing space")

    @classmethod
    def load(cls, path: str | Path) -> FittedScene:
        """Read a saved scene or an artifacts directory from an earlier fit."""
        src = Path(path)
        if src.is_dir():
            manifest = json.loads(
                (src / "run_manifest.json").read_text(encoding="utf-8")
            )
            config = manifest["config"]
            raw = src / "final.raw.json"
        else:
            raw = src
        data = json.loads(raw.read_text(encoding="utf-8"))
        if data.get("schema") != RAW_SPLAT_SCHEMA_VERSION or not isinstance(
            data.get("splats"), list
        ):
            raise ValueError("Expected a SplatThis raw population")
        if data.get("num_splats") != len(data["splats"]):
            raise ValueError("Incorrect population count")
        if src.is_dir():
            if manifest["final_splat_count"] != data["num_splats"]:
                raise ValueError("Run manifest and population counts disagree")
        else:
            if "scene" not in data:
                raise ValueError(
                    "Missing canvas metadata. Supply the original artifacts directory instead."
                )
            config = data["scene"]
        w, h = config["resolved_target_size"]
        splats = [
            GaussianSplat.from_raw_splat(RawSplat.from_dict(s)) for s in data["splats"]
        ]
        return cls(
            splats,
            w,
            h,
            config["background_linear_rgb"],
            config["k_sigma"],
            config.get("compositing_space", "linear"),
        )

    def save(self, path: str | Path) -> None:
        save_splats_json(
            self.splats,
            str(path),
            scene={
                "resolved_target_size": [self.width, self.height],
                "background_linear_rgb": self.background_linear_rgb.tolist(),
                "k_sigma": self.k_sigma,
                "compositing_space": self.compositing_space,
            },
        )

    def export(
        self,
        output_path: str | Path,
        output_format: str,
        *,
        target: str = "standard",
        svg_compact: bool = False,
        css_compact: bool = False,
        css_responsive: bool = False,
        css_animate: bool = False,
        email_subject: str = "Gaussian splats, drawn by your mail client",
        email_sender: str = "splatthis@localhost",
        email_recipient: str = "you@example.com",
        email_max_splats: int = 285,
        epub_hover_probe: bool = False,
        embed_population: bool = False,
    ) -> str:
        """Write one artifact or six files in a directory with format 'all'."""
        validate_export(
            output_format,
            target,
            css_compact or css_responsive or css_animate,
            epub_hover_probe,
            svg_compact,
            output_path,
        )
        paths = (
            output_files(Path(output_path))
            if output_format == "all"
            else {output_format: Path(output_path)}
        )
        args = (self.splats, self.width, self.height)
        bg = self.background_linear_rgb
        for fmt, path in paths.items():
            if fmt == "pptx":
                save_pptx_with_splats(
                    *args,
                    str(path),
                    k_sigma=self.k_sigma,
                    background_linear_rgb=bg,
                    embed_population=embed_population,
                    target=target,
                )
            elif fmt == "epub":
                save_epub_with_splats(
                    *args,
                    str(path),
                    k_sigma=self.k_sigma,
                    background_linear_rgb=bg,
                    embed_population=embed_population,
                    hover_probe=epub_hover_probe,
                    svg_compact=svg_compact,
                )
            elif fmt == "eml":
                save_css_email(
                    *args,
                    str(path),
                    background_linear_rgb=bg,
                    subject=email_subject,
                    sender=email_sender,
                    recipient=email_recipient,
                    max_splats=email_max_splats,
                )
            else:
                if fmt == "svg":
                    content = generate_svg_content(
                        *args,
                        k_sigma=self.k_sigma,
                        background_linear_rgb=bg,
                        embed_population=embed_population,
                        svg_compact=svg_compact,
                    )
                elif fmt == "css":
                    content = generate_css_splat_html(
                        *args,
                        k_sigma=self.k_sigma,
                        background_linear_rgb=bg,
                        compact=css_compact,
                        responsive=css_responsive,
                        animate=css_animate,
                    )
                else:
                    content = generate_native_canvas_html(
                        *args, k_sigma=self.k_sigma, background_linear_rgb=bg
                    )
                if fmt == "svg":
                    write_svg_text(path, content)
                else:
                    atomic_write_text(path, content)
                if output_format != "all":
                    return content
        return str(output_path)
