"""Contracts for the shared exporter, CSS options, PPTX targets and fitting budgets."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from splatthis import (
    FittedScene,
    GaussianSplat,
    RawSplat,
    SplatConverter,
    generate_css_splat_html,
    load_population,
)
from splatthis.budget import FitBudget
from splatthis.cli import main
from splatthis.scene import output_files

SOURCE = Path(__file__).parent / "assets/source.png"


def example():
    return GaussianSplat.from_raw_splat(
        RawSplat(
            x=25,
            y=20,
            sx=8,
            sy=2,
            theta=0.4,
            r=0.1,
            g=0.3,
            b=0.5,
            a=1.0,
            importance=0.4,
        )
    )


def test_compact_css_reuses_masks_and_resizes_without_runtime():
    shapes = [example() for _ in range(32)]
    base = generate_css_splat_html(shapes, 100, 80)
    compact = generate_css_splat_html(
        shapes, 100, 80, compact=True, responsive=True, animate=True
    )
    # Both modes share identical masks now. Independent ceilings also catch
    # a regression that increases the size of both outputs together.
    assert len(compact) < 5100
    assert len(compact) < len(base) < 6400
    assert base.count("mask-image:radial-gradient(") == 1
    assert "color(srgb-linear" in base and "color(srgb-linear" not in compact
    assert compact.count('class="splat m0"') == len(shapes)
    assert compact.count("mask-image:radial-gradient(closest-side,") == 1
    assert "aspect-ratio:100/80" in compact and "left:25%;top:25%;" in compact
    assert "width=device-width" in compact
    assert "@media (prefers-reduced-motion:no-preference)" in compact
    assert "@keyframes reveal" in compact and "backwards" in compact
    assert all(
        v not in compact
        for v in ("<script", "<canvas", "<svg", "<img", "data:image", "url(")
    )
    assert "aspect-ratio" not in base and "animation:" not in base
    with pytest.raises(ValueError, match="email-safe"):
        generate_css_splat_html(shapes, 100, 80, email_safe=True, responsive=True)


@pytest.mark.parametrize(
    "flag,marker",
    [
        ("--css-compact", 'class="splat m0"'),
        ("--css-responsive", "aspect-ratio:"),
        ("--css-animate", "@keyframes reveal"),
    ],
)
def test_css_options_independent(tmp_path, flag, marker):
    dest = tmp_path / "test.html"
    assert (
        main(
            [
                str(SOURCE),
                flag,
                "--preset",
                "instant",
                "--splats",
                "8",
                "--max-edge",
                "32",
                "-o",
                str(dest),
            ]
        )
        == 0
    )
    assert marker in dest.read_text()


def test_fit_once_reexport_from_json_and_run(tmp_path, monkeypatch):
    folder = tmp_path / "art"
    run = tmp_path / "run"
    assert (
        main(
            [
                str(SOURCE),
                "--preset",
                "instant",
                "--splats",
                "24",
                "--max-edge",
                "48",
                "--format",
                "all",
                "-o",
                str(folder),
                "--save-json",
                "--artifacts-dir",
                str(run),
                "--embed-population",
                "--css-compact",
                "--target",
                "eurooffice",
            ]
        )
        == 0
    )
    files = output_files(folder)
    assert len(set(files.values())) == 6 and all(
        p.stat().st_size > 0 for p in files.values()
    )
    for fmt in ("svg", "pptx", "epub"):
        assert len(load_population(str(files[fmt]))) == 24
    assert b"<script" in files["canvas"].read_bytes()
    assert b"<script" not in files["css"].read_bytes()

    def no_fit(*args, **kwargs):
        pytest.fail("Re-export must not run a fit")

    monkeypatch.setattr(SplatConverter, "convert", no_fit)
    for i, source in enumerate([folder / "artwork.json", run]):
        scene = FittedScene.load(source)
        assert scene.compositing_space == "srgb"
        assert len(scene.splats) == 24
        out = tmp_path / f"again{i}.html"
        assert main([str(source), "--css-compact", "-o", str(out)]) == 0
        assert out.read_bytes() == files["css"].read_bytes()
    assert main([str(run), "--format", "all", "-o", str(tmp_path / "all")]) == 0
    assert all(p.exists() for p in output_files(tmp_path / "all").values())
    assert main([str(folder / "artwork.json"), "--stages", "1"]) == 1
    with pytest.raises(ValueError, match="canvas metadata"):
        FittedScene.load(run / "final.raw.json")


def test_pptx_gradient_profiles(tmp_path):
    scene = FittedScene([example()], 364, 384, np.zeros(3))

    def read(target):
        path = tmp_path / (target + ".pptx")
        scene.export(path, "pptx", target=target, embed_population=True)
        with ZipFile(path) as deck:
            slide = ET.fromstring(deck.read("ppt/slides/slide1.xml"))
            size = ET.fromstring(deck.read("ppt/presentation.xml")).find("{*}sldSz")
            assert not slide.findall(".//{*}pic")
            assert int(size.get("cx")) == int(
                slide.find(".//{*}grpSpPr/{*}xfrm/{*}ext").get("cx")
            )
            prop = slide.findall(".//{*}spPr")[-1]
            assert prop.find("{*}prstGeom").get("prst") == "ellipse"
            alpha = [int(s.get("val")) for s in prop.findall(".//{*}alpha")]
            assert len(alpha) == 8
            offset = int(prop.find("{*}xfrm/{*}off").get("x"))
        assert len(load_population(str(path))) == 1
        return int(size.get("cx")), alpha, offset

    original, pp, eo = [read(t) for t in ("standard", "powerpoint", "eurooffice")]
    assert original[0] == pp[0] == 364 * 9525
    assert pp[1][0] == 63212 and pp[1][0] > original[1][0]
    assert pp[2] == round(original[2] + 4762.5)
    assert eo[0] == 3 * pp[0] and eo[1] != pp[1]
    assert eo[2] == pp[2] * 3


def test_budget_uses_recent_step_cost_and_reserves_export_time(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("splatthis.budget.time.perf_counter", lambda: now[0])
    budget = FitBudget(1.0, 0.0, "pptx", False, True)
    now[0] = 0.2
    assert not budget.stop_placement(50)
    now[0] = 0.5
    assert budget.stop_placement(1500)
    assert budget.begin_stage(1500)
    now[0] = 0.55
    assert not budget.stop_refinement()
    now[0] = 0.77
    assert budget.stop_refinement()
    assert budget.placement_limited and budget.refinement_limited


@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf"])
def test_invalid_budgets_are_rejected_before_writing(tmp_path, seconds):
    output = tmp_path / "out.svg"
    assert (
        main(
            [
                str(SOURCE),
                "--seconds",
                seconds,
                "--optimizer-backend",
                "torch",
                "-o",
                str(output),
            ]
        )
        == 1
    )
    assert not output.exists()


def test_exhausted_budget_still_writes_valid_output(tmp_path):
    assert (
        main(
            [
                str(SOURCE),
                "--seconds",
                "0.000001",
                "--max-edge",
                "40",
                "--optimizer-backend",
                "torch",
                "--target",
                "powerpoint",
                "-o",
                str(tmp_path / "out.pptx"),
                "--artifacts-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["updates"] == 0 and manifest["final_splat_count"] == 1
    assert manifest["config"]["optimizer_backend"] == "none"
    assert (
        manifest["budget"]["placement_limited"]
        and manifest["budget"]["refinement_limited"]
    )
    with ZipFile(tmp_path / "out.pptx") as z:
        assert z.testzip() is None


def test_torch_stops_mid_stage(tmp_path, monkeypatch):
    checks = iter([False, False, True])

    def stop(self):
        self.refinement_limited = next(checks)
        return self.refinement_limited

    monkeypatch.setattr(FitBudget, "stop_refinement", stop)
    converter = SplatConverter(
        initializer="learned",
        max_splats=8,
        stages=[10, 10],
        target_size=(32, 32),
        optimizer_backend="torch",
    )
    converter.convert(
        str(SOURCE), str(tmp_path / "out.svg"), artifacts_dir=str(tmp_path), seconds=30
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["updates"] == 1 and len(manifest["stages"]) == 1
    assert manifest["budget"]["refinement_limited"]


def test_auto_backend_and_manual_overrides(monkeypatch):
    import splatthis.mlx_runtime as runtime

    for available, expected in [(False, "torch"), (True, "mlx")]:
        monkeypatch.setattr(runtime, "is_mlx_available", lambda: available)
        assert SplatConverter(optimizer_backend="auto").optimizer_backend == expected
        assert SplatConverter(optimizer_backend="torch").optimizer_backend == "torch"


@pytest.mark.parametrize(
    "args",
    [
        ["--target", "powerpoint", "--format", "css"],
        ["--css-compact", "--format", "eml"],
        ["--format", "all", "--capture", "capture.png"],
    ],
)
def test_reject_incompatible_options(tmp_path, args):
    assert main([str(SOURCE), *args, "-o", str(tmp_path / "unused")]) == 1
    assert not (tmp_path / "unused").exists()
