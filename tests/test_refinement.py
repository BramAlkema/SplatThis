"""Contracts for repeated corrections, budgets and final SVG alignment."""

import gzip
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from splatthis import FittedScene, SplatConverter, fast, learned, load_population
from splatthis.budget import FitBudget
from splatthis.cli import TIMED_FAST_PASSES, main
from splatthis.io import generate_svg_content, load_png

SOURCE = Path(__file__).parent / "assets/source.png"


def test_explicit_mlx_passes_select_the_network_once(monkeypatch, tmp_path):
    observed = []

    def select(backend):
        observed.append(backend)
        return "mlx", learned.network

    monkeypatch.setattr(learned, "batched_predictor", select)
    dest = tmp_path / "drawing.svg"
    args = [
        str(SOURCE),
        "--passes",
        "2",
        "--optimizer-backend",
        "mlx",
        "--splats",
        "12",
        "-o",
        str(dest),
    ]
    assert main(args) == 0
    assert observed == ["mlx"]
    expected = tmp_path / "api.svg"
    conv = SplatConverter(
        max_splats=12, refinement_passes=2, optimizer_backend="mlx", seed=0
    )
    conv.convert(str(SOURCE), str(expected))
    assert conv.last_refinement["network_backend"] == "mlx"
    assert conv.last_refinement["passes"] == 2
    assert expected.read_bytes() == dest.read_bytes()


def test_repeated_passes_use_the_same_population_and_damped_steps(monkeypatch):
    image = load_png(SOURCE, (48, 36))
    bg = np.zeros(3, dtype=np.float32)
    initial = learned.initialize_splats(
        image, bg, 24, "learned", "srgb", model=fast.placement_model()
    )
    before = generate_svg_content(initial, 48, 36)
    steps = []
    update = fast._update

    def track(p, step, *args):
        steps.append(step.copy())
        return update(p, step, *args)

    monkeypatch.setattr(fast, "_update", track)
    monkeypatch.setattr(fast, "_proposal", lambda sol: 0.0)

    def predict(x, weights):
        return np.ones((len(x), 9), dtype=np.float32)

    result, times = fast.refine_passes(initial, image, bg, 10, predict=predict)
    assert len(steps) == len(times) == 10
    for i, factor in [(1, 1.0), (2, 0.8), (3, 0.5), (10, 1.45 / np.sqrt(10))]:
        np.testing.assert_allclose(steps[i - 1], steps[0] * factor, rtol=2e-7)
    assert generate_svg_content(initial, 48, 36) == before
    assert len(result) == len(initial) == 24
    for a, b in zip(initial, result, strict=True):
        x, y = a.to_raw_splat(), b.to_raw_splat()
        assert (x.source, x.score, x.layer, x.importance) == (
            y.source,
            y.score,
            y.layer,
            y.importance,
        )


def test_interrupted_second_pass_keeps_only_the_first():
    # Two tiles, cancellation on the second tile of pass two.
    image = load_png(SOURCE, (520, 20))
    bg = np.zeros(3, dtype=np.float32)
    shapes = learned.initialize_splats(image, bg, 20, "learned", "srgb")
    expected = fast.refine(shapes, image, bg)
    events = iter([False, False, False, True])
    calls = []
    actual, times = fast.refine_passes(
        shapes, image, bg, 4, stop=lambda: next(events), on_features=calls.append
    )
    assert len(times) == len(calls) == 1
    assert generate_svg_content(actual, 520, 20) == generate_svg_content(
        expected, 520, 20
    )
    assert fast.refine_passes([], image, bg, 3) == ([], [])


def test_budget_uses_recent_complete_passes_and_export_reserve(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("splatthis.budget.time.perf_counter", lambda: now[0])
    budget = FitBudget(1.0, 0.0, "svgz", False, True, fast=True, rescale=True)
    assert budget.begin_stage(2000)
    assert budget.reserve(2000) == pytest.approx(0.19)
    now[0] = 0.70
    assert not budget.stop_pass([0.3, 0.1, 0.05])
    now[0] = 0.71
    assert budget.stop_pass([0.3, 0.1, 0.05])
    assert budget.refinement_limited
    # In a tile sweep, only the time before export is checked.
    assert not budget.stop_pass()
    now[0] = 0.82
    assert budget.stop_pass()


@pytest.mark.parametrize(
    "args,cap",
    [
        (["--passes", "3"], 3),
        (["--preset", "fast", "--seconds", "60", "--passes", "2"], 2),
        (["--preset", "fast", "--seconds", "60"], TIMED_FAST_PASSES),
    ],
)
def test_pass_count_and_timing_in_cli_manifest(tmp_path, args, cap):
    dest = tmp_path / "drawing.svg"
    assert (
        main(
            [
                str(SOURCE),
                *args,
                "--splats",
                "16",
                "--max-edge",
                "48",
                "--device",
                "cpu",
                "--artifacts-dir",
                str(tmp_path),
                "-o",
                str(dest),
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["updates"] == 0 and manifest["stages"] == []
    assert not manifest["config"]["single_pass"]
    assert manifest["config"]["refinement_passes"] == cap
    ref = manifest["refinement"]
    assert ref["network_backend"] == "numpy"
    assert ref["passes"] == len(ref["pass_sec"]) == cap
    assert 0 < sum(ref["pass_sec"]) <= ref["elapsed_sec"]
    scene = FittedScene.load(tmp_path)
    assert len(scene.splats) == 16
    restored = tmp_path / "restored.svg"
    scene.export(restored, "svg")
    assert dest.read_bytes() == restored.read_bytes()
    assert (
        main([str(tmp_path), "--passes", "2", "-o", str(tmp_path / "invalid.svg")]) == 1
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--preset", "quality"],
        ["--initializer", "residual"],
        ["--stages", "0"],
        ["--device", "mps"],
    ],
)
def test_reject_incompatible_pass_options(tmp_path, args):
    dest = tmp_path / "invalid.svg"
    assert main([str(SOURCE), "--passes", "2", *args, "-o", str(dest)]) == 1
    assert not dest.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(refinement_passes=0),
        dict(refinement_passes=-1),
        dict(refinement_passes=True),
        dict(refinement_passes=2.5),
        dict(refinement_passes=2, single_pass=True),
        dict(refinement_passes=2, initializer="residual"),
        dict(refinement_passes=2, stages=[1]),
        dict(refinement_passes=2, compositing_space="linear"),
    ],
)
def test_api_rejects_incompatible_limits(kwargs):
    with pytest.raises(ValueError):
        SplatConverter(**kwargs)


@pytest.mark.parametrize("compact", [False, True])
def test_alignment_once_on_final_canvas_and_reexport(tmp_path, compact):
    conv = SplatConverter(
        refinement_passes=2, max_splats=12, device="cpu", target_size=(800, 120)
    )
    dest = tmp_path / "out.svgz"
    conv.convert(
        str(SOURCE),
        str(dest),
        svg_compact=compact,
        save_json=True,
        embed_population=True,
    )
    svg = gzip.decompress(dest.read_bytes())
    root = ET.fromstring(svg)
    assert root.get("viewBox") == "0 0 800 120"
    groups = root.findall("./{*}g")
    assert len(groups) == 1 and groups[0].get("transform") == "translate(.5 .5)"
    assert len(groups[0].findall("./{*}ellipse")) == 12
    assert root.find("./{*}defs") is not None
    bg = root.find("./{*}rect")
    assert bg.get("width") == "800" and bg.get("transform") is None
    scene = FittedScene.load(dest.with_suffix(".json"))
    for s, saved in zip(scene.splats, load_population(str(dest)), strict=True):
        np.testing.assert_allclose(s.mu, saved.mu)
    epub = tmp_path / "out.epub"
    scene.export(epub, "epub", svg_compact=compact, embed_population=True)
    with zipfile.ZipFile(epub) as z:
        [name] = [p for p in z.namelist() if p.endswith(".svg")]
        assert z.read(name) == svg
