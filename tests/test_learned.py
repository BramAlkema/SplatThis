import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
import torch

from splatthis import SplatConverter, load_population
from splatthis.cli import main
from splatthis.learned import _predict, initialize_splats
from splatthis.renderer import (
    GaussianRenderer,
    L1SSIMLoss,
    render_splats_numpy,
    splats_to_tensor,
)
from splatthis.splat import GaussianSplat, RawSplat


def test_pretrained_model_matches_reference():
    data = files("splatthis").joinpath("data")
    metadata = json.loads(data.joinpath("ellipse.json").read_text())
    weights = data.joinpath("ellipse.f32").read_bytes()
    assert hashlib.sha256(weights).hexdigest() == metadata["weights_sha256"]
    ramp = np.arange(81, dtype=np.float32) / 40 - 1
    np.testing.assert_allclose(_predict(ramp), metadata["test_ramp"], atol=2e-5)


@pytest.mark.parametrize("space", ["linear", "oklab"])
def test_cached_loss_and_gradients_across_stages(space):
    loss = L1SSIMLoss(color_space=space)
    rng = torch.Generator().manual_seed(7)
    targets = [torch.rand(9, 17, 3, generator=rng) for _ in range(2)]
    prepared = [loss.prepare_target(t) for t in targets]
    for _ in range(2):
        for target, objective in zip(targets, prepared):
            x = torch.rand(target.shape, generator=rng, requires_grad=True)
            actual, expected = objective(x), loss(x, target)
            assert torch.equal(actual, expected)
            assert torch.equal(
                torch.autograd.grad(actual, x)[0], torch.autograd.grad(expected, x)[0]
            )
    target = targets[0].requires_grad_()
    objective = loss.prepare_target(target)
    for _ in range(2):
        assert torch.isfinite(torch.autograd.grad(objective(x), target)[0]).all()


def test_defaults_and_incompatible_blending():
    converter = SplatConverter()
    assert converter.initializer == "classic"
    assert converter.compositing_space == "linear"
    with pytest.raises(ValueError, match="alpha-over"):
        SplatConverter(initializer="learned", blend_mode="weighted")
    with pytest.raises(ValueError, match="initializer"):
        SplatConverter(initializer="other")


@pytest.mark.parametrize("mode", ["learned", "residual"])
def test_greedy_fitting_is_deterministic_and_stops_on_flat_input(mode):
    rgb = np.random.default_rng(42).random((17, 13, 3), dtype=np.float32)
    bg = np.zeros(3, np.float32)
    shapes = initialize_splats(rgb, bg, 20, mode, "srgb")
    repeat = initialize_splats(rgb, bg, 20, mode, "srgb")
    assert len(shapes) == 20
    assert torch.equal(splats_to_tensor(shapes), splats_to_tensor(repeat))
    assert np.mean(
        (render_splats_numpy(shapes, 13, 17, compositing_space="srgb") - rgb) ** 2
    ) < np.mean(rgb**2)
    if mode == "learned":
        assert any(abs(s.to_raw_splat().theta) > 0.01 for s in shapes)
    else:
        assert all(s.to_raw_splat().sx == s.to_raw_splat().sy for s in shapes)
    blank = np.full((1, 1, 3), 0.25, np.float32)
    flat = initialize_splats(blank, blank[0, 0], 10, mode, "srgb")
    assert len(flat) == 1
    np.testing.assert_allclose(flat[0].color, blank[0, 0], atol=1e-6)


@pytest.mark.parametrize("mode", ["learned", "residual"])
def test_fixed_budget_cli_and_editable_pptx(tmp_path, mode):
    source = Path(__file__).parent / "assets" / "source.png"
    output = tmp_path / "out.pptx"
    assert (
        main(
            [
                str(source),
                "--initializer",
                mode,
                "--format",
                "pptx",
                "--embed-population",
                "--seed",
                "42",
                "--max-edge",
                "48",
                "--splats",
                "32",
                "--stages",
                "1,2",
                "--artifacts-dir",
                str(tmp_path),
                "-o",
                str(output),
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["initializer"] == mode
    assert manifest["config"]["compositing_space"] == "srgb"
    assert [s["iterations"] for s in manifest["stages"]] == [1, 2]
    first = manifest["stages"][0]
    assert first["best_loss"] == min(first["start_loss"], first["end_loss"])
    assert manifest["stages"][1]["start_loss"] == pytest.approx(
        first["best_loss"], abs=1e-6
    )
    for stage in ("init", "iter-1", "iter-2", "final"):
        raw = json.loads((tmp_path / f"{stage}.raw.json").read_text())
        assert len(raw["splats"]) == 32
        assert {s["source"] for s in raw["splats"]} == {mode}
    assert len(load_population(str(output))) == 32
    with zipfile.ZipFile(output) as package:
        root = ET.fromstring(package.read("ppt/slides/slide1.xml"))
        assert len(root.findall('.//{*}prstGeom[@prst="ellipse"]')) == 32
        assert not root.findall(".//{*}pic")
        assert not any(name.startswith("ppt/media/") for name in package.namelist())


def test_srgb_preview_keeps_rotated_footprint_and_paint_order():
    shapes = [
        GaussianSplat.from_raw_splat(
            RawSplat(8, 8, 4, 0.4, np.pi / 2, 1, 0, 0, 1, importance=1)
        ),
        GaussianSplat.from_raw_splat(
            RawSplat(8, 8, 1, 1, 0, 0, 0, 1, 1, importance=0.5)
        ),
    ]
    bg = np.full(3, 0.1, dtype=np.float32)
    renderer = GaussianRenderer(
        17, 17, blend_mode="alpha-over", background_color=bg, compositing_space="srgb"
    )
    actual = render_splats_numpy(shapes, 17, 17, bg, compositing_space="srgb")
    np.testing.assert_allclose(
        actual, renderer(splats_to_tensor(shapes)).numpy(), atol=0.001
    )
    assert actual[8, 8, 2] > actual[8, 8, 0]
    assert actual[14, 8, 0] > 0.2


@pytest.mark.parametrize("mode", ["learned", "residual"])
def test_placement_only_skips_optimizer_and_keeps_raw_shapes(
    tmp_path, mode, monkeypatch
):
    def unexpected(*args, **kwargs):
        pytest.fail("Placement-only mode must skip optimization and postprocessing")

    monkeypatch.setattr(SplatConverter, "_optimize_splats", unexpected)
    monkeypatch.setattr(SplatConverter, "_postprocess_splats", unexpected)
    monkeypatch.setitem(sys.modules, "splatthis.mlx_runtime", None)
    source = Path(__file__).parent / "assets" / "source.png"
    output = tmp_path / "initial.pptx"
    assert (
        main(
            [
                str(source),
                "--initializer",
                mode,
                "--stages",
                "0",
                "--optimizer-backend",
                "mlx",
                "--splats",
                "32",
                "--max-edge",
                "48",
                "--format",
                "pptx",
                "--embed-population",
                "-o",
                str(output),
                "--artifacts-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["requested_optimizer_backend"] == "mlx"
    assert manifest["config"]["optimizer_backend"] == "none"
    assert manifest["config"]["stages"] == [0]
    assert manifest["stages"] == []
    assert manifest["initialization_sec"] >= 0
    assert (tmp_path / "init.raw.json").read_bytes() == (
        tmp_path / "final.raw.json"
    ).read_bytes()
    assert len(load_population(str(output))) == 32
    assert not list(tmp_path.glob("iter-*.raw.json"))


def test_zero_is_a_standalone_schedule_for_greedy_placement():
    with pytest.raises(ValueError, match="learned or residual"):
        SplatConverter(stages=[0])
    for stages in ([1, 0], [0, 1], [-1]):
        with pytest.raises(ValueError, match="positive"):
            SplatConverter(initializer="learned", stages=stages)
        with pytest.raises(SystemExit):
            main(
                [
                    "input.png",
                    "--initializer",
                    "learned",
                    "--stages",
                    ",".join(map(str, stages)),
                ]
            )
