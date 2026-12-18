"""Contracts for the single-pass CPU preset and its portable weights."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from splatthis import FittedScene, GaussianSplat, RawSplat, SplatConverter, fast
from splatthis.cli import main
from splatthis.io import compute_quality_metrics, load_png, load_splats_json
from splatthis.renderer import render_splats_numpy

SOURCE = Path(__file__).parent / "assets/source.png"


def test_fast_models_are_the_validated_pair():
    data = files("splatthis").joinpath("data")
    models = {
        "placement.f16": "9a7c7217cd493afa328d6cd172415450d5b2a4fd692a34a2c42742ee5e87aabc",
        "refine.f16": "42d8087ad27f3b7cc5b1e9813a03450bade53bc411bd8a157a05043e14fad3d2",
    }
    total = 0
    for name, digest in models.items():
        raw = data.joinpath(name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        total += len(raw)
    assert total == 291452


def test_fast_cpu_pass_preserves_order_and_improves_fit(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Single-pass mode entered iterative optimization")

    monkeypatch.setattr(SplatConverter, "_optimize_splats", unexpected)
    art = tmp_path / "run"
    output = tmp_path / "image.html"
    assert (
        main(
            [
                str(SOURCE),
                "--preset",
                "fast",
                "--device",
                "cpu",
                "--css-compact",
                "--save-json",
                "--artifacts-dir",
                str(art),
                "-o",
                str(output),
            ]
        )
        == 0
    )
    manifest = json.loads((art / "run_manifest.json").read_text())
    assert manifest["updates"] == 0 and manifest["stages"] == []
    assert manifest["config"]["optimizer_backend"] == "none"
    assert manifest["config"]["single_pass"]
    assert manifest["refinement"]["passes"] == 1
    assert manifest["refinement"]["backend"] == "numpy-cpu"
    assert manifest["refinement"]["elapsed_sec"] > 0
    before = load_splats_json(str(art / "init.raw.json"))
    scene = FittedScene.load(art)
    assert len(before) == len(scene.splats) == 500
    assert [s.importance for s in before] == [s.importance for s in scene.splats]
    assert output.read_text().count('<i class="splat ') == 500
    assert all(s.to_raw_splat().source == "learned" for s in scene.splats)
    init = render_splats_numpy(
        before,
        scene.width,
        scene.height,
        scene.background_linear_rgb,
        compositing_space="srgb",
    )
    old = compute_quality_metrics(load_png(str(SOURCE)), init)
    new = manifest["export_quality"]["metrics"]
    assert new["ssim_srgb"] > old["ssim_srgb"]
    assert new["psnr_srgb"] > old["psnr_srgb"]


@pytest.mark.parametrize(
    "args,expected,init",
    [
        (["--stages", "20"], [20], "learned"),
        (["--stages", "0"], [0], "learned"),
        (["--optimizer-backend", "torch"], [20], "learned"),
        (["--initializer", "residual"], [20], "residual"),
        (["--initializer", "classic", "--stages", "4,2"], [4, 2], "classic"),
    ],
)
def test_explicit_controls_keep_their_meaning(
    args, expected, init, monkeypatch, tmp_path
):
    def check(self, *args, **kwargs):
        assert self.stages == expected and self.initializer == init
        assert not self.single_pass and self.max_splats == 500

    monkeypatch.setattr(SplatConverter, "convert", check)
    assert (
        main(
            [
                str(SOURCE),
                "--preset",
                "fast",
                "--device",
                "cpu",
                *args,
                "-o",
                str(tmp_path / "out.svg"),
            ]
        )
        == 0
    )


def test_fast_scales_both_saved_populations_and_preview(tmp_path):
    conv = SplatConverter(single_pass=True, max_splats=12, target_size=(923, 411))
    assert conv.stages == [0] and conv.optimizer_backend == "none"
    output = tmp_path / "scene.svg"
    conv.convert(
        str(SOURCE),
        str(output),
        artifacts_dir=str(tmp_path),
        preview_png_path=str(tmp_path / "preview.png"),
        save_json=True,
    )
    with Image.open(tmp_path / "preview.png") as im:
        assert im.size == (923, 411)
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert manifest["config"]["fit_size"] == [768, 342]
    assert manifest["export_quality"]["metrics_size"] == [768, 342]
    for path in [tmp_path, output.with_suffix(".json")]:
        scene = FittedScene.load(path)
        assert (scene.width, scene.height) == (923, 411)
        assert all(s.to_raw_splat().source == "learned" for s in scene.splats)
    assert fast.fit_size((10109, 4542)) == (768, 345)
    assert fast.fit_size((1, 1)) == (1, 1)
    assert fast.fit_size((1, 10000)) == (1, 768)


def test_rescaling_preserves_rotated_ellipse_and_metadata():
    s = GaussianSplat.from_raw_splat(
        RawSplat(8, 6, 3, 1, 0.7, 0.2, 0.3, 0.4, 0.8, importance=0.25, source="learned")
    )
    (scaled,) = fast.on_canvas([s], (10, 10), (30, 20))
    np.testing.assert_allclose(scaled.mu, [25, 12.5])
    np.testing.assert_allclose(
        scaled.sigma, np.diag([3, 2]) @ s.sigma @ np.diag([3, 2]), rtol=1e-6
    )
    assert (
        scaled.to_raw_splat().source == "learned" and scaled.importance == s.importance
    )
    np.testing.assert_allclose(s.mu, [8, 6])


def test_tiled_moments_match_full_frame_and_timeout_is_atomic():
    image = np.random.default_rng(9).random((43, 51, 3), dtype=np.float32)
    bg = np.array([0.3, 0.4, 0.5], np.float32)
    p = np.array(
        [
            [15, 16, 8, 2, 0.52, 0.7, 0.8, 0.2, 0.9],
            [28, 30, 11, 7, -0.8, 0.4, 0.3, 0.2, 0.8],
        ],
        np.float32,
    )
    np.testing.assert_allclose(
        fast._moments(p, bg, image, tile=16),
        fast._moments(p, bg, image),
        rtol=2e-5,
        atol=2e-5,
    )
    checks = iter([False, True])
    assert fast._moments(p, bg, image, lambda: next(checks), tile=16) is None


def test_fast_expired_budget_preserves_placed_shapes(tmp_path):
    assert (
        main(
            [
                str(SOURCE),
                "--preset",
                "fast",
                "--seconds",
                "0.000001",
                "--max-edge",
                "48",
                "--artifacts-dir",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.svg"),
            ]
        )
        == 0
    )
    manifest = json.loads((tmp_path / "run_manifest.json").read_text())
    assert (
        manifest["budget"]["refinement_limited"]
        and manifest["refinement"]["passes"] == 0
    )
    assert (tmp_path / "init.raw.json").read_bytes() == (
        tmp_path / "final.raw.json"
    ).read_bytes()


@pytest.mark.parametrize(
    "kwargs",
    [dict(stages=[1]), dict(initializer="residual"), dict(compositing_space="linear")],
)
def test_invalid_single_pass_combinations(kwargs):
    with pytest.raises(ValueError, match="Single-pass"):
        SplatConverter(single_pass=True, **kwargs)
