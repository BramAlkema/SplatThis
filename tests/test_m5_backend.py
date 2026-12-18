"""Automatic GPU use must preserve explicit overrides and fitting schedules."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from splatthis import SplatConverter, hardware, learned, mlx_runtime
from splatthis.cli import main

SOURCE = Path(__file__).parent / "assets/source.png"


@pytest.mark.parametrize(
    "brand,chip",
    [
        ("Apple M5\n", "M5"),
        ("Apple M5 Max", "M5"),
        ("Apple M50", "M50"),
        ("Apple M4 Pro", "M4"),
        ("unknown", ""),
        (None, ""),
    ],
)
def test_chip_detection(monkeypatch, brand, chip):
    def read(*args, **kwargs):
        if brand is None:
            raise subprocess.CalledProcessError(1, args[0])
        return brand

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(subprocess, "check_output", read)
    assert hardware.apple_chip.__wrapped__() == chip


@pytest.mark.parametrize(
    "chip,available,expected",
    [
        ("M5", True, "mlx"),
        ("M5", False, "torch"),
        ("M4", True, "torch"),
        ("", True, "torch"),
    ],
)
def test_implicit_backend_and_overrides(
    monkeypatch, chip, available, expected, tmp_path
):
    monkeypatch.setattr(hardware, "apple_chip", lambda: chip)
    monkeypatch.setattr(mlx_runtime, "is_mlx_available", lambda: available)
    assert SplatConverter().optimizer_backend == expected
    assert SplatConverter(device="cpu").optimizer_backend == "torch"
    assert SplatConverter(optimizer_backend="torch").optimizer_backend == "torch"
    assert SplatConverter(optimizer_backend="auto").optimizer_backend == (
        "mlx" if available else "torch"
    )
    assert learned.batched_predictor()[0] == ("mlx" if expected == "mlx" else "numpy")
    assert learned.batched_predictor("numpy")[0] == "numpy"

    def check(self, *args, **kwargs):
        assert self.optimizer_backend == expected

    monkeypatch.setattr(SplatConverter, "convert", check)
    assert main([str(SOURCE), "-o", str(tmp_path / "out.svg")]) == 0


def test_no_gpu_probe_for_placement_or_explicit_cpu(monkeypatch):
    def unexpected():
        pytest.fail("unnecessary GPU lookup")

    monkeypatch.setattr(hardware, "apple_chip", unexpected)
    monkeypatch.setattr(mlx_runtime, "is_mlx_available", unexpected)
    assert SplatConverter(initializer="learned", stages=[0]).optimizer_backend == "none"
    assert SplatConverter(device="cpu").optimizer_backend == "torch"
    assert SplatConverter(optimizer_backend="torch").optimizer_backend == "torch"
    assert learned.batched_predictor("numpy")[1] is learned.network


@pytest.mark.parametrize("device", [[], ["--device", "cpu"]])
def test_fast_automatic_selection_preserves_single_pass(monkeypatch, tmp_path, device):
    monkeypatch.setattr(hardware, "apple_chip", lambda: "M5")

    def select(requested):
        assert requested == ("numpy" if device else "auto")
        return ("numpy" if device else "mlx"), learned.network

    monkeypatch.setattr(learned, "batched_predictor", select)
    args = [str(SOURCE), "--preset", "fast", "--splats", "12", "--max-edge", "48"]
    args += [*device, "-o", str(tmp_path / "out.svg"), "--artifacts-dir", str(tmp_path)]
    assert main(args) == 0
    result = json.loads((tmp_path / "run_manifest.json").read_text())
    assert result["updates"] == 0 and result["stages"] == []
    assert result["refinement"]["passes"] == 1
    assert result["refinement"]["network_backend"] == ("numpy" if device else "mlx")


def test_metal_probe_requires_successful_gpu_execution(monkeypatch):
    class Blocked:
        gpu = "gpu"
        float32 = np.float32
        default_device = staticmethod(lambda: "gpu")
        ones = staticmethod(np.ones)

        @staticmethod
        def eval(value):
            raise RuntimeError("no device")

    monkeypatch.setattr(mlx_runtime, "mx", Blocked)
    assert not mlx_runtime.is_mlx_available()
    monkeypatch.setattr(mlx_runtime, "mx", None)
    assert not mlx_runtime.is_mlx_available()


@pytest.mark.parametrize("count", [500, 2000])
def test_mlx_batch_matches_numpy(monkeypatch, count):
    if not mlx_runtime.is_mlx_available():
        pytest.skip("requires MLX on an available Metal device")
    monkeypatch.setattr(hardware, "apple_chip", lambda: "M5")
    backend, predict = learned.batched_predictor()
    assert backend == "mlx"
    rng = np.random.default_rng(42)
    x = rng.normal(size=(count, 107)).astype("f")
    layers = learned.load_model("refine.f16", (107, 216, 216, 9))
    np.testing.assert_allclose(
        predict(x, layers), learned.network(x, layers), rtol=2.0e-4, atol=1.0e-5
    )
