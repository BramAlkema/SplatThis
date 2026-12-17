"""Checks for the optional checkout-only stereo experiment."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def test_rectified_pair_recovers_depth_and_ply(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools" / "stereo_splats.py"
    if not script.exists():
        pytest.skip("The stereo experiment is only available in a source checkout")
    pytest.importorskip("scipy")
    pytest.importorskip("numpy", minversion="2.0")
    tool = runpy.run_path(str(script))
    rng = np.random.default_rng(42)
    left = rng.integers(0, 256, size=(48, 80, 3), dtype=np.uint8)
    right = np.roll(left, -6, axis=1)
    Image.fromarray(left).save(tmp_path / "left.png")
    Image.fromarray(right).save(tmp_path / "right.png")
    out = tmp_path / "scene"
    args = [
        str(tmp_path / "left.png"),
        str(tmp_path / "right.png"),
        "--out",
        str(out),
        "--disparities",
        "12",
        "--focal-px",
        "100",
        "--baseline-m",
        "0.2",
        "--cx",
        "40",
        "--cy",
        "24",
        "--offset-px",
        "2",
    ]
    tool["main"](args)
    summary = json.loads((out / "scene.json").read_text())
    assert summary["points"] > 300
    header, data = (out / "gaussians.ply").read_bytes().split(b"end_header\n")
    assert f"element vertex {summary['points']}".encode() in header
    gaussians = np.frombuffer(data, dtype="<f4").reshape(-1, 17)
    assert len(gaussians) == summary["points"]
    assert np.isfinite(gaussians).all()
    # Disparity 6 px with a 2 px principal point offset gives 100 * .2 / 8 m.
    assert np.median(gaussians[:, 2]) == pytest.approx(2.5, abs=0.05)
    payload = (out / "points.ply").read_bytes().split(b"end_header\n")[1]
    assert len(payload) == 15 * len(gaussians)
    with pytest.raises(SystemExit):
        tool["main"](args)
    with pytest.raises(ValueError, match="same size"):
        tool["reconstruct"](
            left, right[:-1], out, focal_px=100, baseline_m=0.2, cx=40, cy=24
        )
