"""Contracts for the experimental byte- and time-constrained SVGZ tool."""

import gzip
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from splatthis import SplatConverter
from tools.budget_controller import (
    BLOCK,
    CAP,
    REFERENCE,
    Controller,
    Source,
    compress,
    convert,
    pack_to_limit,
)
from tools.train_budget_controller import train

SOURCE = Path(__file__).parent / "assets/source.png"


def synthetic_model():
    # Utility rises with log-count and prefers refinement. At 1,000
    # ellipses, rounding saves 1,000 bytes. Refinement costs 200 ms.
    weights = json.loads(REFERENCE.read_text())
    for key in ("bytes", "time", "quality"):
        weights[key] = [0.0] * len(weights[key])
    weights["quality"][0] = 0.01
    weights["quality"][6] = 0.1
    weights["bytes"][1:3] = [20000.0, -1000.0]
    weights["time"][8] = 0.2
    weights.update(rounding_loss=0.00001, byte_margin=0.0, time_margin=0.02)
    return weights


def controller(limit, clock=lambda: 0.0):
    return Controller(synthetic_model(), [0.0] * 5, limit, 1.0, clock)


def test_policy_trades_angle_precision_for_more_shapes_and_can_skip_refinement():
    policy = controller(19500)
    action = policy.choose(32, 1.0, 0.0)
    assert (action.n, action.refine, action.decimals) == (1024, True, 1)
    assert not policy.choose(32, 0.1, 0.0).refine
    assert controller(50000).choose(32, 1.0, 0.0).n == CAP
    assert controller(50000).choose(32, 1.0, 0.0).decimals == 2
    assert policy.choose(32, 0.0, 0.0).n == 32


def test_new_timing_changes_next_decision():
    now = iter([0.0, 0.01, 0.50, 1.01])
    policy = controller(50000, lambda: next(now))
    assert not policy.stop(BLOCK - 1)
    assert not policy.stop(BLOCK)
    first = policy.action.n
    policy.stop(2 * BLOCK)
    assert policy.action.n < first
    assert policy.stop(3 * BLOCK)
    assert not policy.action.refine


def test_training_reproducible_and_sensitive_to_rendered_quality():
    rows = [
        dict(
            n=n,
            placement=n * 0.0003,
            refine=r,
            decimals=d,
            ssim=0.5 + 0.05 * np.log2(n / 256) + r * 0.1 - (2 - d) * 0.0001,
            bytes=n * (18 + d),
            finish=n * 0.000025 + r * 0.07,
        )
        for n in (256, 640, 1024, 1536, 2048, 2432)
        for r in (False, True)
        for d in (1, 2)
    ]
    features = [0.12, 0.0, 0.03, 0.4, 0.15]
    groups = [dict(features=features, sha256="test", rows=rows)]
    model = train(groups)
    assert train(groups) == model
    assert model["rounding_loss"] == pytest.approx(0.0001)
    assert (
        Controller(model, features, 50000, 1.0, lambda: 0.0).choose(32, 1.0, 0.0).refine
    )
    for row in rows:
        if row["refine"]:
            row["ssim"] -= 0.2
    assert (
        not Controller(train(groups), features, 50000, 1.0, lambda: 0.0)
        .choose(32, 1.0, 0.0)
        .refine
    )


def test_same_fast_scene_and_compact_export_as_package(tmp_path):
    src = Source.load(SOURCE)
    shapes = src.correct(src.place(cap=128))
    svg = src.svg(shapes)
    baseline = tmp_path / "baseline.svgz"
    SplatConverter(single_pass=True, max_splats=128, seed=0).convert(
        str(SOURCE), str(baseline), svg_compact=True, verbose=False
    )
    assert gzip.decompress(baseline.read_bytes()) == svg
    fine = compress(svg, 2)
    rounded = compress(svg, 1)
    assert len(rounded) < len(fine)
    assert pack_to_limit(src, shapes, len(rounded), 2) == (rounded, 128, 1)
    data, n, digits = pack_to_limit(src, shapes, int(len(fine) * 0.7), 2)
    assert 0 < n < 128 and digits == 0 and len(data) <= int(len(fine) * 0.7)
    assert len(ET.fromstring(gzip.decompress(data)).findall(".//{*}ellipse")) == n


def test_reference_controller_real_export_and_impossible_budget(tmp_path):
    model = json.loads(REFERENCE.read_text())
    dest = tmp_path / "out.svgz"
    result = convert(SOURCE, dest, model, limit=9000, seconds=0.45)
    assert dest.stat().st_size == result["bytes"] <= 9000
    assert result["hit"] == (result["sec"] <= 0.45)
    data = dest.read_bytes()
    root = ET.fromstring(gzip.decompress(data))
    assert len(root.findall(".//{*}ellipse")) == result["n"] > 0
    assert not root.findall(".//{*}image")
    with pytest.raises(ValueError, match="byte limit"):
        convert(SOURCE, dest, model, limit=1, seconds=0.01)
    assert dest.read_bytes() == data


@pytest.mark.parametrize(
    "limit,seconds", [(0, 1.0), (50, 0.0), (1, float("nan")), (50, float("inf"))]
)
def test_bad_budgets_are_rejected_before_loading(limit, seconds, tmp_path):
    with pytest.raises(ValueError, match="positive"):
        convert(tmp_path / "absent", tmp_path / "out.svgz", {}, limit, seconds)


def test_scaled_jpeg_keeps_native_canvas(tmp_path):
    from PIL import Image

    # Synthetic test fixture large enough for a half-resolution JPEG decode.
    path = tmp_path / "wide.jpg"
    Image.new("RGB", (3200, 960), (16, 100, 202)).save(path)
    src = Source.load(path, scaled_jpeg=True)
    assert src.canvas == (3200, 960)
    assert src.grid == (768, 230)
    svg = ET.fromstring(src.svg(src.place(cap=1)))
    assert (svg.get("width"), svg.get("height")) == ("3200", "960")
