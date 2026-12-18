"""Numerical and output contracts for the offline ellipse value experiment."""

import gzip
import json
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from splatthis import fast
from splatthis.color import linear_to_srgb_float32
from splatthis.renderer import render_splats_numpy
from tools.benchmark_ellipse_value import verify
from tools.ellipse_labels import byte_costs, removal_error
from tools.ellipse_value import CompactScene, Source, load_weights, predict, proposals
from tools.train_ellipse_value import rank, sources, train


def fixture():
    rng = np.random.default_rng(44)
    image = rng.uniform(0, 1, (27, 33, 3)).astype(np.float32)
    return Source((33, 27), image, np.array([0.75, 0.31, 0.26], np.float32))


def test_omission_cost_matches_independent_renders():
    src = fixture()
    shapes, p, _ = proposals(src, 18)
    target = linear_to_srgb_float32(src.image)

    def loss(group):
        im = render_splats_numpy(
            group, *src.grid, src.background, compositing_space="srgb"
        )
        return np.sum((target - linear_to_srgb_float32(im)) ** 2, dtype=np.float64)

    full = loss(shapes)
    expected = [loss(shapes[:i] + shapes[i + 1 :]) - full for i in range(len(shapes))]
    measured = removal_error(p, target, linear_to_srgb_float32(src.background))
    np.testing.assert_allclose(measured, expected, rtol=3e-5, atol=2e-5)


def test_refiner_hook_uses_placement_order_and_keeps_frozen_output():
    src = fixture()
    initial = src.place(cap=32)
    calls = []
    refined = fast.refine(initial, src.image, src.background, on_features=calls.append)
    assert src.svg(refined) == src.svg(src.correct(initial))
    assert len(calls) == 1 and calls[0].shape == (32, 107)
    assert np.all(np.diff(calls[0][:, 105]) < 0)
    assert (
        fast.refine(
            initial,
            src.image,
            src.background,
            stop=lambda: True,
            on_features=calls.append,
        )
        is initial
    )
    assert len(calls) == 1


def test_compressed_budget_preserves_paint_references_and_order():
    src = fixture()
    shapes, _, _ = proposals(src, 60)
    raw = src.svg(shapes)
    scene = CompactScene(raw)
    full = scene.pack(range(60))
    assert gzip.decompress(full) == raw
    costs = byte_costs(raw)
    assert costs.shape == (60,) and (costs > 0).all()
    scores = np.random.default_rng(6).normal(size=60)
    budget = int(len(full) * 0.8)
    data, n = scene.fit(scores, budget)
    assert 0 < n < 60 and len(data) <= budget
    verify(data, n, src.canvas)
    kept = sorted(np.argsort(-scores)[:n])
    after = ET.fromstring(gzip.decompress(data))
    before = ET.fromstring(raw).findall(".//{*}ellipse")
    assert [s.attrib for s in after.findall(".//{*}ellipse")] == [
        before[i].attrib for i in kept
    ]
    with pytest.raises(ValueError, match="Too few bytes"):
        scene.fit(scores, 1)
    with pytest.raises(ValueError, match="Invalid rank"):
        scene.fit(scores[:-1], budget)


def test_network_roundtrip_and_repeatability(tmp_path):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(8, 64, 117)).astype("f")
    y = np.stack([rank(row[:, 0]) for row in x])
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    train(x, y, a, epochs=3)
    train(x, y, b, epochs=3)
    assert a.read_bytes() == b.read_bytes()
    model = load_weights(a)
    out = predict(x[0], model)
    assert out.shape == (64,) and np.isfinite(out).all()
    assert np.ptp(out) > 0


def test_partitions_are_disjoint_and_immutable(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": {"a.jpg": "abc"}, "test": {"b.jpg": "abc"}}))
    with pytest.raises(ValueError, match="Duplicate"):
        list(sources(tmp_path, "train"))
    (tmp_path / "train").mkdir()
    (tmp_path / "train/a.jpg").write_bytes(b"changed")
    path.write_text(json.dumps({"train": {"a.jpg": "abc"}}))
    with pytest.raises(ValueError, match="hash changed"):
        list(sources(tmp_path, "train"))
