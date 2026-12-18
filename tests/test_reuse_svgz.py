"""Contracts for the learned shared-value SVGZ encoder."""

import gzip
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from tools import joint_svgz, train_reuse
from tools import reuse_svgz as reuse
from tools.benchmark_ellipse_value import verify
from tools.benchmark_reuse import distinct
from tools.early_placement import Selector
from tools.ellipse_value import Source, parameters
from tools.train_ellipse_value import digest


def fixture():
    rng = np.random.default_rng(998)
    src = Source((107, 71), rng.random((71, 107, 3), dtype="f"), np.full(3, 0.5, "f"))
    initial = src.place(cap=96, selector=Selector(None))
    p = parameters(initial)
    x, _ = joint_svgz.systems(src, p)
    return src, p, np.linspace(-1, 1, len(p), dtype="f"), x


def test_periodic_angles_and_single_colour():
    src, p, scores, x = fixture()
    p[:, 5:8] = 0.5
    p[:, 4] = np.linspace(-0.001, 0.001, len(p))
    levels = reuse.Levels(
        np.array([1.0, 2.0]), np.array([0.1, np.pi - 0.002]), np.array([0.8, 1.0])
    )
    options, delta, _, features = reuse.choices(p, scores, x, levels)
    assert features.shape == (len(p), reuse.DIMS[0])
    assert np.isfinite(features).all()
    assert np.max(abs(delta[:, 0, 2])) < 0.004
    for i in [0, 31]:
        q = reuse.apply(p, options, np.full(len(p), i))
        np.testing.assert_array_equal(q[:, :2], p[:, :2])
        assert len(np.unique(q[:, 5:8], axis=0)) == 1
        assert np.isin(q[:, 2:4], levels.sizes).all()
        assert np.allclose(q[:, 8], levels.opacity[1 - i // 31])
    assert reuse.palette(p[:1], scores[:1]).shape == (1, 3)


def test_combination_mapping_and_target_units():
    _, p, scores, x = fixture()
    levels = train_reuse.fit_levels(p)
    opts, diff, penalty, _ = reuse.choices(p, scores, x, levels)
    # With diagonal curvature and no error gradient the cost is squared
    # distance in local units, including the aspect-dependent rotation scale.
    moments = np.zeros((len(p), 12, 9), "f")
    moments[:, :9, :] = np.eye(9)
    cost = train_reuse.targets(p, moments, diff, np.zeros_like(penalty))
    expected = []
    for label in range(32):
        q = reuse.apply(p, opts, np.full(len(p), label))
        tilt = (q[:, 4] - p[:, 4] + np.pi / 2) % np.pi - np.pi / 2
        ratio = p[:, 2] / p[:, 3]
        delta = np.column_stack(
            (
                np.log(q[:, 2:4] / p[:, 2:4]),
                tilt * np.maximum(1, abs(ratio - 1 / ratio)),
                q[:, 5:8] - p[:, 5:8],
                np.log(q[:, 8] / p[:, 8]),
            )
        )
        expected.append((delta**2).sum(1))
    v = np.stack(expected, axis=1)
    v = (v - v.min(axis=1, keepdims=True)) / np.maximum(
        v.std(axis=1, keepdims=True), 1.0e-7
    )
    np.testing.assert_allclose(cost, v, atol=2.0e-5)


def test_shared_values_and_resizing(tmp_path):
    src, p, scores, x = fixture()
    levels = train_reuse.fit_levels(p)
    _, delta, price, features = reuse.choices(p, scores, x, levels)
    target = train_reuse.targets(p, np.zeros((len(p), 12, 9), "f"), delta, price)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    train_reuse.train(features, target, levels, a, epochs=2)
    train_reuse.train(features, target, levels, b, epochs=2)
    assert digest(a) == digest(b)
    model = reuse.load_model(a)
    q = reuse.share(model, p, scores, x)
    assert np.isin(q[:, 2:4], levels.sizes).all()
    assert np.isin(q[:, 4], levels.angles).all()
    assert np.isin(q[:, 8], levels.opacity).all()
    assert len(np.unique(q[:, 5:8], axis=0)) <= round(4.5 * np.sqrt(len(q)))
    small = reuse.compact(src, q).pack(range(len(q)))
    scaled = Source((1423, 941), src.image, src.background)
    big = reuse.compact(scaled, q).pack(range(len(q)))
    for data, canvas in [(small, src.canvas), (big, scaled.canvas)]:
        verify(data, len(q), canvas)
        assert distinct(data)["masks"] <= 5
    assert distinct(small) == distinct(big)
    root = ET.fromstring(gzip.decompress(big))
    # The viewBox alone scales the centred group, including its positions.
    small_root = ET.fromstring(gzip.decompress(small))
    assert ET.tostring(root.find("./{*}g")) == ET.tostring(small_root.find("./{*}g"))
    assert root.get("preserveAspectRatio") == "none"
    assert root.get("viewBox") == "0 0 107 71"
    with np.load(a) as data:
        bad = dict(data)
    bad["opacity"] = np.array([1.0, 0.5])
    np.savez(b, **bad)
    with pytest.raises(ValueError, match="ordered"):
        reuse.load_model(b)


def test_failed_export_preserves_destination(tmp_path, monkeypatch):
    src, p, scores, x = fixture()
    path = tmp_path / "in.png"
    Image.fromarray((src.image * 255).astype("uint8")).save(path)
    monkeypatch.setattr(joint_svgz, "candidates", lambda *args: (p, scores, x))
    monkeypatch.setattr(reuse, "share", lambda *args: p)
    dest = tmp_path / "out.svgz"
    row = reuse.convert(path, dest, None, None, len(p), 1600)
    saved = dest.read_bytes()
    assert 0 < row["kept"] < len(p) and len(saved) <= 1600
    verify(saved, row["kept"], src.canvas)
    with pytest.raises(ValueError, match="Too few bytes"):
        reuse.convert(path, dest, None, None, len(p), 1)
    assert dest.read_bytes() == saved
