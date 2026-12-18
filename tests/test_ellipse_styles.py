"""Contracts for learned sharing and linked exports."""

import gzip
import re
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from splatthis.browser_export import generate_css_splat_html
from tools import ellipse_styles as styles
from tools import joint_svgz, reuse_svgz, style_export, train_styles
from tools.benchmark_ellipse_value import verify
from tools.benchmark_styles import distinct
from tools.ellipse_value import Source


def scene(n=64):
    rng = np.random.default_rng(998)
    src = Source((107, 71), rng.random((71, 107, 3), dtype="f"), np.full(3, 0.5, "f"))
    q = rng.uniform(0.1, 0.95, (n, 9)).astype("f")
    q[:, :4] *= [107, 71, 7, 5]
    q[:, 4] *= np.pi
    return src, q


def test_equivalent_geometry_and_local_units():
    _, p = scene(2)
    q = p.copy()
    q[0, 2:4] = q[0, 3:1:-1]
    q[:, 4] += [np.pi / 2, np.pi]
    np.testing.assert_allclose(
        styles.coordinates(p), styles.coordinates(q), atol=2.0e-6
    )
    d = styles.changes(p, q[:, None])
    np.testing.assert_allclose(d, 0, atol=2.0e-6)
    q[:, 5] += 0.04
    q[:, 8] *= 0.5
    d = styles.changes(p, q[:, None])
    np.testing.assert_allclose(d[:, 0, 3], np.log(0.5))
    np.testing.assert_allclose(d[:, 0, 4], 0.04, atol=1.0e-7)
    moments = np.zeros((len(p), 12, 9), "f")
    moments[:, :9] = np.eye(9)
    np.testing.assert_allclose(
        train_styles.targets(d, moments), np.arcsinh(100 * np.sum(d * d, axis=2))
    )


def test_stable_ranking_and_pinned_styles():
    _, q = scene(521)
    score = np.arange(len(q), dtype="f") % 3
    refs = styles.neighbors(q, score)
    order = np.argsort(-score, kind="stable")
    rank = np.argsort(order)
    assert (refs[order[0]] == order[0]).all()
    assert (rank[refs[order[1:]]] < rank[order[1:], None]).all()
    # The last ellipse takes the middle one's style, so the middle one
    # cannot itself copy the highest ranked ellipse.
    q = q[:3]
    refs = np.array([[0, 0, 0], [0, 0, 0], [0, 1, 1]])
    opts = styles.offers(q, refs)
    np.testing.assert_array_equal(opts[2, styles.MIXED, 2:5], q[0, 2:5])
    np.testing.assert_array_equal(opts[2, styles.MIXED, 5:], q[1, 5:])
    got = styles.allocate(q, np.ones(3), refs, opts, np.zeros((3, 4)), 0.1)
    np.testing.assert_array_equal(got[:2], q[:2])
    np.testing.assert_array_equal(got[2, 2:], q[1, 2:])
    np.testing.assert_array_equal(got[:, :2], q[:, :2])


def test_style_training_inference_and_checks(tmp_path):
    src, p = scene()
    x, _ = joint_svgz.systems(src, p)
    scores = np.arange(len(p), dtype="f") / len(p)
    options = styles.offers(p, styles.neighbors(p, scores))
    d = styles.changes(p, np.concatenate((p[:, None], options), axis=1))
    inputs, cost = styles.features(p, x, scores, d)
    model_file = tmp_path / "model.npz"
    train_styles.train(inputs, np.arcsinh(cost), model_file, epochs=1)
    model = styles.load_model(model_file)
    z = styles.assign(model, p, p, x, scores, 0.12)
    np.testing.assert_array_equal(z[:, :2], p[:, :2])
    np.testing.assert_array_equal(styles.assign(model, p, p, x, scores, 0), p)
    assert len(np.unique(z[:, 2:], axis=0)) < len(p)
    with pytest.raises(ValueError, match="strength"):
        styles.assign(model, p, p, x, scores, np.nan)
    with np.load(model_file) as data:
        bad = dict(data)
    bad["scale"][0] = 0
    np.savez(model_file, **bad)
    with pytest.raises(ValueError, match="scale"):
        styles.load_model(model_file)


def test_factored_css_preserves_values_masks_and_order():
    src, q = scene()
    q[::2, 2:] = q[0, 2:]
    html = generate_css_splat_html(joint_svgz.splats(q), *src.canvas, compact=True)
    grouped = style_export.factor_css(html)
    assert len(grouped) < len(html)
    rules = dict(re.findall(r"\.([gp]\d+)\{([^}]+)\}", grouped))
    assert set(rules) == {"g0", "p0"}
    rows = re.findall(r'<i class="splat (m\d+)([^"]*)" style="([^"]+)"></i>', grouped)
    assert len(rows) == len(q)
    for (mask, keys, inline), (original, pos, geo, paint) in zip(
        rows, style_export.ELEMENT.findall(html), strict=True
    ):
        assert mask == original
        actual = [inline] + [rules[key] for key in keys.split()]
        assert sorted(";".join(actual).split(";")) == sorted(
            ";".join([pos, geo, paint]).split(";")
        )
    with pytest.raises(ValueError, match="CSS"):
        style_export.factor_css(html.replace("--w:", "--other:"))


def test_linked_and_independent_ellipses(tmp_path, monkeypatch):
    src, q = scene(96)
    q[::2, 2:] = q[0, 2:]
    q[:, 8] = 1
    scores = np.arange(len(q), dtype="f") % 5
    srcpath = tmp_path / "image.png"
    Image.fromarray((src.image * 255).astype("uint8")).save(srcpath)
    monkeypatch.setattr(
        joint_svgz, "candidates", lambda *args, **kwargs: (q, scores, None)
    )
    monkeypatch.setattr(reuse_svgz, "share", lambda *args, **kwargs: q)
    dest = tmp_path / "out"
    args = (srcpath, dest, None, None, None, len(q))
    with pytest.raises(ValueError, match="Too few bytes"):
        style_export.convert(*args, 1, strength=0)
    assert not dest.exists()
    res = style_export.convert(*args, 1700, strength=0)
    packed = (dest / "drawing.svgz").read_bytes()
    assert gzip.decompress(packed) == (dest / "drawing.svg").read_bytes()
    n = res["kept"]
    assert 0 < n < len(q) and len(packed) <= 1700
    verify(packed, n, src.canvas)
    assert distinct(packed)["styles"] == n - res["linked_instances"] + 1
    linked = ET.parse(dest / "linked.svg")
    assert len(linked.findall(".//{*}defs/{*}ellipse")) == 1
    group = linked.find("./{*}g")
    assert group.get("transform") == "translate(.5 .5)"
    uses = group.findall("./{*}use")
    assert all(node.get("href") == "#s0" for node in uses)
    assert len(uses) + len(group.findall("./{*}ellipse")) == n
    with pytest.raises(ValueError, match="new output"):
        style_export.convert(*args, 1700, strength=0)
    assert (dest / "drawing.svgz").read_bytes() == packed
