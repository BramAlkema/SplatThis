"""Placement selection, replay supervision and frozen fitting contracts."""

import numpy as np
import pytest
from PIL import Image

from splatthis import learned
from tools.benchmark_ellipse_value import verify
from tools.early_placement import Selector, load_model, patches_for
from tools.ellipse_labels import label_archive
from tools.ellipse_value import Source, convert
from tools.train_ellipse_value import cache_scene, digest
from tools.train_placement import Trace, examples, replay, train


def fixture():
    image = np.random.default_rng(42).random((65, 103, 3), dtype=np.float32)
    return Source((103, 65), image, np.array([0.25, 0.3, 0.6], np.float32))


@pytest.mark.parametrize("steps", [[1], [1, 4, 10, 24]])
def test_batched_patches_match_frozen_fitter(steps):
    target = fixture().image
    pixels = np.full_like(target, 0.3)
    x, y = np.array([0, 102, 47, 90]), np.array([0, 64, 30, 0])
    pixels[0, 0] = target[0, 0]
    p, peak = patches_for(target, pixels, x, y, steps)
    for i, (xi, yi) in enumerate(zip(x, y)):
        expected = learned._patches(target, pixels, xi, yi, steps)
        np.testing.assert_allclose(p[i], expected, atol=1e-6)
    np.testing.assert_allclose(
        peak, ((target[y, x] - pixels[y, x]) ** 2).sum(axis=1), rtol=1e-6
    )


def test_trace_preserves_placement_and_early_stop():
    src = fixture()
    trace = Trace(40)
    recorded = src.place(cap=40, selector=trace)
    assert src.svg(recorded) == src.svg(src.place(cap=40))
    assert np.all(trace.score > 0) and np.all(trace.peak > 0)
    for i in range(40):
        assert trace.scale[i][trace.scale[i] > 0].tolist() == learned._steps(
            *src.grid, i
        )
    selector = Selector(None)
    first = src.place(stop=lambda n: n == 31, cap=40, selector=selector)
    assert len(first) == 31 and selector.rounds > 0
    fits = selector.fits
    assert fits < sum(len(learned._steps(*src.grid, i)) for i in range(31))
    again = src.place(stop=lambda n: n == 31, cap=40, selector=selector)
    assert src.svg(first) == src.svg(again) and fits == selector.fits
    src.image[:] = src.background
    assert len(src.place(cap=40, selector=selector)) == 1
    assert selector.rounds == 0 and not selector.queue


def test_replay_train_and_export(tmp_path):
    path = tmp_path / "example.png"
    Image.fromarray((fixture().image * 255).astype("uint8")).save(path)
    checksum = digest(path)
    cache = tmp_path / "cache"
    cache_scene(path, checksum, cache / "scenes", 48)
    label_archive(path, checksum, cache, 48)
    trace = replay(path, checksum, cache, tmp_path)
    assert replay(path, checksum, cache, tmp_path) == trace
    x, v, q = examples([trace])
    assert x.shape == (48, 330) and v.shape == (48,) and q.shape == (48, 4)
    np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-6)
    with np.load(trace) as data:
        assert np.all(q[data["scale"] == 0] == 0)
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    train(x, v, q, a, epochs=2)
    train(x, v, q, b, epochs=2)
    assert a.read_bytes() == b.read_bytes()
    selector = Selector(load_model(a))
    ranker = dict(
        mean=np.zeros(117),
        scale=np.ones(117),
        w1=np.zeros((1, 117)),
        b1=np.zeros(1),
        w2=np.ones((1, 1)),
        b2=np.zeros(1),
        w3=np.ones((1, 1)),
        b3=np.zeros(1),
    )
    output = tmp_path / "out.svgz"
    result = convert(path, output, ranker, 48, 1400, selector=selector)
    verify(output.read_bytes(), result["kept"], (103, 65))
    assert selector.rounds > 0 and result["bytes"] <= 1400
    assert 0 < result["kept"] < result["candidates"] == 48
    with pytest.raises(ValueError, match="Too few bytes"):
        convert(path, tmp_path / "small.svgz", ranker, 48, 1, selector=selector)
    assert not (tmp_path / "small.svgz").exists()
    (cache / "labels/example.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Incompatible trace"):
        replay(path, checksum, cache, tmp_path)


def test_invalid_placement_weights(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, version=1, w1=np.full((64, 330), np.nan), b1=np.zeros(64))
    with pytest.raises(ValueError, match="Invalid placement weights"):
        load_model(path)
    with pytest.raises(ValueError, match="Invalid placement settings"):
        Selector(None, scales=0)
