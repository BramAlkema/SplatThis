"""Regression checks for fast startup, candidate scoring and diagnostic reuse."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from splatthis import GaussianSplat, SplatConverter, _native, converter, fast, learned
from splatthis.cli import main

SOURCE = Path(__file__).parent / "assets/source.png"


def test_fast_cli_and_previews_leave_torch_unloaded(tmp_path):
    script = """
import sys
from pathlib import Path
from splatthis.cli import main
root = Path(sys.argv[1])
for fmt in ("svg", "css", "epub", "pptx"):
    assert main([sys.argv[2], "--preset", "fast", "--device", "cpu",
                 "--splats", "20", "--format", fmt, "--preview", str(root/"view.png"),
                 "-o", str(root/("out."+fmt))]) == 0
    assert "torch" not in sys.modules, fmt
"""
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path), str(SOURCE)],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("scale", [1, 2])
def test_preview_is_shared_only_on_the_fit_grid(tmp_path, monkeypatch, scale):
    with Image.open(SOURCE) as image:
        canvas = image.size
    grid = tuple(v // scale for v in canvas)
    monkeypatch.setattr(fast, "fit_size", lambda size: grid)
    original = converter.render_splats_numpy
    calls = []

    def spy(splats, width, height, **kwargs):
        calls.append((width, height))
        return original(splats, width, height, **kwargs)

    monkeypatch.setattr(converter, "render_splats_numpy", spy)
    assert (
        main(
            [
                str(SOURCE),
                "--preset",
                "fast",
                "--device",
                "cpu",
                "--splats",
                "24",
                "--preview",
                str(tmp_path / "view.png"),
                "--artifacts-dir",
                str(tmp_path / "fit"),
                "-o",
                str(tmp_path / "drawing.svg"),
            ]
        )
        == 0
    )
    assert calls == ([canvas] if scale == 1 else [canvas, grid])


def test_skip_unused_metrics_for_greedy_fits(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unused diagnostics")

    monkeypatch.setattr(SplatConverter, "_compute_quality_metrics_cached", unexpected)
    monkeypatch.setattr(SplatConverter, "_sha256_file", unexpected)
    model = SplatConverter(
        initializer="learned", stages=[1], max_splats=8, device="cpu"
    )
    model.convert(str(SOURCE), str(tmp_path / "drawing.svg"))


@pytest.mark.parametrize(
    "matrix",
    [
        [[2.0, 0.4], [0.4, 1.0]],
        [[1, 1], [1, 1]],
        [[1, 0], [0, 1.1e-8]],
        [[1, 0], [0, 0.5e-8]],
        [[-1.0, 0.0], [0.0, -2.0]],
        [[1.0, 2.0], [2.0, 1.0]],
    ],
)
def test_covariance_check_preserves_clamping(matrix):
    from splatthis.splat import clamp_positive_definite, is_positive_definite

    sigma = np.asarray(matrix, dtype=np.float32)
    expected = sigma if is_positive_definite(sigma) else clamp_positive_definite(sigma)
    shape = GaussianSplat(mu=np.zeros(2), sigma=sigma, color=np.ones(3), alpha=1.0)
    np.testing.assert_array_equal(shape.sigma, expected)


def test_native_is_optional(tmp_path, monkeypatch):
    image = np.zeros((3, 4, 3), dtype=np.float32)
    monkeypatch.setattr(_native, "LIBRARY", tmp_path / "missing")
    monkeypatch.delenv("SPLATTHIS_NATIVE", raising=False)
    assert _native.scorer(image, image, None) is None
    monkeypatch.setenv("SPLATTHIS_NATIVE", "1")
    with pytest.raises(RuntimeError, match="build_native"):
        _native.scorer(image, image, None)
    monkeypatch.setenv("SPLATTHIS_NATIVE", "0")
    assert _native.scorer(image, image, None) is None


@pytest.mark.skipif(not _native.LIBRARY.is_file(), reason="optional local Rust build")
def test_native_matches_clipped_thin_tied_and_repeated_fits(monkeypatch):
    monkeypatch.setenv("SPLATTHIS_NATIVE", "1")
    target, pixels = np.random.default_rng(16).random((2, 13, 9, 3), dtype=np.float32)

    def unexpected(batch):
        pytest.fail("unexpected NumPy fallback")

    run = _native.scorer(target, pixels, unexpected)
    a = (0.05, 0.4, 0.14, 17.0, 1.28)
    b = (8.0, 12.0, 6.0, 0.35, -1.47)
    c = (6.0, 5.0, 2.0, 3.0, 0.0)
    for proposals in ((a,), (b, c), (a, b, c), (a, b, c, c)):
        native = run(iter(proposals))
        ref = max(
            (learned._fit(target, pixels, p) for p in proposals), key=lambda p: p[0]
        )
        assert native[0] == pytest.approx(ref[0], abs=1e-12, rel=1e-12)
        assert native[1] is ref[1] and native[3:5] == ref[3:5]
        np.testing.assert_array_equal(native[2], ref[2])
        np.testing.assert_array_equal(native[5], ref[5])
        pixels[native[3], native[4]] += native[5]
    pixels[:] = target[:] = 0
    assert run([b, c])[1] is b
    assert _native.scorer(target[:, ::2], pixels[:, ::2], None) is None
    assert _native.scorer(target, pixels, lambda _: "fallback")([a] * 5) == "fallback"


@pytest.mark.skipif(not _native.LIBRARY.is_file(), reason="optional local Rust build")
@pytest.mark.parametrize("mode", ["learned", "residual"])
def test_native_placement_parity(monkeypatch, mode):
    image = np.random.default_rng(3).random((67, 45, 3), dtype=np.float32)

    def place(flag):
        monkeypatch.setenv("SPLATTHIS_NATIVE", flag)
        shapes = learned.initialize_splats(
            image,
            np.ones(3, np.float32),
            96,
            mode,
            "srgb",
            model=fast.placement_model() if mode == "learned" else None,
        )
        return [s.to_raw_splat().to_dict() for s in shapes]

    assert place("1") == place("0")


def test_portable_sampler_and_sweep_when_native_disabled(monkeypatch):
    monkeypatch.setenv("SPLATTHIS_NATIVE", "0")
    pixels = np.zeros((1, 1, 3), np.float32)
    assert _native.patch_sampler(pixels, pixels) is None
    p = np.asarray([[0, 0, 1, 1, 0, 1, 0, 0, 1]], dtype="f")
    geom = np.asarray([[1, 0, 0, 0, 1, 1]], dtype="f")
    args = p, geom, np.arange(1), (0, 0, 1, 1)
    actual = fast._sweep(*args)
    expected = fast._sweep_numpy(*args)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.skipif(not _native.LIBRARY.is_file(), reason="optional local Rust build")
@pytest.mark.parametrize("size", [(1, 1), (3, 37), (77, 86)])
def test_native_patches_match_numpy_at_edges_and_on_updated_canvas(size, monkeypatch):
    monkeypatch.setenv("SPLATTHIS_NATIVE", "1")
    rng = np.random.default_rng(16)
    h, w = size
    target, pixels = rng.random((2, h, w, 3), dtype=np.float32)
    sample = _native.patch_sampler(target, pixels)
    assert sample is not None
    for x, y in [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1), (w // 2, h // 2)]:
        for steps in ([1], [1, 24], [1, 4, 8], [1, 7, 13, 24]):
            np.testing.assert_array_equal(
                sample(x, y, steps), learned._patches(target, pixels, x, y, steps)
            )
        pixels[y, x] = target[y, x] + np.float32(1e-4)
        np.testing.assert_array_equal(
            sample(x, y, [24]), learned._patches(target, pixels, x, y, [24])
        )
        pixels[y, x] = target[y, x]
        np.testing.assert_array_equal(sample(x, y, [1]), np.zeros((1, 81), "f"))
    if w > 1:
        assert _native.patch_sampler(target[:, ::2], pixels[:, ::2]) is None


@pytest.mark.skipif(not _native.LIBRARY.is_file(), reason="optional local Rust build")
def test_native_compositing_preserves_partial_tiles_and_accumulation(monkeypatch):
    monkeypatch.setenv("SPLATTHIS_NATIVE", "1")
    rng = np.random.default_rng(123)
    p = rng.random((12, 9), dtype=np.float32)
    p[:, :4] *= (21, 19, 6, 8)
    p[:, 2:4] += 0.14
    boxes = np.tile([-4, -3, 25, 24], (len(p), 1))
    boxes[:3] = [[0, 0, 2, 2], [9, 9, 13, 22], [6, 0, 16, 13]]
    geom = np.column_stack((np.cos(p[:, 4]), np.sin(p[:, 4]), boxes)).astype("f")
    args = p, geom, np.arange(len(p))[::-1], (4, 3, 18, 17)
    img = rng.random((3, 19, 21), dtype=np.float32)[:, 3:17, 4:18]
    errors = rng.random((3, 3, 19, 21), dtype=np.float32)[:, :, 3:17, 4:18]
    # Force one full footprint per batch. Later batches need the accumulated
    # foreground and transmittance of the preceding shapes.
    monkeypatch.setattr(_native, "_TILE_PIXELS", 14 * 14)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for feature in (False, True):
            before = rng.random((len(p), 12, 9), dtype=np.float32)
            after = before.copy()
            image, signals = (img, errors) if feature else (None, None)
            expected = fast._sweep_numpy(
                *args, image, signals, before if feature else None
            )
            output = _native.composite(
                *args, image, signals, after if feature else None, fast._reduce
            )
            assert output is not None
            for a, b in zip((*output, after), (*expected, before), strict=True):
                np.testing.assert_array_equal(a, b)
    monkeypatch.setattr(_native, "_TILE_PIXELS", 100)
    assert _native.composite(*args, img, errors, after, fast._reduce) is None
