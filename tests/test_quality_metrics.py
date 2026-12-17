import numpy as np
import pytest

from splatthis.io import _global_ssim, _windowed_ssim


def _reference_ssim(left, right):
    """Direct definition using all overlapping, reflected windows."""
    window = min(7, *left.shape[:2])
    if window < 3:
        return _global_ssim(left, right)
    if window % 2 == 0:
        window -= 1

    def windows(image):
        pad = window // 2
        padding = [(pad, pad), (pad, pad)] + [(0, 0)] * (image.ndim - 2)
        return np.lib.stride_tricks.sliding_window_view(
            np.pad(image, padding, mode="reflect"), (window, window), axis=(0, 1)
        )

    x, y = windows(left), windows(right)
    axes = (-2, -1)
    u, v = x.mean(axis=axes, keepdims=True), y.mean(axis=axes, keepdims=True)
    dx, dy = x - u, y - v
    luminance = (2 * u * v + 0.01**2) / (u**2 + v**2 + 0.01**2)
    structure = (2 * (dx * dy).mean(axis=axes) + 0.03**2) / (
        (dx**2).mean(axis=axes) + (dy**2).mean(axis=axes) + 0.03**2
    )
    return (luminance[..., 0, 0] * structure).mean()


@pytest.mark.parametrize("shape", [(2, 8, 3), (3, 5), (6, 8, 3), (19, 13, 3)])
def test_windowed_ssim_matches_reflected_windows(shape):
    rng = np.random.default_rng(42)
    left = rng.random(shape, dtype=np.float32)
    right = rng.random(shape, dtype=np.float32)[:, ::-1]
    assert _windowed_ssim(left, right) == pytest.approx(
        _reference_ssim(left, right), abs=5e-7
    )
    assert _windowed_ssim(left, left) == pytest.approx(1.0, abs=1e-7)


def test_windowed_ssim_preserves_low_contrast_and_border_detail():
    left = np.full((13, 11, 3), 0.999, dtype=np.float32)
    right = left.copy()
    right[0, :, 0] -= 0.01
    right[-1, -1] = 0.0
    assert _windowed_ssim(left, right) == pytest.approx(
        _reference_ssim(left, right), abs=5e-7
    )
