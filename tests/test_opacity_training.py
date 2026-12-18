"""Small deterministic tests for the separate compression experiment."""

from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

tool = run_path(str(Path(__file__).parents[1] / "tools/train_opacity.py"))


def test_codebook_preserves_saturation_and_improves_quantization():
    x = np.array([0.78, 0.79, 0.80, 0.85, 0.85, 0.871, 0.91, 0.93, 0.99, 1.0, 1.0, 1.0])
    initial, fitted = tool["train"](x, 4)
    assert fitted.dtype == np.float32 and len(fitted) == 4
    assert fitted[-1] == 1 and np.all(np.diff(fitted) > 0)

    def mse(table):
        y = table[tool["nearest"](x, table)]
        return np.mean((x - y) ** 2)

    assert mse(fitted) < mse(initial)
    assert np.array_equal(tool["train"](x, 4)[1], fitted)


@pytest.mark.parametrize("bad", [[], [-0.2], [1.2], [np.nan]])
def test_opacity_training_rejects_bad_inputs(bad):
    with pytest.raises(ValueError):
        tool["train"](np.array(bad), 16)
