import numpy as np
import pytest
import torch

from splatthis.mlx_renderer import MlxBatchedGaussianRenderer
from splatthis.mlx_runtime import is_mlx_available, mx
from splatthis.renderer import GaussianRenderer

pytestmark = pytest.mark.skipif(
    not is_mlx_available(), reason="requires MLX on an available Metal device"
)


@pytest.mark.parametrize(
    "blend,space,count",
    [
        ("alpha-over", "linear", 1),
        ("alpha-over", "linear", 10),
        ("alpha-over", "srgb", 35),
        ("weighted", "linear", 10),
    ],
)
def test_mlx_pixels_and_gradients_match_torch(blend, space, count):
    # Dense overlapping ellipses, empty tiles, and a partial bottom-right tile.
    rng = np.random.default_rng(42)
    table = rng.uniform(0.1, 0.9, (count, 11)).astype(np.float32)
    table[:, :2] += [10, 11]
    table[:, 2:4] += [0.6, 0.2]
    table[-1, :2] = [32, 24]
    table[:, 10] = rng.permutation(count)
    options = dict(
        width=35,
        height=26,
        tile_size=8,
        blend_mode=blend,
        compositing_space=space,
        background_color=(0.2, 0.4, 0.8),
    )
    gpu = MlxBatchedGaussianRenderer(**options, batch_tile_count=3)
    plan = gpu.build_plan(table)
    if blend == "alpha-over" and count > 8:
        ids = np.concatenate([np.asarray(group) for group in plan.tile_groups])
        np.testing.assert_array_equal(
            np.sort(ids), np.arange(plan.tiles_x * plan.tiles_y)
        )

    scale = rng.normal(size=(26, 35, 3)).astype(np.float32)
    params = torch.tensor(table, requires_grad=True)
    expected = GaussianRenderer(**options)(params)
    (expected * torch.from_numpy(scale)).sum().backward()

    def render(values):
        return gpu.render(values, plan=plan)

    values = mx.array(table)
    actual = render(values)
    gradient = mx.grad(lambda t: mx.sum(render(t) * mx.array(scale)))(values)
    np.testing.assert_allclose(np.asarray(actual), expected.detach().numpy(), atol=2e-6)
    np.testing.assert_allclose(
        np.asarray(gradient), params.grad.numpy(), rtol=2e-4, atol=1e-5
    )
