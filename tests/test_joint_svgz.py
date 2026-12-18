"""Numerical and export checks for byte-conditioned placement and selection."""

import numpy as np
import pytest
import torch
from PIL import Image

from splatthis import fast, learned
from tools import joint_data, joint_svgz, train_joint
from tools.benchmark_ellipse_value import verify
from tools.early_placement import Selector
from tools.ellipse_value import Source, parameters


def test_keep_count_and_surrogate_gradient():
    scores = torch.tensor([0.4, 0.1, 0.4, 0.2, 0.9], requires_grad=True)
    mask = train_joint.keep(scores, 2)
    torch.testing.assert_close(mask, torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0]))
    (mask * torch.arange(5)).sum().backward()
    assert scores.grad.abs().max().item() > 0
    assert abs(scores.grad.sum().item()) < 1.0e-5
    assert train_joint.keep(scores, 5).sum() == 5
    with pytest.raises(ValueError):
        train_joint.keep(scores, 0)


def test_compositing_and_omission_in_drawing_order():
    # A red ellipse behind a blue one, both centered on the sample pixel.
    p = torch.tensor(
        [
            [3.0, 3.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.5],
            [3.0, 3.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
        ]
    )
    ids = torch.tensor([[1, 0, -1]])
    x = torch.full((1, 1), 3.0)
    bg = torch.tensor([0.0, 1.0, 0.0])
    gates = torch.ones(2, requires_grad=True)
    image = train_joint.render(p, gates, ids, x, x, bg)
    t = torch.exp(torch.tensor(-1.0))
    u = torch.exp(torch.tensor(-0.5))
    torch.testing.assert_close(image[0, 0], torch.stack((t * (1 - u), t * u, 1 - t)))
    image[0, 0, 0].backward()
    assert gates.grad[0] > 0 > gates.grad[1]
    result = train_joint.render(p, torch.tensor([1.0, 0.0]), ids, x, x, bg)
    torch.testing.assert_close(result[0, 0], torch.tensor([1 - u, u, 0.0]))
    blank = train_joint.render(p, torch.ones(2), ids * 0 - 1, x, x, bg)
    torch.testing.assert_close(blank[0, 0], bg)


def initial_weights():
    rng = np.random.default_rng(42)

    def layers(dims):
        return tuple(
            (
                rng.normal(0, 0.04, (b, a)).astype("f"),
                rng.normal(0, 0.02, b).astype("f"),
            )
            for a, b in zip(dims, dims[1:])
        )

    placement = layers((330, 64, 32, 5))
    ranker = dict(mean=np.zeros(117, "f"), scale=np.ones(117, "f"))
    for i, (w, b) in enumerate(layers((117, 48, 16, 1)), 1):
        ranker[f"w{i}"], ranker[f"b{i}"] = w, b
    return placement, ranker


def test_recording_placement_and_refinement_order():
    rng = np.random.default_rng(87)
    src = Source((107, 71), rng.random((71, 107, 3), dtype="f"), np.full(3, 0.5, "f"))
    placement, _ = initial_weights()
    recorded = {}

    def log(i, x, y):
        recorded[i] = (x, y)

    init = src.place(cap=64, selector=Selector(placement, record=log))
    assert src.svg(init) == src.svg(src.place(cap=64, selector=Selector(placement)))
    assert recorded and min(recorded) >= 16 and max(recorded) < 64
    for x, y in recorded.values():
        np.testing.assert_allclose(
            learned.network(x[None], placement)[0], y, atol=1.0e-6
        )
    x, base = joint_svgz.systems(src, parameters(init))
    inputs = []
    fast.refine(init, src.image, src.background, on_features=inputs.append)
    np.testing.assert_array_equal(x, inputs[0])
    assert base.shape == (64, 9)


def test_joint_training_inference_and_byte_limit(tmp_path):
    path = tmp_path / "photo.png"
    Image.fromarray(
        np.random.default_rng(5).integers(0, 256, (69, 105, 3), dtype=np.uint8)
    ).save(path)
    placement, ranker = initial_weights()
    cached = joint_data.prepare(path, joint_data.digest(path), placement, ranker, 96)
    np.savez(tmp_path / "cache.npz", **cached)
    data = train_joint.read(tmp_path / "cache.npz")
    net = train_joint.Joint(placement, ranker)
    torch.manual_seed(421)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        loss = train_joint.loss(net, data, 1700)
        loss.backward()
        opt.step()
    for part in (net.place, net.refine, net.rank):
        assert torch.isfinite(part[0].weight.grad).all()
        assert part[0].weight.grad.abs().sum() > 0
        assert part[0].weight[:, -1].abs().sum() > 0
    filepath = tmp_path / "joint.npz"
    net.save(filepath)
    model = joint_svgz.load_model(filepath)
    # Compare identical half-precision parameters in both implementations.
    with torch.no_grad():
        for param in net.parameters():
            param.copy_(param.half().float())
        q, score, signals = net(data, 0.3)
    predicted = learned.network(
        np.column_stack((cached["early"], np.full(96, 0.3, "f"))), model.place
    )
    predicted[~cached["early"].any(axis=1)] = 0
    np.testing.assert_allclose(predicted, signals.numpy(), atol=1.0e-5)
    params, values = joint_svgz.finish(
        model, cached["p"], cached["x"], cached["base"], predicted, 0.3, data["grid"]
    )
    np.testing.assert_allclose(params, q.numpy(), atol=2.0e-5)
    np.testing.assert_allclose(values, score.numpy(), atol=2.0e-5)
    dest = tmp_path / "out.svgz"
    row = joint_svgz.convert(path, dest, model, 96, 1700)
    assert 0 < row["kept"] < 96 and row["bytes"] == dest.stat().st_size <= 1700
    verify(dest.read_bytes(), row["kept"], (105, 69))
    saved = dest.read_bytes()
    with pytest.raises(ValueError, match="Too few bytes"):
        joint_svgz.convert(path, dest, model, 96, 1)
    assert saved == dest.read_bytes()
    with np.load(filepath) as z:
        corrupt = dict(z)
    corrupt["place_w0"][0, 0] = np.nan
    np.savez(filepath, **corrupt)
    with pytest.raises(ValueError, match="Invalid joint weight"):
        joint_svgz.load_model(filepath)


def test_budget_uses_rate():
    assert joint_svgz.budget(8000, 640) == joint_svgz.budget(25000, 2000)
    assert joint_svgz.budget(8000, 640) < joint_svgz.budget(12000, 640)
    with pytest.raises(ValueError):
        joint_svgz.budget(0, 1)
