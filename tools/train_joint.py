"""Fine-tune a connected placement, correction and pruning network on rendered patches."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from splatthis import fast, learned
from splatthis.storage import atomic_output_path

if __package__:
    from .early_placement import load_model
    from .ellipse_value import load_weights
    from .joint_data import collect
    from .joint_svgz import SIZES, budget
    from .train_ellipse_value import digest, sources
else:
    from early_placement import load_model
    from ellipse_value import load_weights
    from joint_data import collect
    from joint_svgz import SIZES, budget
    from train_ellipse_value import digest, sources


def initialize(dims, weights):
    layers = []
    for i, ((a, b), (w, bias)) in enumerate(
        zip(zip(dims, dims[1:]), weights, strict=True)
    ):
        if i:
            layers.append(nn.ReLU())
        layer = nn.Linear(a, b)
        with torch.no_grad():
            layer.weight.zero_()
            layer.weight[:, : w.shape[1]].copy_(torch.tensor(w))
            layer.bias.copy_(torch.tensor(bias))
        layers.append(layer)
    return nn.Sequential(*layers)


def update(p, step, grid):
    w, h = grid
    du, dv, _, _, angle, da = step.T[:6]
    x, y, a, b, theta = p.T[:5]
    c, s = theta.cos(), theta.sin()
    shifts = torch.stack(
        (
            (x + c * a * du - s * b * dv).clamp(0, w - 1),
            (y + s * a * du + c * b * dv).clamp(0, h - 1),
        ),
        1,
    )
    axes = (p[:, 2:4] * step[:, 2:4].exp()).clamp(0.14, max(w, h))
    turn = theta + angle / (a / b - b / a).abs().clamp_min(1.0)
    depth = (p[:, 8] * da.exp()).clamp_max(1)
    color = (p[:, 5:8] + step[:, 6:]).clamp(0, 1)
    return torch.cat((shifts, axes, turn[:, None], color, depth[:, None]), 1)


class Joint(nn.Module):
    def __init__(self, placement, ranker):
        super().__init__()
        self.place = initialize(SIZES["place"], placement)
        self.refine = initialize(
            SIZES["refine"], learned.load_model("refine.f16", (107, 216, 216, 9))
        )
        self.rank = initialize(
            SIZES["rank"], [(ranker[f"w{i}"], ranker[f"b{i}"]) for i in (1, 2, 3)]
        )
        self.register_buffer("mean", torch.tensor(ranker["mean"]))
        self.register_buffer("scale", torch.tensor(ranker["scale"]))
        self.register_buffer("units", torch.tensor(fast._SCALE))

    def forward(self, d, level):
        x, p, early = d["x"], d["p"], d["early"]
        w, h = d["grid"]
        cond = x.new_full((len(p), 1), level)
        signals = self.place(torch.cat((early, cond), 1)) * d["selected"]
        context = torch.cat(((signals * 0.5).tanh(), cond), 1)
        change = self.refine(torch.cat((x, context), 1))
        q = update(p, self.units * (change + d["base"]).tanh(), d["grid"])
        extra = torch.cat(
            (
                q[:, :1] / w,
                q[:, 1:2] / h,
                q[:, 2:4].log(),
                (q[:, 4:5] * 2).sin(),
                (q[:, 4:5] * 2).cos(),
                q[:, 5:],
            ),
            1,
        )
        features = ((torch.cat((x, extra), 1) - self.mean) / self.scale).clamp(-6, 6)
        scores = self.rank(torch.cat((features, context), 1)).squeeze(1)
        return q, scores, signals

    def save(self, path):
        data = dict(version=1, mean=self.mean.numpy(), scale=self.scale.numpy())
        for name in SIZES:
            for i, layer in enumerate(getattr(self, name)[::2]):
                for k, param in (("w", layer.weight), ("b", layer.bias)):
                    data[f"{name}_{k}{i}"] = param.detach().numpy().astype("<f2")
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Non-finite model")
        with atomic_output_path(path) as tmp, tmp.open("wb") as f:
            np.savez(f, **data)


def keep(scores, k, temperature=0.09):
    """Hard top-k in the forward pass, a smooth fixed-count gradient backwards."""
    if not 1 <= k <= len(scores):
        raise ValueError("Invalid keep count")
    if k == len(scores):
        return torch.ones_like(scores)
    with torch.no_grad():
        order = torch.argsort(scores, descending=True, stable=True)
        mid = (scores[order[k - 1]] + scores[order[k]]) * 0.5
        hard = torch.zeros_like(scores)
        hard[order[:k]] = 1
        prob = ((scores - mid) / temperature).sigmoid()
        slope = prob * (1 - prob) / temperature
    # Subtract the slope-weighted mean to leave the sum of gates unchanged.
    delta = scores - scores.detach()
    return hard + slope * (
        delta - (slope * delta).sum() / slope.sum().clamp_min(1.0e-8)
    )


def render(q, gates, ids, xs, ys, bg):
    """Composite in front-to-back order, using only nearby ellipses per patch."""
    valid = ids >= 0
    idx = ids.clamp_min(0).long()
    x, y, a, b, theta = q.T[:5]
    c, s = theta.cos(), theta.sin()
    packed = torch.stack((x, y, c / a, s / a, c / b, s / b, q[:, 8] * gates), 1)
    px, py, ci, si, cj, sj, depth = packed[idx][:, None].unbind(-1)
    dx, dy = xs[:, :, None] - px, ys[:, :, None] - py
    r = (dx * ci + dy * si).square() + (dy * cj - dx * sj).square()
    d = (-0.5 * r).exp() * depth * valid[:, None]
    trans = (-d.cumsum(dim=-1)).exp()
    weights = torch.cat(
        (1 - trans[:, :, :1], trans[:, :, :-1] - trans[:, :, 1:]), dim=-1
    )
    return torch.bmm(weights, q[idx, 5:8]) + bg * trans[:, :, -1:]


def loss(net, d, limit):
    k = int(round(np.interp(limit, d["sizes"], d["counts"])))
    q, scores, signals = net(d, budget(limit, len(d["p"])))
    pick = torch.randint(len(d["ids"]), (48,))
    ids = d["ids"][pick]
    ids = ids[:, : max(1, int((ids >= 0).sum(1).max()))]
    pred = render(q, keep(scores, k), ids, d["xs"][pick], d["ys"][pick], d["bg"])
    target = d["target"][pick]
    u, m = pred.mean(1), target.mean(1)
    a, b = pred - u[:, None], target - m[:, None]
    cs = (2 * (a * b).mean(1) + 0.0009) / ((a * a + b * b).mean(1) + 0.0009)
    lum = (2 * u * m + 0.0001) / (u * u + m * m + 0.0001)
    error = pred - target
    mse = error.square().mean()
    normal = mse.detach() + 0.0006
    image = (
        1
        - (cs * lum).mean()
        + 0.30 * mse / normal
        + 0.12 * error.abs().mean() / normal.sqrt()
    )
    # Limit drift away from the policy that generated this discrete replay.
    stability = (
        0.012 * (signals - d["teacher"]).square().mean()
        + 1.0 * (scores - d["scores"]).square().mean()
    )
    return image + stability


def read(path):
    with np.load(path, allow_pickle=False) as data:
        d = {
            k: torch.from_numpy(data[k])
            for k in (
                "x",
                "p",
                "base",
                "early",
                "teacher",
                "scores",
                "ids",
                "xs",
                "ys",
                "target",
                "bg",
            )
        }
        d.update(
            grid=tuple(data["grid"].tolist()),
            sizes=data["sizes"],
            counts=data["counts"],
        )
    d["selected"] = d["early"].ne(0).any(1, keepdim=True)
    return d


def train(files, placement, ranker, out, epochs, seed=421):
    if epochs < 1 or not files:
        raise ValueError("Expected scenes and positive epochs")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Joint(load_model(placement), load_weights(ranker))
    scenes = [read(path) for path in files]
    start = perf_counter()
    rates = (0.00012, 0.00055, 0.00025)
    opt = torch.optim.AdamW(
        [
            dict(params=getattr(net, name).parameters(), lr=lr)
            for name, lr in zip(SIZES, rates, strict=True)
        ],
        weight_decay=0.001,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, len(files) * epochs, eta_min=0.00001
    )
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for i in rng.permutation(len(files)):
            limit = int(rng.integers(6000, 15501))
            opt.zero_grad(set_to_none=True)
            value = loss(net, scenes[i], limit)
            value.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.15, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += value.item()
        losses.append(total / len(files))
        print(
            "Epoch",
            epoch + 1,
            round(losses[-1], 6),
            round(perf_counter() - start, 2),
            flush=True,
        )
    model = out / "joint.npz"
    net.save(model)
    result = dict(
        photos=len(files),
        examples=sum(len(s["p"]) for s in scenes),
        epochs=epochs,
        seed=seed,
        placement_sha256=digest(placement),
        ranker_sha256=digest(ranker),
        seconds=perf_counter() - start,
        losses=losses,
        bytes=model.stat().st_size,
        sha256=digest(model),
    )
    (out / "training.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "placement", "ranker", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    collect(args.photos, args.placement, args.ranker, args.out)
    files = [
        args.out / "scenes" / (p.stem + ".npz")
        for p, _ in sources(args.photos, "train")
    ]
    train(files, args.placement, args.ranker, args.out, args.epochs)


if __name__ == "__main__":
    main()
