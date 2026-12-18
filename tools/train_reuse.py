"""Fit shared ellipse values and learn which combinations preserve the image."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis import fast
from splatthis.color import linear_to_srgb_float32
from splatthis.io import ELLIPSE_OVERLAP_BOOST
from splatthis.storage import atomic_output_path

if __package__:
    from . import joint_svgz
    from . import reuse_svgz as reuse
    from .train_ellipse_value import digest, sources
else:
    import joint_svgz
    import reuse_svgz as reuse
    from train_ellipse_value import digest, sources


def collect(photos, checkpoint, out):
    model = joint_svgz.load_model(checkpoint)
    version = digest(checkpoint)
    start = perf_counter()
    files = []
    for i, (path, checksum) in enumerate(sources(photos, "train"), 1):
        dest = out / "scenes" / (path.stem + ".npz")
        key = "1:" + checksum + ":" + version
        if dest.exists():
            with np.load(dest, allow_pickle=False) as data:
                if data["key"].item() != key:
                    raise ValueError(f"Stale reuse cache {dest}")
        else:
            src = joint_svgz.Source.load(path)
            limit = (8000, 12000, 16000)[int(checksum[:8], 16) % 3]
            q, score, x = joint_svgz.candidates(
                src, model, 640, joint_svgz.budget(limit, 640)
            )
            # Derivatives at the final unquantized scene, in placement order.
            moments = fast._moments(
                q[::-1], linear_to_srgb_float32(src.background), src.image
            )[::-1]
            with atomic_output_path(dest) as tmp, tmp.open("wb") as f:
                np.savez(f, key=key, p=q, score=score, x=x, moments=moments)
        files.append(dest)
        if i == 1 or i % 20 == 0:
            print("Replayed", i, round(perf_counter() - start, 2), flush=True)
    return files


def lloyd(values, weight, levels, *, period=None, fixed_last=False):
    """Weighted one-dimensional Lloyd updates, including periodic orientations."""
    levels = levels.copy()
    for _ in range(24):
        edges = (levels[1:] + levels[:-1]) * 0.5
        if period is not None:
            start = (levels[0] + levels[-1] - period) * 0.5
            values = (values - start) % period + start
        group = np.searchsorted(edges, values)
        denom = np.bincount(group, weights=weight, minlength=len(levels))
        sums = np.bincount(group, weights=values * weight, minlength=len(levels))
        update = np.divide(sums, denom, out=levels.copy(), where=denom > 0)
        if fixed_last:
            update[-1] = levels[-1]
        if np.max(abs(levels - update)) < 1.0e-6:
            break
        levels = update
    if period is not None:
        levels = np.sort(levels % period)
    return levels.astype("f")


def fit_levels(p):
    area = np.sqrt(p[:, 2] * p[:, 3])
    sizes = lloyd(
        np.log(p[:, 2:4].ravel()),
        np.repeat(area, 2),
        np.linspace(np.log(0.14), np.log(94.0), 72),
    )
    anisotropy = abs(p[:, 2] / p[:, 3] - p[:, 3] / p[:, 2])
    angles = lloyd(
        p[:, 4] % np.pi,
        area * anisotropy.clip(0, 8) ** 2,
        np.linspace(0, np.pi, 72, endpoint=False),
        period=np.pi,
    )
    opacity = lloyd(p[:, 8], area, np.linspace(0.76, 1.0, 5), fixed_last=True)
    # Prefer short SVG literals. Train on the same representatives we emit.
    factor = 2.5 * ELLIPSE_OVERLAP_BOOST
    radii = np.exp(sizes) * factor
    radii = np.where(
        radii < 1.6, radii.round(2), np.where(radii < 16, radii.round(1), radii.round())
    )
    angles = np.radians(np.unique(np.degrees(angles).round() % 180))
    return reuse.Levels(np.unique(radii) / factor, angles, opacity)


def targets(p, moments, diff, penalty):
    """Local quadratic image-error estimates for all 32 joint choices."""
    # Parameter units in fast._moments are log axes, scaled turn, log depth, RGB.
    change = diff[:, reuse.BITS[:, reuse.GROUPS], np.arange(7)]
    aspect = np.maximum(1, abs(p[:, 2] / p[:, 3] - p[:, 3] / p[:, 2]))
    change[:, :, 2] *= aspect[:, None]
    change = change[:, :, [0, 1, 2, 6, 3, 4, 5]]
    h = moments[:, 2:9, 2:9]
    b = 0.36 * moments[:, 9, 2:] + 0.20 * moments[:, 10, 2:] + 0.10 * moments[:, 11, 2:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cost = np.sum(change * (change @ h - 2 * b[:, None, :]), axis=2)
    if not np.isfinite(cost).all():
        raise ValueError("Non-finite local cost")
    # Give each example comparable influence. Add a small price for switching
    # to less frequent values. This is a proxy for repetition in the gzip stream.
    span = np.maximum(cost.std(axis=1, keepdims=True), 1.0e-7)
    cost = (cost - cost.min(axis=1, keepdims=True)) / span
    cost += 0.12 * np.einsum("ij,kj->ik", penalty, reuse.BITS.astype("f"))
    return cost


def examples(files, levels):
    inputs, losses = [], []
    for file in files:
        with np.load(file, allow_pickle=False) as d:
            p = d["p"]
            _, diff, penalty, x = reuse.choices(p, d["score"], d["x"], levels)
            inputs.append(x)
            losses.append(targets(p, d["moments"], diff, penalty))
    return np.concatenate(inputs).astype("f"), np.concatenate(losses).astype("f")


def train(x, cost, levels, dest, epochs=20, seed=421):
    import torch
    from torch import nn

    if (
        epochs < 1
        or not len(x)
        or x.shape != (len(x), reuse.DIMS[0])
        or cost.shape != (len(x), 32)
        or not np.isfinite(x).all()
        or not np.isfinite(cost).all()
    ):
        raise ValueError("Invalid training examples or epochs")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mean = x.mean(axis=0, dtype=np.float64).astype("f")
    scale = x.std(axis=0, dtype=np.float64).clip(min=1.0e-5).astype("f")
    inputs = torch.from_numpy(np.clip((x - mean) / scale, -6, 6))
    target = torch.softmax(-torch.from_numpy(cost) / 0.32, dim=1)
    layers = []
    for a, b in zip(reuse.DIMS, reuse.DIMS[1:]):
        if layers:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    net = nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(x)).split(1024):
            pred = net(inputs[idx])
            loss = nn.functional.cross_entropy(pred, target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        losses.append(total / len(x))
        print("Epoch", epoch + 1, round(losses[-1], 5), flush=True)
    weights = dict(
        version=1,
        mean=mean,
        scale=scale,
        sizes=levels.sizes,
        angles=levels.angles,
        opacity=levels.opacity,
    )
    for i, layer in enumerate(net[::2]):
        weights[f"w{i}"] = layer.weight.detach().numpy().astype("<f2")
        weights[f"b{i}"] = layer.bias.detach().numpy().astype("<f2")
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite weights")
    with atomic_output_path(dest) as tmp, tmp.open("wb") as f:
        np.savez(f, **weights)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "joint", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    files = collect(args.photos, args.joint, args.out)
    start = perf_counter()
    params = []
    for file in files:
        with np.load(file, allow_pickle=False) as d:
            params.append(d["p"])
    levels = fit_levels(np.concatenate(params))
    x, cost = examples(files, levels)
    print("Prepared", len(x), "decisions", flush=True)
    dest = args.out / "reuse.npz"
    losses = train(x, cost, levels, dest, args.epochs)
    model = reuse.load_model(dest)
    labels = reuse.learned.network(
        np.clip((x - model.mean) / model.scale, -6, 6), model.layers
    ).argmax(axis=1)
    result = dict(
        photos=len(files),
        examples=len(x),
        losses=losses,
        seconds=perf_counter() - start,
        bytes=dest.stat().st_size,
        sha256=digest(dest),
        joint_sha256=digest(args.joint),
        seed=421,
        switches=reuse.BITS[labels].sum(axis=0).tolist(),
        mean_training_cost=float(cost[np.arange(len(x)), labels].mean()),
        nearest_training_cost=float(cost[:, 0].mean()),
    )
    (args.out / "training.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    main()
