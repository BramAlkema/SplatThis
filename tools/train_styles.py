"""Learn the local cost of assigning shared ellipse styles on frozen training fits."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis.storage import atomic_output_path

if __package__:
    from . import ellipse_styles as styles
    from . import reuse_svgz, train_reuse
    from .train_ellipse_value import digest
else:
    import ellipse_styles as styles
    import reuse_svgz
    import train_reuse
    from train_ellipse_value import digest


def targets(delta, moments):
    """Approximate change in image error for each combination at this position."""
    h = moments[:, 2:9, 2:9]
    b = 0.25 * moments[:, 9, 2:] + 0.12 * moments[:, 10, 2:] + 0.08 * moments[:, 11, 2:]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        loss = np.sum(delta * (delta @ h - 2 * b[:, None]), axis=2)
    return np.arcsinh(100 * loss)


def examples(files, model):
    xx, yy = [], []
    for i, path in enumerate(files, 1):
        with np.load(path, allow_pickle=False) as d:
            p, x, score = d["p"], d["x"], d["score"]
            q = reuse_svgz.share(model, p, score, x)
            offers = styles.offers(q, styles.neighbors(q, score))
            delta = styles.changes(p, np.concatenate((q[:, None], offers), axis=1))
            z, _ = styles.features(p, x, score, delta)
            xx.append(z)
            yy.append(targets(delta, d["moments"]))
        if i % 50 == 0:
            print("Prepared", i, flush=True)
    return np.concatenate(xx), np.concatenate(yy)


def train(x, y, dest, epochs=12, seed=421):
    import torch
    from torch import nn

    if (
        epochs <= 0
        or not len(x)
        or y.shape != (len(y), 5)
        or x.shape != (y.size, styles.DIMS[0])
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Expected finite style decisions and positive epochs")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    mean = x.mean(axis=0, dtype=np.float64).astype("f")
    scale = x.std(axis=0, dtype=np.float64).clip(min=1.0e-5).astype("f")
    inputs = torch.from_numpy(np.clip((x - mean) / scale, -6, 6).reshape(len(y), 5, -1))
    truth = torch.from_numpy(y)
    layers = []
    for a, b in zip(styles.DIMS, styles.DIMS[1:]):
        if layers:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(a, b))
    net = nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    losses = []
    for epoch in range(epochs):
        total = 0.0
        for idx in torch.randperm(len(y)).split(512):
            pred = net(inputs[idx]).squeeze(-1)
            err = pred - truth[idx]
            # Both absolute cost and the change from keeping this shape matter.
            gap = err[:, 1:] - err[:, :1]
            loss = nn.functional.smooth_l1_loss(
                err, torch.zeros_like(err), beta=0.3
            ) + 0.5 * nn.functional.smooth_l1_loss(gap, torch.zeros_like(gap), beta=0.3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        losses.append(total / len(y))
        print("Epoch", epoch + 1, round(losses[-1], 5), flush=True)
    weights = dict(version=1, mean=mean, scale=scale)
    for i, layer in enumerate(net[::2]):
        weights[f"w{i}"] = layer.weight.detach().numpy().astype("<f2")
        weights[f"b{i}"] = layer.bias.detach().numpy().astype("<f2")
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite style weights")
    with atomic_output_path(dest) as tmp, tmp.open("wb") as f:
        np.savez(f, **weights)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("photos", "joint", "reuse", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    files = train_reuse.collect(args.photos, args.joint, args.reuse)
    start = perf_counter()
    checkpoint = args.reuse / "reuse.npz"
    x, y = examples(files, reuse_svgz.load_model(checkpoint))
    dest = args.out / "styles.npz"
    losses = train(x, y, dest, args.epochs)
    report = dict(
        joint_sha256=digest(args.joint),
        reuse_sha256=digest(checkpoint),
        photos=len(files),
        ellipses=len(y),
        examples=len(x),
        losses=losses,
        seconds=perf_counter() - start,
        sha256=digest(dest),
        bytes=dest.stat().st_size,
        seed=421,
    )
    (args.out / "training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    main()
