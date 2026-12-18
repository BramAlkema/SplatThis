"""Collect, label and train an SVGZ ellipse ranking model on BSDS500."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis.storage import atomic_output_path

if __package__:
    from .ellipse_dataset import digest
    from .ellipse_value import Source, proposals
else:
    from ellipse_dataset import digest
    from ellipse_value import Source, proposals


def sources(photos, split):
    groups = json.loads((photos / "split.json").read_text())
    hashes = [v for group in groups.values() for v in group.values()]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate photograph across partitions")
    for name, checksum in sorted(groups[split].items()):
        path = photos / split / name
        if digest(path) != checksum:
            raise ValueError(f"Image hash changed for {name}")
        yield path, checksum


def cache_scene(path, checksum, out, count):
    dest = out / (path.stem + ".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as d:
            if d["checksum"].item() != checksum or d["count"].item() != count:
                raise ValueError(f"Incompatible scene cache {dest}")
        return
    src = Source.load(path)
    shapes, params, features = proposals(src, count)
    svg = src.svg(shapes)
    with atomic_output_path(dest) as tmp, tmp.open("wb") as f:
        np.savez(
            f,
            params=params,
            x=features,
            background=src.background,
            svg=svg,
            checksum=checksum,
            count=count,
        )


def collect(photos, out, count):
    start = perf_counter()
    for i, (path, checksum) in enumerate(sources(photos, "train"), 1):
        cache_scene(path, checksum, out / "scenes", count)
        if i % 10 == 0 or i == 1:
            print(f"{i} training scenes in {perf_counter() - start:.1f} s", flush=True)


def rank(values):
    order = np.argsort(values, kind="stable")
    result = np.empty(len(order), dtype=np.float32)
    result[order] = np.linspace(-1.0, 1.0, len(order), dtype=np.float32)
    return result


def examples(photos, out, count):
    if __package__:
        from .ellipse_labels import label_archive
    else:
        from ellipse_labels import label_archive
    xs, ys = [], []
    for i, (path, checksum) in enumerate(sources(photos, "train"), 1):
        label_archive(path, checksum, out, count)
        with (
            np.load(out / "scenes" / (path.stem + ".npz")) as scene,
            np.load(out / "labels" / (path.stem + ".npz")) as data,
        ):
            xs.append(scene["x"])
            ys.append(rank(data["gain"] / data["cost"]))
        if i % 25 == 0:
            print(f"{i} labelled images", flush=True)
    return np.stack(xs), np.stack(ys)


def train(x, y, output, epochs=15, seed=421):
    """Fit a relative utility score with within-photo pairwise comparisons."""
    import torch
    from torch import nn

    if (
        epochs < 1
        or x.shape[:2] != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid training examples or epoch count")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mean = x.mean(axis=(0, 1), dtype=np.float64).astype("f")
    scale = x.std(axis=(0, 1), dtype=np.float64).clip(min=1e-4).astype("f")
    features = torch.from_numpy(np.clip((x - mean) / scale, -6, 6))
    targets = torch.from_numpy(y)
    net = nn.Sequential(
        nn.Linear(x.shape[2], 48),
        nn.ReLU(),
        nn.Linear(48, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    losses = []
    for epoch in range(epochs):
        loss_sum = 0.0
        for batch in torch.randperm(len(x)).split(4):
            scores = net(features[batch]).squeeze(-1)
            truth = targets[batch]
            other = torch.randperm(scores.shape[1])
            gap = scores - scores[:, other]
            direction = torch.sign(truth - truth[:, other])
            loss = (scores - truth).square().mean() + 0.15 * nn.functional.softplus(
                -4 * direction * gap
            ).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        losses.append(loss_sum / len(x))
    weights = dict(version=1, mean=mean, scale=scale)
    for i, layer in enumerate(net[::2], 1):
        weights["w" + str(i)] = layer.weight.detach().numpy().astype("<f2")
        weights["b" + str(i)] = layer.bias.detach().numpy().astype("<f2")
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite model")
    with atomic_output_path(output) as tmp, tmp.open("wb") as f:
        np.savez(f, **weights)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--splats", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    start = perf_counter()
    collect(args.photos, args.out, args.splats)
    x, y = examples(args.photos, args.out, args.splats)
    model = args.out / "model.npz"
    losses = train(x, y, model, args.epochs)
    report = dict(
        images=len(x),
        examples=y.size,
        epochs=args.epochs,
        seed=421,
        loss=losses,
        sha256=digest(model),
        bytes=model.stat().st_size,
        elapsed_including_cache_reads=perf_counter() - start,
    )
    (args.out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
