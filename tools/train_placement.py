"""Replay the frozen fitter to supervise placement choices before refinement."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from splatthis import fast, learned
from splatthis.storage import atomic_output_path

if __package__:
    from .early_placement import encode
    from .ellipse_value import Source
    from .train_ellipse_value import digest, sources
else:
    from early_placement import encode
    from ellipse_value import Source
    from train_ellipse_value import digest, sources


class Trace:
    """Keep the original winning fit and log every scale tried at that site."""

    def __init__(self, count):
        self.patches = np.zeros((count, 4, 81), "f")
        self.scale = np.zeros((count, 4), "f")
        self.gain = np.zeros((count, 4), "f")
        self.peak = np.zeros(count, "f")
        self.score = np.zeros(count, "f")

    def __call__(self, target, pixels, scores, errors, x, y, steps, n, model):
        patches = learned._patches(target, pixels, x, y, steps)
        predictions = np.tanh(learned.network(patches, model))
        h, w = target.shape[:2]
        proposals = learned._geometry(w, h, x, y, steps, predictions)
        fits = [learned._fit(target, pixels, p) for p in proposals]
        m = len(fits)
        self.patches[n, :m] = patches
        self.scale[n, :m] = steps
        self.gain[n, :m] = [f[0] for f in fits]
        self.peak[n] = errors[y, x]
        self.score[n] = scores[y // learned._BLOCK, x // learned._BLOCK]
        return max(fits, key=lambda f: f[0])


def replay(path, checksum, cache, out):
    dst = out / "traces" / f"{path.stem}.npz"
    scene = cache / "scenes" / dst.name
    labels = cache / "labels" / dst.name
    if dst.exists():
        with np.load(dst, allow_pickle=False) as t:
            if t["checksum"].item() != checksum or t["labels"].item() != digest(labels):
                raise ValueError(f"Incompatible trace {dst}")
        return dst
    with (
        np.load(scene, allow_pickle=False) as d,
        np.load(labels, allow_pickle=False) as a,
    ):
        if d["checksum"].item() != checksum or a["checksum"].item() != checksum:
            raise ValueError(f"Image hash mismatch for {path.name}")
        count = int(d["count"])
        src = Source.load(path)
        trace = Trace(count)
        if (
            int(a["count"]) != count
            or a["gain"].shape != (count,)
            or a["cost"].shape != (count,)
            or not np.all(a["cost"] > 0)
        ):
            raise ValueError(f"Incompatible labels for {path.name}")
        initial = src.place(cap=count, selector=trace)
        features = []
        fast.refine(initial, src.image, src.background, on_features=features.append)
        if len(initial) != count or not np.array_equal(features[0], d["x"][:, :107]):
            raise ValueError(f"Placement replay did not match {path.name}")
        with atomic_output_path(dst) as temp, temp.open("wb") as f:
            np.savez(
                f,
                checksum=checksum,
                labels=digest(labels),
                patches=trace.patches.astype("<f2"),
                scale=trace.scale,
                gain=trace.gain,
                peak=trace.peak,
                score=trace.score,
                utility=a["gain"] / a["cost"],
            )
    return dst


def collect(photos, cache, out):
    before = perf_counter()
    files = []
    for i, (path, checksum) in enumerate(sources(photos, "train"), 1):
        files.append(replay(path, checksum, cache, out))
        if i == 1 or i % 20 == 0:
            print(
                f"Matched {i} training traces in {perf_counter() - before:.2f} s",
                flush=True,
            )
    return files


def examples(files):
    inputs, prices, targets = [], [], []
    for file in files:
        with np.load(file, allow_pickle=False) as t:
            x = encode(t["patches"].astype("f"), t["scale"], t["peak"], t["score"])
            # Remove the predictable component of utility due to the tile's
            # current residual. Put it back when comparing new locations.
            value = np.arcsinh(100 * t["utility"] / np.maximum(t["score"], 1.0e-6))
            gain = t["gain"]
            valid = t["scale"] > 0
            maximum = np.where(valid, gain, -np.inf).max(axis=1, keepdims=True)
            relative = (gain - maximum) / np.maximum(
                maximum, 0.1 * t["peak"][:, None] + 1.0e-6
            )
            # If scales give similar gains, either is a good use of computation.
            weights = np.where(valid, np.exp(np.clip(8 * relative, -16, 0)), 0.0)
            inputs.append(x)
            targets.append(weights / weights.sum(axis=1, keepdims=True))
            prices.append(value.clip(-2, 6))
    return tuple(np.concatenate(a).astype("f") for a in (inputs, prices, targets))


def train(x, values, distribution, output, epochs=12, seed=421):
    import torch
    from torch import nn

    if (
        epochs < 1
        or not len(x)
        or x.shape != (len(x), 330)
        or values.shape != (len(x),)
        or distribution.shape != (len(x), 4)
        or not all(np.isfinite(a).all() for a in (x, values, distribution))
    ):
        raise ValueError("Expected finite examples and positive epochs")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 5),
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    losses = []
    features, utility, quality = map(torch.from_numpy, (x, values, distribution))
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(768):
            result = net(features[batch])
            error = nn.functional.smooth_l1_loss(result[:, 0], utility[batch], beta=0.6)
            loss = error + nn.functional.cross_entropy(result[:, 1:], quality[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(x))
        print(f"Epoch {epoch + 1} loss {losses[-1]:.5f}", flush=True)
    weights = dict(version=1)
    for i, layer in enumerate(net[::2], 1):
        weights["w" + str(i)] = layer.weight.detach().numpy().astype("<f2")
        weights["b" + str(i)] = layer.bias.detach().numpy().astype("<f2")
    if not all(np.isfinite(a).all() for a in weights.values()):
        raise ValueError("Non-finite model")
    with atomic_output_path(output) as temp, temp.open("wb") as f:
        np.savez(f, **weights)
    return losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    files = collect(args.photos, args.cache, args.out)
    x, v, q = examples(files)
    model = args.out / "placement.npz"
    losses = train(x, v, q, model, args.epochs)
    info = dict(
        photos=len(files),
        examples=len(x),
        losses=losses,
        bytes=model.stat().st_size,
        sha256=digest(model),
    )
    (args.out / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
