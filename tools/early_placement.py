"""Experimental learned selection of locations and scales before ellipse fitting."""

import numpy as np

from splatthis import learned


def encode(patches, scale, peak, score):
    """Four aligned residual patches plus pixel, tile and scale information."""
    peak = np.maximum(peak, 1.0e-6)
    return np.column_stack(
        (
            patches.reshape(len(peak), -1),
            scale / 24.0,
            np.log(peak) * 0.5,
            score / peak / 64.0,
        )
    ).astype(np.float32, copy=False)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        if data["version"].item() != 1:
            raise ValueError("Unsupported placement weights")
        layers = []
        for i, (ins, outs) in enumerate(((330, 64), (64, 32), (32, 5)), 1):
            w, b = data[f"w{i}"].astype("f"), data[f"b{i}"].astype("f")
            if (
                w.shape != (outs, ins)
                or b.shape != (outs,)
                or not np.isfinite(w).all()
                or not np.isfinite(b).all()
            ):
                raise ValueError("Invalid placement weights")
            layers.append((w, b))
        return tuple(layers)


def patches_for(target, pixels, x, y, steps):
    """Vectorized equivalent of the frozen network's patch sampling."""
    h, w = target.shape[:2]
    offsets = np.outer(steps, learned._PATCH)
    xs = (x[:, None, None, None] + offsets[None, :, None, :]).clip(0, w - 1)
    ys = (y[:, None, None, None] + offsets[None, :, :, None]).clip(0, h - 1)
    center = target[y, x] - pixels[y, x]
    sampled = target[ys, xs] - pixels[ys, xs]
    peak = np.einsum("ic,ic->i", center, center)
    raw = np.einsum("i...c,ic->i...", sampled, center)
    p = raw.reshape(len(x), len(steps), 81) / np.maximum(peak, 1.0e-5)[:, None, None]
    return np.clip(p, -1.5, 1.5), peak


class Selector:
    """Shortlist candidate tiles and scales before expensive footprint solves."""

    def __init__(self, layers, *, weight=0.6, scales=2, batch=16, record=None):
        if not (1 <= scales <= 4 and batch >= 1 and np.isfinite(weight)):
            raise ValueError("Invalid placement settings")
        self.layers = layers
        self.weight = weight
        self.scales = scales
        self.batch = batch
        self.record = record
        self.reset()

    def reset(self):
        self._score = None
        self.queue = []
        self.fits = 0
        self.rounds = 0
        self.stale = 0

    def plan(self, target, pixels, scores, errors, steps, model):
        block = learned._BLOCK
        size = min(self.batch * 2, scores.size)
        tile = np.argpartition(scores.ravel(), -size)[-size:]
        tile = tile[scores.ravel()[tile] > 0]
        if not len(tile):
            return
        by, bx = np.divmod(tile, scores.shape[1])
        cells = errors.reshape(scores.shape[0], block, scores.shape[1], block)
        peaks = cells[by, :, bx, :].reshape(len(tile), -1).argmax(axis=1)
        y, x = by * block + peaks // block, bx * block + peaks % block
        p, peak = patches_for(target, pixels, x, y, steps)
        total = scores.ravel()[tile]
        inputs = None
        if self.layers is None:
            # Control: same batches, highest residuals and smallest scales.
            result = np.zeros((len(tile), 5), "f")
        else:
            patches = np.zeros((len(tile), 4, 81), "f")
            patches[:, : len(steps)] = p
            scale = np.zeros((len(tile), 4), "f")
            scale[:, : len(steps)] = steps
            inputs = encode(patches, scale, peak, total)
            result = learned.network(inputs, self.layers)
        utility = np.log(np.maximum(total, 1.0e-10)) + self.weight * result[:, 0]
        ordered = np.argsort(-utility, kind="stable")[: self.batch]
        keep = np.argsort(-result[ordered, 1 : len(steps) + 1], axis=1, kind="stable")[
            :, : self.scales
        ]
        choices = p[ordered[:, None], keep].reshape(-1, 81)
        guesses = np.tanh(learned.network(choices, model)).reshape(len(ordered), -1, 5)
        sizes = np.asarray(steps)[keep].tolist()
        self.queue = [
            (int(tile[i]), total[i], int(x[i]), int(y[i]), sizes[k], guesses[k], i)
            for k, i in reversed(list(enumerate(ordered)))
        ]
        if self.record is not None:
            self.batch_inputs, self.batch_outputs = inputs, result
        self.rounds += 1

    def __call__(self, target, pixels, scores, errors, x, y, steps, n, model):
        if n == 0:
            self.reset()
            self._score = learned._scorer(target, pixels)
        # The earliest ellipses often change most of the canvas.
        if n >= 16:
            while True:
                if not self.queue:
                    self.plan(target, pixels, scores, errors, steps, model)
                if not self.queue:
                    break
                index, old, x1, y1, sizes, guesses, i = self.queue.pop()
                if scores.flat[index] != old:
                    self.stale += 1
                    continue
                h, w = target.shape[:2]
                candidates = learned._geometry(w, h, x1, y1, sizes, guesses)
                best = self._score(candidates)
                self.fits += len(sizes)
                if best[0] > 0:
                    if self.record is not None and self.batch_inputs is not None:
                        self.record(n, self.batch_inputs[i], self.batch_outputs[i])
                    return best
                break
        candidates = learned._proposals(target, pixels, x, y, steps, True, model)
        self.fits += len(steps)
        return self._score(candidates)
