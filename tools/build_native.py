"""Build and check the optional local Rust kernels without any Cargo dependencies."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from splatthis import _native, fast, learned


def verify(path):
    """Catch incompatible libm/NumPy rounding before enabling a local build."""
    _native.LIBRARY = path
    os.environ["SPLATTHIS_NATIVE"] = "1"
    rng = np.random.default_rng(42)
    target, pixels = rng.random((2, 45, 59, 3), dtype=np.float32)

    def rejected(proposals):
        raise RuntimeError("The native scorer unexpectedly declined a test footprint")

    sample = _native.patch_sampler(target, pixels)
    if sample is None:
        raise RuntimeError("The native patch sampler is unavailable")
    run = _native.scorer(target, pixels, rejected)
    for count in (1, 2, 3, 4):
        for _ in range(32):
            x, y = map(int, rng.integers([59, 45]))
            steps = [1, 4, 12, 24][:count]
            np.testing.assert_array_equal(
                sample(x, y, steps), learned._patches(target, pixels, x, y, steps)
            )
            batch = rng.uniform(
                [0, 0, 0.14, 0.14, -1.6], [58, 44, 24, 24, 1.6], (count, 5)
            ).tolist()
            expected = max(
                (learned._fit(target, pixels, g) for g in batch), key=lambda f: f[0]
            )
            actual = run(batch)
            if (
                actual[1] != expected[1]
                or actual[3:5] != expected[3:5]
                or not np.array_equal(actual[2], expected[2])
                or not np.array_equal(actual[5], expected[5])
                or not np.isclose(actual[0], expected[0], rtol=1e-12, atol=1e-12)
            ):
                raise RuntimeError(
                    "Rust and NumPy arithmetic differ on this system. Keep the NumPy scorer."
                )

    # Compare composited pixels, transmittance and the correction inputs.
    p = rng.random((32, 9), dtype=np.float32)
    p[:, :4] *= (59, 45, 10, 10)
    p[:, 2:4] += 0.14
    boxes = np.tile([0, 0, 59, 45], (len(p), 1))
    geom = np.column_stack((np.cos(p[:, 4]), np.sin(p[:, 4]), boxes)).astype("f")
    args = (p, geom, np.arange(len(p)), (2, 1, 57, 44))
    img = np.moveaxis(target, 2, 0)[:, 1:44, 2:57]
    errors = rng.random((3, *img.shape), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for features in (False, True):
            expected = np.zeros((len(p), 12, 9), np.float32)
            actual = expected.copy()
            image, signals = (img, errors) if features else (None, None)
            reference = fast._sweep_numpy(
                *args, image, signals, expected if features else None
            )
            result = _native.composite(
                *args, image, signals, actual if features else None, fast._reduce
            )
            if result is None:
                raise RuntimeError("The native compositor declined a test tile")
            for a, b in zip((*reference, expected), (*result, actual), strict=True):
                np.testing.assert_array_equal(a, b)


def main():
    source = Path(__file__).resolve().parents[1] / "native" / "fit.rs"
    compiler = (
        os.environ.get("RUSTC")
        or shutil.which("rustc")
        or Path.home() / ".cargo/bin/rustc"
    )
    dest = _native.LIBRARY
    if dest.parent.resolve() != source.parents[1] / "src/splatthis":
        raise SystemExit("Install this checkout in editable mode before building.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        library = Path(temp) / dest.name
        subprocess.run(
            [
                compiler,
                "--edition=2021",
                "--crate-type=cdylib",
                "-O",
                source,
                "-o",
                library,
            ],
            check=True,
        )
        verify(library)
        library.replace(dest)
    print(
        f"Verified 128 patch and scoring batches and both compositing passes. Enabled {dest} for new processes."
    )


if __name__ == "__main__":
    main()
