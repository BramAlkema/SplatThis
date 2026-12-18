# Faster placement and refinement in a local checkout

The portable wheel uses NumPy. With an editable installation you can compile
Rust kernels to prepare placement inputs, score candidate ellipses and
composite the fast preset's tiles on the CPU. MLX selection stays independent.
An M5 can use these kernels and run the correction network on its GPU.
See [fast refinement](refinement.md) for running additional corrections
within a time budget and measuring the exported SVG.

## Build and check

From the repository root, activate the Python environment with this checkout
installed in editable mode. The script uses `RUSTC`, a `rustc` on PATH or the
standard rustup location. It needs no Cargo dependencies.

```sh
python tools/build_native.py
python -m pytest -q tests/test_fast_scoring.py
splatthis docs/corpus/src/chameleon.png --preset fast --splats 2000 -v -o ./tmp/native.svg
```

Look for `Candidate scoring with Rust` in the log. The build compares 128
batches of input patches and proposals against NumPy, then checks the two
compositing passes before replacing the local library. Exact colours and pixel updates matter because a small
difference can change later placements. Math libraries differ across
machines. Rebuild after changing the Rust source, architecture or NumPy.
If the check fails, use `SPLATTHIS_NATIVE=0` to select the portable path
even if an older library is still present.

| Setting | Behaviour |
|---|---|
| `SPLATTHIS_NATIVE=auto` (default) | Use a compatible local library when present. Fall back to NumPy if unavailable. |
| `SPLATTHIS_NATIVE=0` | Use the NumPy implementations of all three operations. |
| `SPLATTHIS_NATIVE=1` | Require the local library to load. |

For learned placement the sampler reads a 9 × 9 grid of residuals at each
scale. It repeats edge pixels and projects each residual onto the centre
colour error. A small NumPy dot product keeps the reference normalization
rounding. The placement network consumes each set of patches before the
sampler reuses the buffer. Training tools that supply their own tile
selector still control their own sampling.

For learned and residual fits the scorer receives the proposals at one location
together. It solves bounded RGB least squares in the original order, evaluates
each candidate's improvement, and produces the RGB update only for the winner.
It uses float32 pixel arithmetic and float64 reductions. Ties keep the first
proposal. Noncontiguous inputs, unusually large footprints and the last-resort
single-pixel fit still use NumPy. The temporary output buffer is local to one
fit. The default models, proposal order, shape budget and drawing order stay
the same. An elapsed-time budget can allow more shapes or updates.

In fast mode, the first compositing pass renders the ellipses in order.
The second pass prepares the values used to calculate the corrections.
The Rust implementation batches these values into a reusable buffer of
at most 10 MiB per tile. The matrix reductions stay in NumPy to preserve
the summation order. Custom tiles too large for this path use NumPy.

## Evaluate the learned shortlist

The earlier [placement experiment](early-placement.md) also changes which
tiles and scales the model considers. Test that change separately with the
ordinary fast correction and uncompressed SVG export. Use the existing
placement checkpoint, a new output directory and librsvg's `rsvg-convert`.

```sh
SPLATTHIS_NATIVE=1 python tools/benchmark_fast_placement.py \
  ./tmp/early-placement/placement.npz ./tmp/fast-selection \
  docs/corpus/src/chameleon.png ./tmp/fast-validation/images/forest.jpg \
  --photos ./tmp/ellipse-value/photos --backend numpy --repeats 2
```

The optional photos argument adds eight BSDS500 validation images, positions
49–56 after shuffling sorted names with seed 421. The command keeps 2,000
ellipses by default and alternates execution order. It times decoding through
SVG writing with warm models. It renders the files separately at fitting
resolution and records sRGB SSIM, PSNR, bytes and timings in `results.json`.
The shortlist remains experimental.
