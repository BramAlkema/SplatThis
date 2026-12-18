# Fast refinement and SVG pixel alignment in 0.5.0

## Run a conversion

From a checkout with `python -m pip install -e ".[dev]"`, use the same
source and shape cap to compare one pass, two passes and a soft deadline.

```sh
mkdir -p ./tmp/refinement
splatthis docs/corpus/src/chameleon.png --preset fast --splats 2000 -o ./tmp/refinement/one.svg
splatthis docs/corpus/src/chameleon.png --passes 2 --splats 2000 -o ./tmp/refinement/two.svg
splatthis docs/corpus/src/chameleon.png --preset fast --seconds 1 --splats 2000 -v -o ./tmp/refinement/timed.svg
```

| Request | Behaviour |
| --- | --- |
| `--preset fast` | One learned pass |
| `--passes N` | Fast mode with N passes, where N is a positive integer |
| `--preset fast --seconds S` | Up to 64 passes, subject to the budget |
| `--passes N --seconds S` | Up to N passes, subject to the same budget |
| `--seconds S` alone | Existing quality preset with iterative updates |
| `--preset fast --stages 0` | Placement only |
| `--preset fast --stages 20` | Twenty iterative updates |

The default fast cap is 500 shapes. Passes require learned placement, sRGB
compositing and zero iterative updates. The CLI rejects `--passes` alongside
`--stages`, another preset, a different initializer or a non-CPU Torch device.
An explicit optimizer backend alone still requests iterative fitting with
the fast preset. With `--passes`, it controls network inference. Select
`--device cpu` for NumPy or `--passes 2 --optimizer-backend mlx` to request
MLX. If Metal is unavailable the converter falls back to NumPy.

The Python API takes the pass cap at construction and the time budget at
conversion. A fixed cap of one is equivalent to `single_pass=True`.

```python
from splatthis import SplatConverter

converter = SplatConverter(max_splats=2000, refinement_passes=64)
converter.convert(
    "docs/corpus/src/chameleon.png", "./tmp/refinement/fit.svg", seconds=1
)
print(converter.last_refinement)
```

Use `-v` or `last_refinement` for lightweight inspection. With
`--artifacts-dir`, `run_manifest.json` records the cap under
`config.refinement_passes` and the actual count under `refinement.passes`.
`refinement.pass_sec` contains durations of completed corrections.
`refinement.elapsed_sec` also includes setup, reconstruction of the shape
objects and any abandoned pass. `refinement.network_backend` reports
`numpy`, `mlx` or `none`. The optimizer's `updates` count stays at zero.
Diagnostics add work and can leave less time for fitting.

## How a pass works

1. [The converter](../src/splatthis/converter.py) fits at a maximum edge
   of 768 pixels. It places the ellipses once, using the existing placement
   model. Placement, local image calculations and export run on the CPU.
   The [optional Rust kernels](native-scoring.md) accelerate sampling,
   scoring and compositing. On an M5 with working Metal, MLX runs the
   batched correction network automatically.
2. [The refiner](../src/splatthis/fast.py) packs the scene into a float32
   array in front-to-back order. Each row holds the centre, two radii,
   rotation, three sRGB channels and optical depth. Each pass renders the
   current population, recomputes visible derivatives in tiles and solves
   a damped 9-variable system per ellipse. The frozen `refine.f16`
   network takes 107 features and adjusts the nine proposed changes.
3. Apply the bounded step to the entire population simultaneously. Its
   multiplier is 1 on pass one, 0.8 on pass two and
   `min(0.5, 1.45 / sqrt(n))` on pass n from three onward. Repeating
   full-strength steps eventually degraded the chameleon in development.
   The schedule reduces this risk. More passes do not guarantee a better fit.
4. Only after the last complete pass, restore linear RGB and drawing order,
   preserve the original metadata and map back to the requested canvas.
   All six exporters can share the result. The model weights never change.

### Time budget

[FitBudget](../src/splatthis/budget.py) starts timing inside `convert`.
It reserves time for export and optional diagnostics, and gives placement
up to 55% of the remaining budget. A large image or short deadline can
therefore finish below the requested shape cap.

Before each additional pass the converter uses 105% of the slower of the
last two completed pass times, or the first duration when only one is
available. It starts another pass only if that estimate and the export
reserve fit. Tile boundaries check the remaining time without charging
for another complete pass. If a sweep is interrupted, the previous
parameters survive. If no pass completes, the placed shapes survive.

The reserve includes conversion back to scene objects, scaling when
needed and the writer for the requested format. The estimate can be wrong.
A tile, network call, diagnostic render or file write can exceed the
deadline. Interpreter startup and optional capture are outside the budget.
Use fixed counts without a deadline to compare quality across machines.

### SVG alignment

The fitter samples pixel centres at integer coordinates. The centre of the
first SVG pixel is (0.5, 0.5). [The SVG writer](../src/splatthis/io.py)
wraps the painted ellipses in one `<g transform="translate(.5 .5)">`.
The background, paint definitions and population metadata stay outside
the group. This works for regular and compact SVG, SVGZ and EPUB artwork.

For an output scale k, the scene coordinate is `(x + 0.5) * k - 0.5`.
The SVG translation yields `(x + 0.5) * k`. Apply it once at export.
Saved populations keep their original coordinates, including when a
scene is re-exported. PowerPoint and EuroOffice use their existing target
calibrations and receive no extra SVG translation.

## Reproduce the rendered comparison

Install librsvg's `rsvg-convert` on PATH. Use a fresh output directory for
each run. The optional local Rust build is separate from the portable
wheel. Select `--backend numpy` for CPU inference, or `--backend mlx` to
require MLX for completed passes. The default is automatic selection.

```sh
python tools/benchmark_refinement.py ./tmp/refinement/measure docs/corpus/src/chameleon.png \
  --splats 2000 --passes 1 2 --seconds 0.5 1 5 --repeats 3
```

[The benchmark](../tools/benchmark_refinement.py) warms the converter and
alternates execution order. It times decoding through SVG writing, then
renders each export and a copy with only the group translation removed.
`results.json` includes the input hash, canvas fitting grid, backend,
shape and pass counts, per-pass and total timings, bytes and rendered sRGB
PSNR and SSIM. Each row's `control` has the unaligned score. Compare these
scores at the same pass count to isolate alignment. Compare aligned scores
at the same shape count to measure the effect of extra passes.

### Development measurements

These are warm CLI runs on an Apple M5 with the local Rust kernels and MLX
GPU inference. Each chameleon export held 2,000 ellipses. Quality comes
from independently rendered SVG at 364 × 384 pixels.

| Setting | Completed passes | Warm time | PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: |
| One pass without alignment, control | 1 | — | 28.05 dB | 0.8869 |
| One pass | 1 | 307 ms | 30.39 dB | 0.9170 |
| Two passes | 2 | 382 ms | 31.24 dB | 0.9250 |
| 0.5 s budget | 2, 2, 3 | 383 ms | 31.24 dB | 0.9250 |
| 1 s budget | 9, 9, 9 | 943 ms | 32.58 dB | 0.9362 |
| 5 s budget | 52 | 4,889 ms | 33.30 dB | 0.9419 |

The 0.5 and 1 second rows show medians of three trials. Other timed rows
are single runs. The settings were explored on the chameleon. Across 13
previously benchmarked photos, the integrated one- and two-pass SVGs
matched the corresponding prototype files byte for byte. Both alignment
and a second pass improved both metrics on every photo. The median paired
PSNR gain for alignment alone was 1.32 dB. A second pass after alignment
added a median 0.49 dB. The combined median gain was 1.78 dB, with 3.7%
more uncompressed SVG bytes. These medians are computed independently.

The two- and twelve-pass PowerPoint slides matched the prototype's slide
XML and contained 2,000 editable ellipses each. The SVG scores say
nothing about native slide rendering. The historical gallery remains a
record of the 0.4.0 one-pass release.
