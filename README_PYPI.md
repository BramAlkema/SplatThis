# SplatThis

Turn a PNG or JPEG into a portable scene of editable 2D Gaussian splats.

SplatThis fits one Gaussian population and exports it directly to six formats:

| Format | Artifact |
| --- | --- |
| SVG | Static, script-free vector gradients |
| EPUB | Fixed-layout EPUB 3 containing the script-free SVG |
| PPTX | Native editable PowerPoint shapes, without a bitmap fallback |
| Canvas | Self-contained HTML using the Canvas 2D API |
| CSS | CSS-only HTML with optional responsive sizing and animation |
| EML | An email message with inline CSS and plain-text/Outlook fallbacks |

The default installation is deliberately small: NumPy, Pillow, and Torch.
MLX, browser capture, and low-bit population embedding are opt-in.

## Install

SplatThis requires Python 3.11 or newer.

```bash
pip install splatthis
```

Optional capabilities are installed separately:

```bash
pip install "splatthis[mlx]"      # MLX on Apple Silicon
pip install "splatthis[capture]"  # Playwright client for Chrome/Chromium
pip install "splatthis[steg]"     # low-bit PNG population carrier
```

## Command line

SVG is the default output:

```bash
splatthis input.png -o output.svg
```

Select another target with `--format`:

```bash
splatthis input.png --format pptx   -o output.pptx
splatthis input.png --format epub   -o output.epub
splatthis input.png --format canvas -o output-canvas.html
splatthis input.png --format css    -o output-css.html
splatthis input.png --format eml    -o output.eml
```

Control the fit with a small set of explicit options:

```bash
splatthis input.jpg --format pptx \
  --splats 3000 \
  --stages 300,200,100 \
  --max-edge 512 \
  --seed 42 \
  -o output.pptx
```

Use MLX explicitly on an Apple-Silicon Metal session:

```bash
splatthis input.png --optimizer-backend mlx -o output.svg
```

If MLX cannot allocate a Metal device, SplatThis warns and falls back to
Torch before fitting.

EPUB is a progressive target: an RGB PNG cover/front page supports Apple Books,
while the interior retains portable static SVG artwork. Add
`--epub-hover-probe` to test a reading system's optional CSS pointer/touch
behavior; the fallback remains the unchanged static artwork.

## Fit once and export six formats

```bash
splatthis photo.png --preset fast --format all --save-json -o artwork
splatthis artwork/artwork.json --css-compact --css-responsive --css-animate -o page.html
splatthis artwork/artwork.json --target powerpoint -o slides.pptx
splatthis artwork/artwork.json --target eurooffice -o eurooffice.pptx
```

The first command writes SVG, EPUB, PPTX, separate CSS and Canvas HTML files,
an EML message and a reusable scene in one directory. The other commands
reuse its shapes without fitting again. An earlier run directory containing
`run_manifest.json` and `final.raw.json` also works as input. Older raw JSON
alone lacks the canvas dimensions and background.

### CSS-only artwork

Each ellipse is an HTML element painted with CSS. The page needs no
JavaScript, SVG, Canvas, image files or external requests. Choose any
combination of these flags with `--format css` or `--format all`.

- `--css-compact` shares matching gradient masks and rounds colour and
  opacity to 8 bits. Small colour differences are possible.
- `--css-responsive` scales the artwork to its container width and keeps
  the source aspect ratio.
- `--css-animate` reveals the splats once in staggered groups. The final
  frame is static. Readers who prefer reduced motion see it immediately.

The EML exporter keeps its separate inline CSS and 285-shape default.
For PPTX, the optional `powerpoint` and `eurooffice` targets adjust gradient
strength and pixel alignment. EuroOffice also adjusts ellipse bounds and
may increase the physical page size to compensate for the viewer's fixed
gradient radius. Both profiles were calibrated on the chameleon. Keep the
standard profile for the original slide dimensions and gradient settings.

### Speed presets

| Preset | Shape cap | Refinement |
| --- | ---: | --- |
| `instant` | 500 | Placement only |
| `fast` | 500 | One learned CPU pass |
| `balanced` | 2,000 | 20 updates |
| `quality` | 4,000 | Up to 500 updates within a soft 20-second budget |

Use `--preset fast` for one CPU refinement pass after placement. For example,
`splatthis photo.jpg --preset fast --splats 2000 --target powerpoint -o drawing.pptx`
creates up to 2,000 editable ellipses. In Python, use
`SplatConverter(single_pass=True, max_splats=2000)`. The two bundled models
use 291,452 bytes of FP16 weights and run in FP32 with NumPy. No compiler,
GPU or separate model download is needed.

Fast mode fits an image up to 768 pixels on its longest edge, then maps the
ellipses back to the requested canvas. The output keeps the source dimensions
unless you use `--max-edge`. In a run manifest, `config.fit_size` gives the
working resolution used for fitting and quality metrics. The `refinement`
record gives the CPU time and completed pass count. The optimizer update
count stays at zero. If a time budget interrupts the pass, the converter
exports the placed shapes without partial adjustments.

Use `--preset fast --stages 20` for the previous 20-update behaviour or
`--stages 0` for placement alone. An explicit optimizer backend, a non-CPU
device or a different initializer also selects the previous fast schedule
unless you specify stages. Iterative presets try MLX when available and
fall back to Torch. Use `-v` or `--artifacts-dir` to check the selected
method. Explicit stages remove the quality preset's implicit time limit.
Without a preset or budget, classic placement and Torch remain the defaults.
The separate `--profile` option controls iterative optimization settings.

```bash
splatthis photo.png --seconds 5 --target powerpoint --artifacts-dir ./tmp/fit -o fast.pptx
splatthis ./tmp/fit --format css --css-responsive -o fast.html
```

A budget alone selects the quality preset. For learned or residual fits,
`--seconds` limits placement and refinement, reserving estimated time for
export and diagnostics. The clock starts inside conversion and excludes
interpreter startup, backend selection and optional capture. A shape, a refinement
tile, an optimizer update or file export may overrun. The run manifest records the
actual shape count, updates, elapsed time and any overrun.

## Choose the initial shapes

```bash
splatthis input.png --format pptx --initializer learned --splats 500 --stages 10 -o fitted.pptx
```

The default `classic` initializer starts with a base layer and adds detail
between stages. Use `residual` to place circles where the current drawing
differs most from the image. Use `learned` to predict rotated ellipses from
9×9 patches of that difference. Standard learned placement uses the bundled
15,380-byte model. The fast preset uses its own larger model pair.
Each image gets fresh shapes and colours using the same pretrained weights.

Both alternatives fit up to the shape cap before the first update, blend in
sRGB by default and skip later shape additions and pruning. Uniform images
can finish below the cap. The example requests ten updates to the shapes.
The default stage schedule still applies when you omit `--stages`. In Python
use `SplatConverter(initializer="learned", max_splats=500, stages=[10])`.

For placement alone, use `--stages 0` or `stages=[0]` with `learned` or
`residual`. This exports the initial shapes directly. NumPy still places
each shape and solves its colour. No optimizer runs and no Metal device
is needed. The run manifest records `optimizer_backend` as `none`, an empty
stage list and the placement time in `initialization_sec`.

```bash
splatthis input.png --format pptx --initializer learned --splats 500 --stages 0 -o initial.pptx
```

## Capture native output

Capture SVG, CSS, or Canvas output with an installed Chrome/Chromium browser:

```bash
splatthis input.png --format css -o output.html --capture capture.png
```

On macOS, PPTX capture uses installed Microsoft PowerPoint through OSA and the
system screenshot utility, with no additional Python package:

```bash
splatthis input.png --format pptx -o output.pptx --capture powerpoint.png
```

macOS may request Automation, Accessibility, and Screen Recording permission.

## Recoverable populations

SVG, EPUB, and PPTX can carry the compressed population that produced them.
Preview PNGs can carry the same envelope in metadata and, with the `steg` extra,
in one or two low bits per channel:

```bash
splatthis input.png -o output.svg --embed-population
splatthis input.png -o output.svg \
  --preview preview.png \
  --embed-population \
  --embed-population-in-pixels
```

Embedded populations are derivatives of the input image. Pixel embedding is
not a security feature, changes pixels slightly, and has finite capacity.

## Python API

```python
from splatthis import SplatConverter

converter = SplatConverter(
    max_splats=2000,
    stages=[200, 150, 100, 50],
    quality_profile="max-fidelity",
    device="cpu",
    seed=42,
)
converter.convert("input.png", "output.pptx", output_format="pptx")
```

The historical `PNG2SVGConverter` name remains available. Direct emitters are
also public for applications that already have a `GaussianSplat` population.

## Project

- [Source and full documentation](https://github.com/BramAlkema/SplatThis)
- [Issue tracker](https://github.com/BramAlkema/SplatThis/issues)
- [Security policy](https://github.com/BramAlkema/SplatThis/blob/main/SECURITY.md)

SplatThis is released under the MIT License.
