# SplatThis

SplatThis fits a bitmap with anisotropic 2D Gaussian splats and exports the
fitted scene in six portable formats:

| Format | Output | Runtime behavior |
| --- | --- | --- |
| `svg` | Static SVG | Script-free gradients and ellipses |
| `epub` | EPUB 3 | Fixed-layout XHTML wrapping the script-free SVG |
| `pptx` | PowerPoint | Native editable DrawingML shapes; no bitmap |
| `canvas` | HTML | Self-contained Canvas 2D gradient renderer |
| `css` | HTML | CSS-only gradients with optional responsive sizing and animation |
| `eml` | Email message | Inline email-safe CSS plus plain-text and Outlook fallbacks |

## Fast mode gallery

[Compare all 21 images](https://bramalkema.github.io/SplatThis/corpus/#chameleon)
with a draggable divider. Try sliding across the chameleon's eyes and scales
to see which details survive at each shape count. Each column below uses
one fit for all five exports.

| 500 shapes | 2,000 shapes |
| :---: | :---: |
| ![Chameleon with 500 ellipses](docs/corpus/fast/500/chameleon.png) | ![Chameleon with 2,000 ellipses](docs/corpus/fast/2000/chameleon.png) |
| [CSS only](https://bramalkema.github.io/SplatThis/corpus/fast/500/chameleon.html) · [SVG](https://bramalkema.github.io/SplatThis/corpus/fast/500/chameleon.svg) · [EPUB](docs/corpus/fast/500/chameleon.epub) | [CSS only](https://bramalkema.github.io/SplatThis/corpus/fast/2000/chameleon.html) · [SVG](https://bramalkema.github.io/SplatThis/corpus/fast/2000/chameleon.svg) · [EPUB](docs/corpus/fast/2000/chameleon.epub) |
| [PowerPoint](docs/corpus/fast/500/chameleon.pptx) · [EuroOffice](docs/corpus/fast/500/chameleon-eurooffice.pptx) | [PowerPoint](docs/corpus/fast/2000/chameleon.pptx) · [EuroOffice](docs/corpus/fast/2000/chameleon-eurooffice.pptx) |

The gallery preserves the 0.4.0 files and measurements. The images are NumPy previews. Browsers and office apps can render gradients
differently. Both presentation targets use editable ellipses. The CSS-only
and SVG exports work without scripts.

On all 21 images, 2,000 shapes scored higher in both preview SSIM and PSNR.
Median CPU fitting time on an Apple M5 was 0.24 s at 500 shapes and 0.68 s
at 2,000 shapes. Each fit ran once. The [measurements](docs/corpus/fast/measurements.json)
list export times separately and identify the eight images held out of training.

Open `docs/corpus/index.html` locally for the offline gallery. The
[original 0.3.2 study](https://bramalkema.github.io/SplatThis/corpus/0.3.2.html)
and the [six-format benchmark](docs/benchmark-0.4.md) use different fits.

## Install

SplatThis requires Python 3.11 or newer.

```bash
python -m venv venv
source venv/bin/activate
pip install -e .
```

The complete runtime dependency set is NumPy, Pillow, and Torch. EPUB, PPTX,
HTML, CSS, and EML generation add no packages.

Install optional capabilities only when needed:

```bash
pip install -e ".[mlx]"      # Apple-Silicon MLX optimizer
pip install -e ".[capture]"  # Playwright client; uses installed Chrome/Chromium
pip install -e ".[steg]"     # low-bit PNG population carrier
```

## Use

SVG remains the default:

```bash
splatthis input.png -o output.svg
```

Select another artifact with `--format`:

```bash
splatthis input.png --format pptx   -o output.pptx
splatthis input.png --format epub   -o output.epub
splatthis input.png --format canvas -o output-canvas.html
splatthis input.png --format css    -o output-css.html
splatthis input.png --format eml    -o output.eml
```

Without `-o`, SplatThis chooses `.svg`, `.epub`, `.pptx`, `.html`, or `.eml`
from the format. Canvas and CSS both use `.html`, so `--format` remains
authoritative.

The fitting controls are intentionally few:

```bash
splatthis input.jpg --format pptx \
  --splats 3000 \
  --stages 300,200,100 \
  --max-edge 512 \
  --device cpu \
  --seed 42
```

- `--splats` caps the final Gaussian population.
- `--stages` sets the number of optimization updates requested per stage.
- `--max-edge` bounds the fitted resolution while preserving aspect ratio.
- `--profile` selects `fast`, `balanced`, or `max-fidelity` defaults.
- `--artifacts-dir` writes raw populations, metrics, and the run manifest.
- `--save-json` writes the final population with reusable canvas metadata.
- `--preview` writes an internal NumPy render for diagnostics.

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

### Smaller exports

SplatThis shares identical SVG paints, CSS masks and Canvas gradient
profiles. These changes apply automatically and preserve the original
sampling precision. Canvas decodes its drawing commands locally. PowerPoint
keeps native ellipses, and EPUB keeps the full PNG cover. In 0.5.0, SVG,
SVGZ and EPUB align the ellipses with pixel centres. Saved scene coordinates
and embedded populations stay unchanged.

```bash
splatthis photo.jpg --preset fast --splats 2000 --save-json -o photo.svgz
splatthis photo.json --svg-compact -o small.svg
splatthis photo.json --format epub --compact -o small.epub
splatthis photo.json --format all --compact -o small-exports
```

A `.svgz` filename compresses the SVG with gzip. For local viewers without
SVGZ support, use `.svg`. When serving SVGZ over HTTP, send
`Content-Type: image/svg+xml` and `Content-Encoding: gzip`.

Use `--compact` to share similar opacity masks in SVG and EPUB and to select
eight-bit CSS masks. For a multi-format export, `--svg-compact` and
`--css-compact` select those options independently. Compact SVG keeps every
ellipse but omits individual shape IDs. Shared masks can change shading
slightly and can be slower to draw in some viewers. Both modes support
`--embed-population`.

The same options work with a saved scene in Python.

```python
from splatthis import FittedScene

scene = FittedScene.load("photo.json")
scene.export("small.svgz", "svg", svg_compact=True)
scene.export("small-exports", "all", svg_compact=True, css_compact=True)
```

See the [compression measurements and training recipe](docs/compression-0.4.1.md) for reproduction steps.

### CSS-only artwork

Each ellipse is an HTML element painted with CSS. The page needs no
JavaScript, SVG, Canvas, image files or external requests. Choose any
combination of these flags with `--format css` or `--format all`.

- `--css-compact` rounds colour and
  opacity to 8 bits. Small colour differences are possible.
- `--css-responsive` scales the artwork to its container width and keeps
  the source aspect ratio.
- `--css-animate` reveals the splats once in staggered groups. The final
  frame is static. Readers who prefer reduced motion see it immediately.

The EML exporter keeps inline CSS and a 285-shape default. Try
`--format eml --email-splats 350` for more detail. The exporter checks
the actual HTML size before writing the message.
For PPTX, the optional `powerpoint` and `eurooffice` targets adjust gradient
strength and pixel alignment. EuroOffice also adjusts ellipse bounds and
may increase the physical page size to compensate for the viewer's fixed
gradient radius. Both profiles were calibrated on the chameleon. Keep the
standard profile for the original slide dimensions and gradient settings.

### Speed presets

See the [refinement developer guide](docs/refinement.md) for the pass
schedule, export alignment and benchmark. The [larger photo validation](docs/fast-validation.md)
covers the original one-pass fit.

| Preset | Shape cap | Refinement |
| --- | ---: | --- |
| `instant` | 500 | Placement only |
| `fast` | 500 | One learned pass by default, more with `--passes` or `--seconds` |
| `balanced` | 2,000 | 20 updates |
| `quality` | 4,000 | Up to 500 updates within a soft 20-second budget |

Fast mode places the ellipses once. Each pass adjusts their positions,
sizes, angles, colours and opacity. Use a fixed pass count for repeatable
results or give the converter time to fit more corrections before export.

```bash
splatthis photo.jpg --preset fast --splats 2000 --passes 2 -o drawing.svg
splatthis photo.jpg --preset fast --splats 2000 --seconds 1 -o drawing.svgz
splatthis photo.jpg --preset fast --splats 2000 --seconds 5 --target powerpoint -o drawing.pptx
```

`--passes N` implies `--preset fast`. With a time budget, N is a maximum.
Timed fast mode defaults to a maximum of 64 passes. The deadline is soft,
and a short budget can reduce the number of shapes or skip refinement.
In Python, set `SplatConverter(refinement_passes=2, max_splats=2000)`.
The existing `single_pass=True` option still requests one pass.

The two bundled models
use 291,452 bytes of FP16 weights. On an M5 with MLX, the GPU evaluates
the batched correction network. Placement and local image calculations
stay on the CPU. The full pass can also run with NumPy alone.

For a local editable install, `python tools/build_native.py` builds and
checks [optional Rust kernels](docs/native-scoring.md) for placement and
fast compositing. Use `-v` to see which scorer runs. The portable installation needs
no compiler. Fast exports defer Torch loading until it is needed, for
example when computing diagnostic metrics.

Fast mode fits an image up to 768 pixels on its longest edge, then maps the
ellipses back to the requested canvas. The output keeps the source dimensions
unless you use `--max-edge`. In a run manifest, `config.fit_size` gives the
working resolution used for fitting and quality metrics. The `refinement`
record gives completed passes, per-pass times and `network_backend`. The
optimizer update count stays at zero. If a pass stops midway, the converter
exports the last complete result.

Use `--preset fast --stages 20` for the previous 20-update behaviour or
`--stages 0` for placement alone. Use `--passes` and `--stages` separately.
Without `--passes`, an explicit optimizer backend, a non-CPU device or a
different initializer also selects the previous fast schedule unless you
specify stages. Iterative presets try MLX when available and
fall back to Torch. Use `-v` or `--artifacts-dir` to check the selected
method. Explicit stages remove the quality preset's implicit time limit.
Without a preset or budget, SplatThis uses classic placement and selects
Torch by default outside the M5 family.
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
`residual`. This exports the initial shapes directly. The CPU places each
shape and solves its colour. No optimizer runs and no Metal device
is needed. The run manifest records `optimizer_backend` as `none`, an empty
stage list and the placement time in `initialization_sec`.

```bash
splatthis input.png --format pptx --initializer learned --splats 500 --stages 0 -o initial.pptx
```

## Optional capabilities

With the optional `splatthis[mlx]` package installed, SplatThis automatically
uses MLX on Apple M5 Macs when a Metal calculation succeeds. Both the CLI
and `SplatConverter()` use this default. Iterative fitting falls back to
Torch and the fast preset falls back to NumPy if MLX is unavailable.
Use `--device cpu` or `SplatConverter(device="cpu")` to stay on the CPU.

```bash
splatthis input.png -o automatic.svg
splatthis input.png --preset fast --device cpu -o cpu.svg
splatthis input.png --optimizer-backend mlx -o iterative.svg
```

For iterative fitting, `--optimizer-backend auto` tries MLX on other
supported Apple Silicon Macs too. Use `--optimizer-backend torch` to select
Torch. A saved run records the actual optimizer in `config.optimizer_backend`.

EPUB output starts with an Apple-compatible RGB PNG cover/front page and
follows with a fixed-layout EPUB 3 page containing the normal script-free SVG.
The in-book cover adds live title treatment over the raster cover. A progressive
whole-artwork pointer/touch probe can test whether a reading system honors CSS
interaction; readers that ignore it retain the static artwork:

```bash
splatthis input.png --format epub -o output.epub --epub-hover-probe
python tools/build_chameleon_epub.py --check
```

The second command packages the committed chameleon fixture under `./tmp/` and
validates it with EPUBCheck. The motion probe moves the flat artwork as one
plane; it is not a claim of inferred 2.5D depth.

Capture the deployed SVG, CSS, or Canvas artifact through Chromium:

```bash
splatthis input.png --format css -o output.html --capture capture.png
```

The capture extra installs the Playwright client, not a bundled browser.
SplatThis uses an installed Chrome/Chromium executable, optionally selected
with `--capture-browser` or `SPLATTHIS_BROWSER_EXECUTABLE`.

On macOS, the same switch captures PPTX through the native Microsoft
PowerPoint renderer using OSA and the system screenshot utility:

```bash
splatthis input.png --format pptx -o output.pptx --capture powerpoint.png
```

This PPTX path adds no Python dependency. It requires PowerPoint and may prompt
for macOS Automation, Accessibility, and Screen Recording permissions. It
closes only the presentation opened for capture and does not quit PowerPoint.

Make a fitted population recoverable from an artifact:

```bash
splatthis input.png -o output.svg --embed-population
splatthis input.png -o output.svg \
  --preview preview.png \
  --embed-population \
  --embed-population-in-pixels
```

SVG, EPUB, and PPTX carry a compressed, self-describing population envelope.
Preview PNG files carry the same envelope in a text chunk. The `steg` extra can
also hide it in one or two low bits per color channel, so it survives metadata
stripping; this costs pixel fidelity and has finite capacity. These payloads
are derivatives of the source image and should be treated accordingly.

For EML, `--email-to`, `--email-from`, and `--email-subject` set message
headers. `--email-splats` defaults to 285 to leave room below Gmail's 102 KB
HTML clipping threshold. The message uses inline legacy CSS and margin-based
placement. Word-based Outlook receives a deliberate fallback because it cannot
render the gradients; mail-client inspection is still required before sending.

## Python API

```python
from splatthis import FittedScene, SplatConverter

converter = SplatConverter(
    max_splats=2000,
    stages=[200, 150, 100, 50],
    quality_profile="max-fidelity",
    device="cpu",
    seed=42,
)
converter.convert("input.png", "output.pptx", output_format="pptx", save_json=True)
scene = FittedScene.load("output.json")
scene.export("page.html", "css", css_compact=True, css_responsive=True)
scene.export("eurooffice.pptx", "pptx", target="eurooffice")
```

`SplatConverter` is the neutral public name; the historical
`PNG2SVGConverter` name remains supported. Direct emitter functions for SVG,
EPUB, PPTX, Canvas, CSS, and EML are also exported from `splatthis` for code that
already has a `GaussianSplat` population. `load_population()` recovers embedded
SVG, EPUB, PPTX, PNG-text, or PNG-pixel populations.

## Stereo experiment in the source checkout

`tools/stereo_splats.py` estimates disparity from two calibrated, rectified
RGB images of the same size. It writes `points.ply`, `gaussians.ply` and
`scene.json` into a new directory. The tool runs separately from the 2D
converter. Install its optional dependencies in a dedicated environment.

```bash
python -m pip install "numpy>=2" scipy Pillow scikit-image
python tools/stereo_splats.py --demo --out ./tmp/motorcycle
```

The demo uses the [Middlebury motorcycle pair](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.stereo_motorcycle)
and its calibration. Only the two photos enter the matcher. For your own pair
supply `left.png right.png` in place of `--demo`, with `--focal-px`, `--cx`,
`--cy` for the left camera and `--baseline-m` for the camera separation.
Use square pixels and a shared focal length. Set `--offset-px` to the right
principal point x minus the left one. The default is zero.

The matcher searches positive horizontal disparities below `--disparities`
(default 80). Start with small images as memory grows with width × height ×
disparity count. Depth is focal length × baseline / (disparity + offset).
The left camera axes point right, down and forward. Coordinates are in metres.
The Gaussian sizes and opacity are estimates. This initial scene has holes
where the cameras lack a consistent match and receives no multiview training.

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
python -m build
```

Tests enforce the numerical quality floor, each artifact contract, optional
dependency isolation, browser-capture geometry, PowerPoint OSA routing, MLX
fallback, and population round-trips through SVG, EPUB, PPTX, PNG metadata,
and PNG low bits. The committed chameleon is also structurally packaged as
EPUB in the suite and checked with EPUBCheck when it is installed. CI runs the complete
suite and package build on Python 3.11, the supported floor, as well as Python
3.13.

Run `python tools/build_fast_gallery.py --check` to verify the gallery,
including file hashes, slide shapes and embedded EPUB artwork. Without
flags the script rebuilds the page from the recorded measurements.
Use `--emit` to replace the measurements and exports with a new CPU run.
The archived study has a separate check in
`python tools/build_corpus_gallery.py --check`.

Forgejo is the canonical repository. Releases start from an annotated tag on
Forgejo `main`; a guarded bridge mirrors only that main tip and tag to the
GitHub release-only downstream, where Trusted Publishing promotes the built
wheel and source distribution to PyPI. See
[`docs/release_process.md`](docs/release_process.md) for the exact procedure
and fail-closed checks.

## Scope

Version 0.4 shares a fitted 2D population across all six formats. The stereo
experiment and the 21-image benchmark live in the source checkout. The PyPI
wheel includes the learned placement model, templates and direct exporters.

## License

MIT. See [LICENSE](LICENSE).
