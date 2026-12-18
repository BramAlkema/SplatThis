# Smaller exports and learning which values to reuse

These measurements used the 0.4.1 development build. Version 0.5.0
includes the compression changes and adds [SVG pixel alignment](refinement.md).
The alignment group changes byte counts and rendered scores, so comparisons
with this historical build should use the same SVG origin.

SplatThis shares repeated drawing instructions in the exporters. The
fast networks still predict a separate position, geometry, colour and opacity
for each ellipse. A separate experiment learns a short list of opacity values
that makes the exported gradients easier to reuse.

## Reproduce the comparison

Use a source checkout with Python 3.11 or newer. The training images and
test images live under `docs/corpus/src`. Install `rsvg-convert` for the
rendered SVG scores, or omit `--render-svg` to measure the NumPy preview only.

```bash
python -m pip install -e ".[dev]"
python tools/benchmark_formats.py --single-pass --splats 2000 --output ./tmp/exports
python tools/train_opacity.py --runs ./tmp/exports --levels 16 --render-svg --output ./tmp/opacity
```

The first command after installation fits each image once and exports each
format from that scene. The second uses the same saved populations. It
writes a 64-byte `opacity.f32` file, `results.json` and three sets of SVG,
SVGZ and PowerPoint files for each evaluation image. Without `--runs`, the
experiment creates its own fits. Run the tests with `python -m pytest`.

## Development recipe

1. **Freeze the fit.** Fix the image, background, shape count, seed, order,
   geometry and compositing space. Save the population and run manifest.
   Re-export the same data with the old and new implementations.
2. **Count the actual bytes.** Look for repeated colours, gradient curves
   and verbose numbers. Measure the complete downloaded file. For HTML
   and SVG also measure gzip. EPUB and PPTX already use ZIP compression.
3. **Share only equal values by default.** Reuse identical SVG paints and
   opacity curves, and share CSS masks. Preserve the Canvas renderer’s
   decimal precision in signed integers with shared gradient indices.
   Use wider fields on larger scenes and fall back to numeric arrays when
   packing would overflow or increase the file size.
4. **Test what users see.** Compare rendered pixels at the same viewport
   and scale. Count editable slide shapes, change a coordinate, save and
   reopen. Run EPUBCheck and check the decoded email HTML size. Test
   embedded population recovery and read saved scenes back.
5. **Measure approximations separately.** Keep the exact scene as a control.
   For SVG and EPUB, `--svg-compact` groups nearby opacity curves into
   masks. `--compact` also enables the eight-bit CSS mode where applicable.
   No approximation is required to write a gzip-compressed `.svgz` file.

## Exporter measurements

Median file sizes in bytes over 21 images at 2,000 ellipses, with 285 in
email. The baseline uses 0.4.0 gallery assets and matched 0.4.0 exports for
formats outside that gallery. The two median columns are independent.

| Output | 0.4.0 | 0.4.1 |
| --- | ---: | ---: |
| SVG | 1,732,095 | 781,818 |
| SVG with compact masks | — | 259,198 |
| SVG after gzip | 142,281 | 87,549 |
| SVG with compact masks after gzip | — | 43,617 |
| CSS-only HTML | 1,066,367 | 449,935 |
| Compact responsive CSS | 262,060 | 241,877 |
| Canvas HTML | 219,882 | 55,635 |
| Canvas after gzip | 53,006 | 38,968 |
| EPUB | 249,746 | 199,003 |
| EPUB with compact masks | — | 156,435 |
| PPTX standard | 178,231 | 156,936 |
| PPTX PowerPoint | 178,979 | 157,909 |
| PPTX EuroOffice | 218,232 | 185,667 |
| Email | 96,920 | 84,087 |
| Scene JSON | 659,684 | 463,592 |

In Chromium, SVG at native size, Canvas, both CSS modes and email HTML
matched their respective baseline renders on all 21 images. Default SVG
also matched in librsvg. Compact SVG changed shading slightly. Some viewers
take longer to draw masks. Browser checks do not establish mail-client or
ebook-reader compatibility.

All 42 books passed EPUBCheck with their original PNG covers. All 63 decks
retained 2,000 native ellipses and a position edit through a python-pptx
save and reopen. Native office applications were outside this check. Slide
compression uses Python's standard ZIP writer at level 9. An earlier
prototype achieved smaller decks with an extra native compression library.

## Can the model learn compression?

An exporter can share a gradient only when the parameters match. A model
can make such matches more frequent. We tested opacity first because it
sets the shape of the entire gradient. All other predictions stayed fixed.

The experimental [training tool](../tools/train_opacity.py) fits a scalar
quantizer to the final opacity predictions for 26,000 ellipses from the
13 training images. It starts with 16 equally spaced levels between the
training minimum and 1. Each iteration assigns each prediction to the
nearest level and moves each occupied level to its mean. The last level
stays at 1 so that saturated shapes are unchanged. Training stops at
convergence or 100 iterations. Each level occupies four bytes.

We evaluated the trained levels and their equally spaced starting values
on the same eight held-out images. These images have appeared in earlier
benchmarks. They constitute a small, reused evaluation set. Each comparison
uses 0.4.1 default export as its baseline. The experiment is independent
of the compact SVG mask option.

| Opacity table | Median SVG saving | Median SVGZ saving | Median PowerPoint saving | Largest rendered SVG PSNR drop |
| --- | ---: | ---: | ---: | ---: |
| 16 evenly spaced values | 13.57% | 19.51% | 5.19% | 0.00192 dB |
| 16 learned values | 13.54% | 19.45% | 4.91% | 0.00328 dB |

Savings are medians of the eight per-image percentages. The rendered
scores compare librsvg output to each original source in sRGB. The
[per-image measurements](opacity-0.4.1.json) also include NumPy previews,
file sizes and both tables. Running from fresh fits and rerunning from
the saved gallery scenes produced the same 64 bytes.

The learned table reduced opacity prediction error, but equally spaced levels
saved as many bytes with similar fidelity. The installed model therefore keeps
its full predictions. The table is specific to the tested fast fits. For
example, applying its lowest level near 0.76 to a nearly transparent ellipse
from another fitter could change the image substantially.

## A next neural training experiment

Insert quantization after the refiner updates opacity and before rendering.
Use the nearest level on the forward pass and a straight-through gradient
during training. Optimize the reconstruction loss plus a weighted estimate
of encoded bytes. The byte estimate should account for the selected format,
including the cost of each distinct gradient and its references. Calibrate
that estimate against the real exporters, since ZIP and gzip savings depend
on ordering as well as value frequencies.

Compare against the same fixed levels with the existing networks frozen.
Vary the weight on size and test on new, larger photographs. A useful model
would produce smaller actual files at matched rendered quality, or higher
quality at the same size, while retaining editability and conversion speed.
