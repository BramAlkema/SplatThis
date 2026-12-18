# Sharing ellipse styles

The experimental converter learns when an ellipse can borrow a complete style from another ellipse in the same picture. It can also borrow only geometry (two radii and rotation) or paint (colour and opacity). All centres and the relative drawing order stay fixed. The normal SplatThis presets and bundled weights are unchanged.

## Convert a photograph

Use the development checkout with Python 3.11 or newer. The experiment ZIP contains the matching wheel and all three external checkpoints. For the ZIP, install the wheel and use the checkpoint filenames in its root directory. For a checkout, use the paths below.

```bash
python tools/style_export.py docs/corpus/src/chameleon.png \
  --joint ./tmp/joint/joint.npz --reuse ./tmp/reuse/reuse.npz \
  --model ./tmp/styles/styles.npz --splats 2000 --max-bytes 60000 \
  --all-formats -o ./tmp/styles/example
```

Choose a new directory. Omit `--all-formats` to generate only the SVG files and size report. The optional EPUB cover and the benchmarks require `rsvg-convert` from librsvg. The byte limit applies only to `drawing.svgz`. It also conditions placement and refinement, so changing it can change the scene even if every candidate fits.

The default `--backend auto` uses MLX for batched refinement, ranking and style predictions on an Apple M5 with working Metal and the optional MLX package. Placement, image derivatives and export stay on the CPU. The report records both the requested backend and the one used. Choose `--backend numpy` to reproduce the CPU measurements below, or `--backend mlx` to request MLX on another Apple Silicon Mac. If MLX cannot execute, the converter uses NumPy.

* `drawing.svgz` and its decompressed copy `drawing.svg` keep an independent ellipse at every position.
* `linked.svg` defines each repeated complete style once and uses SVG 2 references for its instances. Editing the definition changes every instance. Individual positions remain editable. For tools that need independent elements or lack SVG 2 support, use `drawing.svg`.
* `drawing.html` uses script-free CSS. Masks, colours and geometry use shared classes when the declarations save raw bytes. The report also measures gzip sizes because extracting CSS classes can increase the compressed size.
* `drawing.epub` contains the independent SVG and a PNG cover rendered from it. Both PPTX targets retain individual native ellipses, with repeated values in each shape's DrawingML. They do not link subsequent edits.
* `--strength 0 --backend numpy` reproduces the previous [shared-value SVGZ](reuse-svgz.md). Try it in a different directory to compare the same format writers. Higher strengths trade more local distortion for reuse. The experimental default is 0.12, selected on eight training photos.

## Train the additional network

Follow the [shared-value recipe](reuse-svgz.md) to prepare the joint checkpoint, training split and reuse checkpoint. The third training argument is the directory containing `reuse.npz` and its optional scene cache.

```bash
python tools/train_styles.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz \
  ./tmp/reuse ./tmp/styles
python -m pytest -q tests/test_ellipse_styles.py
```

1. Replay 640 proposals for each of the 200 BSDS500 training photos with the joint encoder frozen. The cache checks the photograph and joint model hashes. Rebuild the cache if the geometry predictor or feature definitions change.
2. Apply the frozen shared-value model. For each ellipse, find higher-ranked neighbours by geometry, paint and combined distance. Geometry uses the log axis lengths and twice the angle so equivalent axes can match. The five options keep the current values, copy geometry, copy paint, copy both from different searches, or copy a single complete style.
3. Estimate the local error of each option using the final fitted scene's image derivatives. This is a quadratic approximation. Fit a 79–64–32–1 network to predict both cost and the difference from keeping the current values. Predictions at conversion use features already computed by the refiner. No new gradient pass is needed.
4. Subtract the predicted cost increase from a fixed reuse reward. Geometry gets 0.70, paint 0.30 and a complete copy gets an additional 0.65. Assign from lowest to highest rank, freezing any donor used by a recipient. This keeps retained copies together when pruning by rank. Serialize scale and rotation next to paint for gzip, keep the original drawing order, and check the actual compressed byte count.

Training used 128,000 ellipses, 640,000 alternatives, seed 421 and 12 epochs on one Torch CPU thread. Two runs produced the same 17,272-byte checkpoint, SHA-256 `f0d66ac7fa0b4def3fb3bc0937784359b8f7e3569635e24ad13828c85f7cd68f`. The three external files total 278,090 bytes. Including the bundled placement predictor gives 425,236 bytes of model files used by this path.

## Reproduce the comparisons

```bash
python tools/benchmark_styles.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/styles/styles.npz ./tmp/styles/validation --check-links
python tools/benchmark_styles.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/styles/styles.npz ./tmp/styles/chameleon --chameleon --check-links
python tools/benchmark_styles.py ./tmp/fast-validation/images ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/styles/styles.npz ./tmp/styles/large --large --check-links
```

The first command repeats the same 28 validation photos as the previous experiment, with 640 candidates at each ceiling. These are previously benchmarked photos. The 200 test images remain reserved. The last command needs the four [larger photographs](fast-validation.md). The benchmark renders the actual files through librsvg and compares sRGB pixels to the source on the fitting grid, at most 768 pixels on the longest side.

With identical retained ellipses, all 56 validation SVGZ files shrank. The median relative saving was 5.54%, with paired median changes of −0.00039 SSIM and −0.0147 dB PSNR. The worst declines were 0.00121 SSIM and 0.0694 dB. Changing attribute order alone saved 0.80% with identical pixels. Compared directly with that reordered baseline, learned sharing saved a further median 4.74%.

The table allows each encoder to spend the same ceiling on additional shapes. Counts and byte sizes are medians. Quality differences are paired medians relative to the previous shared-value encoder.

| Ceiling | Previous count | New count | New bytes | Δ SSIM | Δ PSNR | SSIM wins | PSNR wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8,000 | 455.5 | 484 | 7,994 | +0.00245 | +0.0435 dB | 28/28 | 26/28 |
| 12,000 | 640 | 640 | 9,956 | −0.00051 | −0.0200 dB | 1/28 | 0/28 |

A control replaces the additional network with diagonal curvature from the same refiner features. At identical shape counts it saved 5.91% against the previous encoder. The trained network produced slightly larger files than this control (median +0.24%), with better SSIM in 42/56 comparisons and better PSNR in 49/56. At the 8,000-byte ceiling, the learned method beat this control on SSIM in 16/28 cases and PSNR in 19/28. Most of the compression comes from the sharing mechanism. The extra network offers a small quality advantage.

All four larger photos kept 2,000 ellipses each at 36,688 bytes. The median saving was 4.73%, with median changes of −0.00095 SSIM and −0.0413 dB. Linked SVGs rendered identically to their corresponding standalone SVGs in 189 checks across the three groups, including previous, matched and budgeted outputs. This verifies the representation change separately from the lossy style assignment.

## Chameleon at 2,000 ellipses

Both runs use a 60,000-byte ceiling. Each column uses the same export options, including the CSS class extraction and linked SVG writer.

| Measurement | Previous | Shared styles |
|---|---:|---:|
| Distinct complete styles | 1,997 | 1,234 |
| Distinct geometries | 1,921 | 919 |
| Distinct paints | 475 | 344 |
| SVGZ bytes | 32,500 | 30,498 |
| Independent SVG bytes | 235,488 | 235,397 |
| Linked SVG bytes | 235,322 | 192,515 |
| CSS-only HTML bytes | 190,292 | 170,853 |
| EPUB bytes | 215,270 | 213,595 |
| PowerPoint PPTX bytes | 125,237 | 122,821 |
| EuroOffice PPTX bytes | 170,877 | 168,564 |
| SVGZ SSIM | 0.88570 | 0.88357 |
| SVGZ PSNR | 27.847 dB | 27.670 dB |

The linked version has 579 shared definitions, 1,345 instances and 655 standalone ellipses. Gzipping this linked file took 32,026 bytes, so the exporter keeps the independent SVG inside SVGZ. CSS class extraction reduced the new raw HTML from 208,309 bytes to 170,853, while gzip size grew from 30,650 to 31,689 bytes. The EPUB cover accounts for 179,610 compressed bytes. Only the SVGs were scored visually. CSS declarations, the embedded EPUB page and the native slide shapes were checked structurally. Browser and Office rendering were not tested.

Six warm CPU runs per method, alternating order, measured a median of 559 ms for the previous SVGZ encoder and 592 ms with shared styles. Style assignment itself took 11 ms. Times include source loading through compression, excluding interpreter startup, model loading, linked SVG creation, disk writes and rendering. At a tighter 24,000-byte limit the new encoder kept 1,547 instead of 1,453 ellipses. SSIM rose by 0.00010 and PSNR fell by 0.090 dB. Keep the previous encoder when the full scene already fits and quality matters more than file size.
