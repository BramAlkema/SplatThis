# Learning to reuse ellipse values in SVGZ

The experimental encoder uses a small neural network to assign shared RGB colours, axis lengths, orientations and opacity profiles. Ellipses keep their own positions, drawing order and editable SVG elements. This is an optional extension to the [joint encoder](joint-svgz.md). It leaves the installed presets and model files unchanged.

## Run it

Use the SplatThis checkout and Python 3.11 or newer. First follow the [joint training recipe](joint-svgz.md) to create the BSDS500 training split and the joint checkpoint. If you have both checkpoints and the corresponding development package, skip training and run the conversion command directly.

```bash
python tools/train_reuse.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz ./tmp/reuse
python tools/reuse_svgz.py docs/corpus/src/chameleon.png \
  --joint ./tmp/joint/joint.npz --model ./tmp/reuse/reuse.npz \
  --splats 2000 --max-bytes 36688 -o ./tmp/reuse/example.svgz
python -m pytest -q tests/test_reuse_svgz.py
```

Choose a new output file. The candidate count is an upper bound. The ranker can drop ellipses to satisfy the actual gzip limit. A budget too small for one ellipse and its paint fails before writing. The model also sees the requested bytes per candidate, so a change in the limit can change the drawing even if all candidates fit. Use 60,000 bytes for the full-count chameleon comparison below.

## How the training works

1. Replay the frozen joint encoder on 200 training photos, with 640 ellipses each. A source hash selects one of three byte limits, 8,000, 12,000 or 16,000. Cache the resulting candidate parameters, scores, refiner inputs and local image derivatives before pruning. Resuming verifies the source and joint checkpoint hashes. Use a fresh cache when changing the sampler, feature definitions or bundled geometry predictor.
2. Fit 72 shared axis lengths in log space, 72 orientations with a period of 180 degrees and five optical depths with a fixed maximum of one. Weighted Lloyd updates favour larger ellipses. More elongated ellipses carry extra weight for angle estimation. Round the representatives to short SVG radius and angle literals before training.
3. Fit an RGB palette separately for each image, including at conversion time. Weighted farthest-point sampling followed by four weighted centroid updates gives at most `round(4.5 × sqrt(candidate count))` colours, capped at the candidate count. The algorithm prioritizes large, high-scoring shapes and rounds palette entries to actual eight-bit sRGB.
4. Choose the two nearest representatives for each of the two axes, the orientation, the entire RGB triplet and the optical depth. This gives 32 combinations per ellipse. A local quadratic approximation estimates how much each combination changes the rendered image, using squared error, structural similarity and robust error derivatives. A small additional cost favours values already common in the image. These are estimates of local quality and repetition. They do not predict exact gzip lengths.
5. Train a 135 → 96 → 64 → 32 classifier on soft targets from these costs. Inputs include the refiner features, geometry and colour, rank, rounding errors and relative frequencies. Training uses 20 epochs, seed 421 and one CPU thread. At inference, NumPy selects one combination per ellipse. The existing writer removes unused masks, preserves painter order and verifies actual gzip lengths.

The codebooks and classifier are trained offline. Only the RGB palette is clustered anew per image. The joint model remains frozen. For large photos the SVG viewport scales the drawing as a whole, keeping the original canvas dimensions. This preserves literal reuse across slightly different horizontal and vertical scale factors. The SVG writer may swap the two axes and rotate by 90 degrees when diagonalizing a covariance matrix. Different but equivalent angle strings can therefore outnumber the learned orientations.

## Validation

Install `rsvg-convert` from librsvg for independent rendering. The first command uses the final 28 photos from the sorted BSDS500 validation filenames shuffled with seed 421. The other 72 validation photos were used by the earlier experiments. The 200 test photos stay reserved.

```bash
python tools/benchmark_reuse.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/reuse/validation
python tools/benchmark_reuse.py ./tmp/ellipse-value/photos ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/reuse/chameleon --chameleon
python tools/benchmark_reuse.py ./tmp/fast-validation/images ./tmp/joint/joint.npz \
  ./tmp/reuse/reuse.npz ./tmp/reuse/large --large
```

The optional last command uses the previously collected `forest.jpg`, `lorikeet.png`, `mountains.jpg` and `portrait.jpg` files from the [fast validation set](fast-validation.md). They are separate transfer checks. The benchmark checks canvas dimensions, element counts, paint references and the absence of embedded images and scripts. Quality comes from actual SVGZs rendered at fitting resolution, compared with the source in sRGB.

For each photo and limit the baseline is the original joint encoder. The nearest-value control uses the same shared dictionaries and image palette. The learned method uses the classifier to choose among their entries. Each method is evaluated both with the baseline's exact subset of ellipses and with the same byte ceiling. Matched subsets have identical centres and order. The latter comparison lets the encoder spend saved bytes on more ellipses.

## Measured results

The 128,000 training decisions took 60.91 seconds to replay. Fitting the dictionaries and classifier from the cache took about three seconds. Two training runs produced identical 47,270-byte checkpoints with SHA-256 `aabb7f6e1c9e24945b2a215b3e0369dd20cae70db84a380259c0e10bf978df9d`. This is additional to the 213,548-byte joint checkpoint and the existing bundled geometry predictor.

With exactly the same ellipses, every validation file became smaller. The median relative saving was 30.57%. Paired median changes were −0.00013 SSIM and −0.010 dB PSNR. The largest declines were 0.00292 SSIM and 0.0935 dB. The shared dictionaries account for most of the savings. Compared with assigning the nearest values, the classifier saved a further median 0.45% and improved SSIM in 37 of 56 comparisons and PSNR in 40.

When the encoder could spend the same budget on more shapes, both metrics improved against the original joint encoder in all 56 comparisons. The following counts are medians and the quality changes are paired medians.

| Byte ceiling | Original ellipses | Shared ellipses | Shared bytes | Δ SSIM | Δ PSNR |
|---|---:|---:|---:|---:|---:|
| 8,000 | 285 | 455.5 | 7,993 | +0.02456 | +0.610 dB |
| 12,000 | 483 | 640 | 10,693 | +0.00901 | +0.209 dB |

At the same byte ceiling, the classifier improved on the nearest-value control in 41 of 56 SSIM comparisons and 46 PSNR comparisons. The median differences were +0.00025 and +0.017 dB. All four larger photos retained 2,000 ellipses under a 36,688-byte ceiling and scored higher on both metrics than the previous joint encoder. The comparison uses the fitting grid with a maximum side of 768 pixels.

### Chameleon

With a 60,000-byte ceiling both encoders kept all 2,000 ellipses. The counts below refer to distinct strings or mask references in the emitted SVG.

| Measure | Joint | Shared |
|---|---:|---:|
| Compressed bytes | 45,723 | 32,500 |
| RGB colours | 1,916 | 201 |
| Rotation values | 1,884 | 84 |
| Size pairs | 1,992 | 641 |
| Opacity masks | 26 | 5 |
| SSIM | 0.88762 | 0.88570 |
| PSNR | 28.061 dB | 27.847 dB |

With a 36,688-byte ceiling the previous encoder kept 1,570 ellipses. Sharing the same subset used 25,845 bytes. Allowing all 2,000 candidates used 32,485 bytes at 0.88565 SSIM and 27.853 dB. Compared with the previous 1,570-ellipse result, SSIM increased by 0.00257 and PSNR decreased by 0.030 dB. Six alternating warm CPU runs gave median conversion times of 580 ms for the previous encoder and 537 ms for sharing. In this example the entire shared scene fit on the first compression attempt. Startup, model loading and external rendering were excluded.

## Further compression

The [shared style experiment](ellipse-styles.md) uses this checkpoint to learn when an ellipse can also share an entire geometry, paint or both. It includes a linked SVG and CSS, EPUB and native slide examples.
