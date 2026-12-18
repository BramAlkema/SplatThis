# Joint training for a compressed SVG byte limit

This experimental encoder uses the requested byte limit during placement, refinement and selection. It keeps editable SVG ellipses and shared paints. The regular SplatThis presets stay unchanged.

## Run the experiment

Use the SplatThis checkout with Python 3.11 or newer. Follow the [ellipse value](ellipse-value.md) recipe to obtain the BSDS500 training photos and ranker. Then train the [early placement](early-placement.md) selector. The joint training command reuses those two weight files and the bundled refiner. Running the joint encoder afterwards needs just the joint checkpoint and the installed development package with its bundled geometry predictor.

```bash
python tools/train_joint.py ./tmp/ellipse-value/photos ./tmp/early-placement/placement.npz \
  ./tmp/ellipse-value/run/model.npz ./tmp/joint
python tools/joint_svgz.py docs/corpus/src/chameleon.png --model ./tmp/joint/joint.npz \
  --splats 2000 --max-bytes 36688 -o ./tmp/joint/example.svgz
python -m pytest -q tests/test_joint_svgz.py
```

Choose a new destination. The shape count caps the candidates entering refinement. The output count depends on how many fit under the byte limit. The exporter checks gzip lengths, preserves drawing order and drops unused paints. If even one ellipse and its paint cannot fit, no output is written. As gzip lengths need not increase monotonically, the search does not guarantee a maximum-size subset.

For the comparison, install `rsvg-convert` from librsvg and run both commands from the checkout.

```bash
python tools/benchmark_joint.py ./tmp/ellipse-value/photos ./tmp/early-placement/placement.npz \
  ./tmp/ellipse-value/run/model.npz ./tmp/joint/joint.npz ./tmp/joint/validation
python tools/benchmark_joint.py ./tmp/ellipse-value/photos ./tmp/early-placement/placement.npz \
  ./tmp/ellipse-value/run/model.npz ./tmp/joint/joint.npz ./tmp/joint/chameleon \
  --chameleon --repeats 4
```

## Learning from the final image

The training set consists of 640 candidate ellipses for each of the 200 BSDS500 training photos. At each location chosen by the previous selector, the cache stores the residual patches, the five placement predictions, the current shape parameters and inputs to the damped least-squares refinement. The first 16 placements and any fallback fits use zero context. Each photo supplies a calibration curve from 13 measured SVGZ lengths at different candidate counts. The cache also contains 384 sampled 7 × 7 image patches per photo and lists of nearby ellipses in front-to-back order. A resumed run checks source and teacher hashes. Use a fresh cache when changing the bundled models, sampling scheme or feature calculations.

The joint network starts from the three independently trained networks. New input weights start at zero. Each stage sees the requested bytes per candidate, centered at 16 and scaled by 8. The first stage predicts location value and four scale scores. The next stage uses these predictions and 107 derivative features to correct position, radii, rotation, colour and optical depth. The last stage uses the same placement signals, derivative features and corrected parameters to rank shapes. The original geometry proposal network and bounded colour solver still produce the starting ellipses.

During each training step, a random budget from 6,000 to 15,500 bytes selects an estimated count by interpolating the measured size curve. The forward pass keeps exactly that many of the highest scoring ellipses. Backpropagation uses a smooth approximation near the cutoff with a fixed total count. A differentiable renderer composites the selected ellipses on 48 patches. The loss combines local structural similarity, squared error, absolute error and penalties for moving far from the original placement and ranking scores. All three groups of trainable weights share the image loss.

Training replays cached candidate locations and scales. The selector receives gradients through its predictions passed to refinement and ranking. Discrete tile and scale choices, the analytic fit and gzip itself are outside the gradient calculation. Inference runs the updated selector on the current residuals and enforces the limit with real compression. A conversion still processes a sequence of placements.

## Evaluation

The validation set uses entries 49–72 of the sorted BSDS500 validation filenames after shuffling with Python seed 421. This leaves the previous two validation samples and all test photos out of the comparison. The chameleon is a separate check at 2,000 candidates. At every byte limit the benchmark compares three methods.

* **Separate** uses the earlier independent early selector, fast refiner and learned pruning scores.
* **Fixed** uses the jointly trained weights with the network input fixed at 16 bytes per candidate. The writer still enforces the requested byte limit.
* **Joint** supplies the requested rate to all three stages and the measured limit to the writer.

Each pair of runs uses shuffled order and then the reverse. The benchmark checks identical repeat files, native canvas size, ellipse counts, shared paint references and absence of embedded images or scripts. Warm CPU timings include decoding, placement, refinement, ranking, compression and atomic write. Startup, model loading and external rendering are excluded. The exported SVGZ files are rendered independently with librsvg and compared against the source in sRGB at fitting resolution.

## First measured run

Replaying the training photos took 70 seconds on CPU. Fine-tuning took 7 seconds for 10 epochs with one PyTorch CPU thread, before independent validation. A repeated run produced the same 213,548-byte checkpoint with SHA-256 `981002483d0dba620e217615076e427b566b6f4be59b6e41764d206c952901a7`. Inference also uses the existing 147,146-byte geometry predictor. The combined active weights and checkpoint metadata occupy 360,694 bytes. The two older experimental checkpoints are needed only to train or compare against the separate pipeline.

The first pilot allowed the ranking scores to drift too far from the original scores. On eight training photos it reduced median PSNR by 0.153 dB at 8,000 bytes. After strengthening the consistency loss and giving squared error more weight, the median change on that training sample was +0.010 dB. The following validation results use only the revised settings.

These are paired median changes from the separate pipeline at 640 candidates on 24 new validation photographs. A win means a strictly higher score for the joint model. Two repeat conversions of each photo and method produced identical files.

| Byte limit | Median joint bytes | Time, separate → joint | Δ SSIM | SSIM wins | Δ PSNR | PSNR wins |
|---|---:|---:|---:|---:|---:|---:|
| 8,000 | 7,987.5 | 268 → 269 ms | +0.00226 | 19/24 | +0.097 dB | 21/24 |
| 12,000 | 11,988.5 | 267 → 273 ms | +0.00188 | 18/24 | +0.116 dB | 21/24 |

The largest declines were 0.00271 SSIM and 0.291 dB. Runtime was similar in paired comparisons. Against the fixed-input control, the median SSIM changes were +0.00008 at 8,000 bytes and −0.00017 at 12,000 bytes. Corresponding PSNR changes were −0.002 and +0.001 dB. Most of the observed gain survived fixing the budget input. This experiment provides little evidence that explicit rate conditioning helps beyond the joint training itself.

On the chameleon, four warm runs at each limit produced identical compressed files. The 24,000-byte version kept 986 ellipses in 23,992 bytes at 0.8662 SSIM and 27.22 dB. The 36,688-byte version kept 1,570 ellipses in 36,671 bytes at 0.8831 SSIM and 27.88 dB. Compared with the separate pipeline, SSIM rose by 0.00045 and 0.00056 respectively while PSNR fell by 0.080 and 0.035 dB. The small differences on this image illustrate why the gains on validation photos should be treated as averages across a sample.

## Can we spend fewer bytes?

Add `--smaller` to the benchmark commands to re-encode with 2.5% and 5% lower byte limits. Each row compares the new export with the separate pipeline at its original limit. The benchmark keeps the same photos and candidate counts. Changes are paired medians.

| Original limit | Joint limit | Median joint bytes | Δ SSIM | Δ PSNR | Both scores improved |
|---|---:|---:|---:|---:|---:|
| 8,000 | 7,800 | 7,789.5 | +0.00031 | +0.030 dB | 10/24 |
| 8,000 | 7,600 | 7,590 | −0.00174 | −0.031 dB | 3/24 |
| 12,000 | 11,700 | 11,689 | −0.00016 | +0.073 dB | 9/24 |
| 12,000 | 11,400 | 11,390.5 | −0.00189 | +0.013 dB | 6/24 |

At the original limits both metrics improved together in 33 of 48 comparisons. That fell to 19 with a 2.5% cut and 9 with a 5% cut. A blanket reduction would sacrifice quality on some photos. These are development results on 24 distinct photos measured at two budgets. Larger inputs, different content and other export formats require separate validation.

The [shared-value experiment](reuse-svgz.md) adds an optional network that reuses colours, axis lengths, angles and opacity profiles across the joint model's ellipses.
