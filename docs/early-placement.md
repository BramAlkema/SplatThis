# Choosing ellipse locations and sizes before fitting

This experiment asks whether we can skip expensive colour fits and still preserve detail at a fixed SVGZ byte limit. A small network estimates which locations will matter after refinement and which two ellipse sizes to try at each location. The existing [per-ellipse ranker](ellipse-value.md) still checks which finished ellipses should survive compression. The regular SplatThis presets and their bundled models stay unchanged.

## Run it

Start with the Python environment, BSDS500 photos and cached scenes and labels from [the ellipse value training recipe](ellipse-value.md#reproduce-the-experiment). Use the same checkout and environment for both training stages. The evaluation commands require `rsvg-convert` from librsvg.

```bash
python tools/train_placement.py ./tmp/ellipse-value/photos ./tmp/ellipse-value/run ./tmp/early-placement
python tools/ellipse_value.py docs/corpus/src/chameleon.png \
  --model ./tmp/ellipse-value/run/model.npz --placement-model ./tmp/early-placement/placement.npz \
  --splats 2000 --max-bytes 36688 -o ./tmp/early-placement/example.svgz
python tools/benchmark_placement.py ./tmp/ellipse-value/photos ./tmp/ellipse-value/run/model.npz \
  ./tmp/early-placement/placement.npz ./tmp/early-placement/validation
python tools/benchmark_placement.py ./tmp/ellipse-value/photos ./tmp/ellipse-value/run/model.npz \
  ./tmp/early-placement/placement.npz ./tmp/early-placement/chameleon --chameleon --repeats 4
python -m pytest -q tests/test_early_placement.py tests/test_ellipse_value.py
```

Use a new SVGZ destination. Omit `--placement-model` for the original fit-and-rank baseline. Set `--splats 1750` for the reduced chameleon run. The count controls the maximum number of candidates before the last pruning step. Byte limits apply to the final compressed file. There is no time limit.

Training resumes from the per-image traces. Use a fresh directory after changing the sampler or training data. The dataset, cached traces, experiment weights and benchmark outputs stay outside the package. Evaluation uses the same SVGZ writer and the same final ranking weights for every method.

## What the network learns

1. Replay 640 placements per training photo. Log the residual patches, tile score and actual error reduction at every available scale. Check the original 107 refinement inputs in placement order before pairing any trace with its existing omission scores and estimated byte costs.
2. Train a 330 → 64 → 32 → 5 network on CPU with PyTorch. The inputs describe up to four 9 × 9 patches, their sampling steps, peak error and tile error relative to the peak. One output estimates the eventual error reduction per estimated byte, normalized by current tile error. Four scores learn which scales immediately reduce the error most. Near ties receive similar training weights. Training uses 12 epochs, seed 421 and one CPU thread.
3. At conversion time, use NumPy and the frozen models. Keep the ordinary search for the first 16 placements. Then sample up to 32 high-error tiles and sort by `log(tile score) + 0.6 × predicted value`. Keep up to 16 locations and send at most two scales per location to the existing ellipse geometry network. Discard queued locations if their tile score changes. Neighbouring context can still change, so the colour fit always uses the current canvas. Retry ordinary selection if neither proposed fit helps.
4. Refine once and prune by predicted contribution per byte. Preserve drawing order and shared paint references. Measure the actual gzip size before writing.

Training observes locations chosen by the original fitter. It estimates the eventual value of new locations indirectly. It cannot know the exact effect of later occlusion or of deleting several overlapping ellipses together.

## Comparison

The validation set consists of entries 25–48 of the sorted BSDS500 validation filenames after shuffling with Python seed 421. The first 24 went into the earlier ranking experiment. The 200 training photos supply 128,000 examples. The 200 test photos stay reserved. The chameleon is a separate transfer check at a larger candidate count.

Each method runs twice per validation photo and four times on the chameleon. Each pair runs in shuffled order and then in reverse. Timings cover decoding through atomic file write in a warm process, excluding interpreter startup, model loading and external validation. Each repeated export must be byte-identical. Fit counts include retries at ordinary scales and exclude the shared emergency single-pixel fallback. The benchmark checks the native canvas, shape count, paint references and absence of embedded images and scripts. It renders each exported SVGZ independently with librsvg and compares it with the source in sRGB at fitting resolution.

## First measured run

Replaying all 200 training scenes took 70.35 seconds. Two training runs on those traces produced identical 48,550-byte weight files with SHA-256 `afa902fe89c49e14c68d47d62522ddc895162684edacaaedf2f0bfaf19278b08`.

All 144 validation files fit within 12,000 bytes. Times, sizes and counts are medians. Time saved, SSIM change and PSNR change are medians of per-photo comparisons with ordinary placement at 640 candidates. Higher SSIM and PSNR are better.

| Selection | Candidates | Fits | Time | Saved | SVGZ bytes | Δ SSIM | Δ PSNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary search | 640 | 2,455 | 384 ms | — | 11,988 | — | — |
| Ordinary search | 560 | 2,135 | 347 ms | 10.2% | 11,988 | −0.0040 | −0.076 dB |
| Two smallest sizes | 560 | 1,134 | 206 ms | 46.3% | 11,991 | −0.0031 | −0.318 dB |
| Learned sizes only | 560 | 1,141 | 242 ms | 36.1% | 11,987.5 | −0.0035 | −0.118 dB |
| Learned locations and sizes | 560 | 1,154.5 | 246 ms | 35.5% | 11,995 | −0.0008 | −0.059 dB |
| Learned locations and sizes | 640 | 1,314.5 | 268 ms | 29.9% | 11,990 | +0.0037 | +0.012 dB |

At 640 candidates, learned placement was faster on all 24 photos. SSIM improved on 21 and PSNR improved on 13. The largest declines were 0.0037 SSIM and 0.200 dB. The selector cut the placement portion from 266 ms to 154 ms. At 560 candidates, enabling the learned location score improved SSIM over learned sizes alone on 21 photos, with a paired median improvement of 0.0034. Always trying the two smallest sizes saved the most time but lost up to 1.44 dB against the 640-candidate baseline.

For the chameleon, the 36,688-byte ceiling and the original 2,000-candidate count gave the following results over four warm CPU runs.

| Selection | Time | Fits | Kept | SVGZ bytes | SSIM | PSNR |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary search | 943 ms | 7,909 | 1,567 | 36,669 | 0.8821 | 27.87 dB |
| Learned locations and sizes | 675 ms | 4,084 | 1,569 | 36,680 | 0.8825 | 27.92 dB |
| Learned with 1,750 candidates | 632 ms | 3,544 | 1,565 | 36,667 | 0.8800 | 27.79 dB |

Keeping the original candidate count gave the best quality of these options. This is a local CPU result for compact SVGZ. It shows a saving in conversion time at the same file limit. Other resolutions, byte limits, export formats and devices need separate evaluation.

The [joint SVGZ experiment](joint-svgz.md) uses these weights to train placement, correction and pruning together on rendered patches at different byte limits.
