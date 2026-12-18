# An experimental controller for compact SVGZ

The controller tries to retain the most detail it can within a file size and a time limit. It runs with the existing placement and refinement networks on the CPU. The normal SplatThis presets and wheel are unchanged.

## Try a conversion

From a checkout with the package installed, choose a new destination.

```bash
python tools/budget_controller.py docs/corpus/src/chameleon.png \
    -o ./tmp/example.svgz --max-bytes 50000 --seconds 1
```

The example uses a compact, gzip-compressed SVG with separate ellipse elements. Open the decompressed SVG in an editor if it lacks SVGZ support. The tool checks the actual compressed length before publishing. If it cannot meet the byte limit after the bounded fallback attempts, it exits with an error. The time limit is soft. A file that finishes late is retained and reported with `hit=false`. The timer includes decoding, placement decisions, optional refinement, compression and writing the output. It excludes starting Python, importing libraries, reading the calibration file and scoring the rendered output.

Use `--model path/to/model.json` to supply a calibration from your machine. The included `tools/svgz_budget_model.json` is an experimental reference. Latency can change with machine load. Test at the intended size and time limits before using a calibration in production.

For large JPEGs, `--scaled-jpeg` lets the decoder subsample before resizing to the fitting grid. It requests at least twice the fit dimensions where possible. The SVG keeps the original canvas dimensions. Pixel values and the chosen ellipses can change slightly.

## How the decision works

Every 32 placements the controller considers final counts through 2,432, a single refinement pass or none, and either one or two decimal places for the angle. At each check it chooses the highest predicted gain in structural similarity among the options that fit the remaining time and byte limits. The conversion continues for at most one more block before checking again.

Three ridge regressions predict the change in rendered SSIM, completion time and compressed bytes. The features include fitting area, rescaling, local contrast, the fraction of nearly flat samples and colour variation. The quality target is relative to each image's own unrefined 256-ellipse output. Angle rounding has a separate penalty measured from pairs of rendered exports. Predicting how much detail a choice will add lets the controller compare extra placement with spending that time on refinement.

The controller measures recent placement time directly. It compares this rate with the training median for the same part of placement and scales the estimated time needed to finish when the machine slows down. The time reserve includes the 95th percentile of training residuals (clamped to a minimum of zero), plus 105 ms for timing uncertainty and output. It can use 15 ms of that allowance when stopping immediately. Those margins cannot guarantee a deadline. Choices below 256 ellipses extrapolate beyond the first training checkpoint.

If an export exceeds the byte limit, the encoder tries coarser angle precision down to whole degrees. It can then re-export up to two shorter prefixes of the scene. The result gives the number placed, the number written, whether refinement ran, the final angle precision, and actual bytes and elapsed seconds. The tests verify that rendering the same population without extra rounding produces the same SVG as the package's fast preset.

## Reproduce training and evaluation

Install the development dependencies and ensure `rsvg-convert` is on the path. Run serially on an idle machine. Use separate directories for different runs.

```bash
python -m pip install -e ".[dev]"
python tools/train_budget_controller.py --out ./tmp/budget-train
python tools/benchmark_budget.py --model ./tmp/budget-train/model.json \
    --out ./tmp/budget-test --repeats 3 --max-bytes 50000 --seconds 1
python -m pytest -q tests/test_budget_controller.py
```

The default training set uses 13 checkout images and the benchmark uses eight others. Both scripts accept `--photos ./tmp/fast-validation/images` for the optional local photographs. Training adds gull, cat and bridge. Evaluation adds forest, lorikeet, mountains, portrait and sunflower. These additional files are outside the package. Use `--extra` with paths to further evaluation images that have distinct filename stems. The benchmark checks source hashes against the training list.

Training measures six prefixes at 256, 640, 1,024, 1,536, 2,048 and 2,432 ellipses. It refines each prefix independently and renders each of the four finishing options. This gives 24 examples per source. Refit the regressions with `--reuse` to use the measurements from the same directory without rerendering. Repeating the timing experiment will produce different timing coefficients.

The benchmark shuffles the methods together in each repeat. All methods use the same fitting grid, frozen weights, compact exporter, byte fallback and atomic file writer. The two timer controls use the package's FitBudget with a 2,000-ellipse ceiling, a 50 ms allowance and placement fractions of 55% (default) or 80%. The controller can spend up to 2,432 ellipses. Render verification runs after all timings. It checks canvas dimensions, ellipse count, file length and absence of embedded images and scripts. It compares the written files rendered by librsvg with their sources in sRGB at up to 768 pixels on the longest edge.

Read `results.json` for per-run results and paired differences. Matched comparisons use only pairs where both methods met both limits. Quality on all runs also includes late files. The 13 historical evaluation images have been used in earlier experiments. Their scores give development feedback, with limited evidence for generalisation to other photographs.

## Reference experiment

The 3,415-byte JSON reference was fitted to 384 options on 16 images with the optional photo set. It includes the training file hashes. It uses no additional neural network weights. Both existing networks stayed frozen.

The first version projected finishing cost at the training machine's normal speed. It stayed within both limits in 20 of 39 trials during a period of changing CPU load. This motivated scaling the reserve using live throughput. The revised test used the eight original evaluation images, five additional photographs and three further images from the local scikit-image sample data (`clock_motion.png`, `horse.png`, `phantom.png`). Each was run three times with each method. Because the machine load and sample set changed, use comparisons within the same test to judge the result.

| Method | Under 50,000 bytes and 1 s | Median seconds | Median ellipses | Median SSIM |
| --- | ---: | ---: | ---: | ---: |
| Standard 55% timer | 47/48 | 0.735 | 307 | 0.590 |
| 80% timer | 17/48 | 1.025 | 456 | 0.613 |
| Learned controller | 45/48 | 0.797 | 480 | 0.591 |

All 144 files were within the byte limit. Time was the limiting factor. Among the 44 matched pairs for which the controller and standard timer both succeeded, the median paired difference was +0.0026 SSIM. On all pairs the controller had higher SSIM in 26 of 48. This is weak evidence of a quality gain, with two more deadline misses. Keep the standard timer as the default. The largest controller file was only 33,846 bytes, so this run alone says little about tight byte budgets.

The longest controller conversion took 2.21 seconds. The 45.9-megapixel mountains photograph had already used more than two seconds by the first placement checkpoint. In a separate test the optional JPEG mode reduced median input preparation for this file from 0.873 to 0.330 seconds over three loads per method. With 500 ellipses, the rendered SSIM changed from 0.6442 to 0.6433. The control comparison above used regular decoding throughout.

For a separate size-limited check on the chameleon, a five-second allowance and a 20,000-byte limit yielded 832 ellipses, 19,697 bytes and 0.8382 SSIM in 1.16 seconds. Raising the limit to 50,000 bytes yielded 2,336 ellipses, 49,527 bytes and 0.8948 SSIM in 2.21 seconds. The latter file used the whole-degree fallback. These are individual warm runs, and the standalone command incurs additional startup time.
