# Learning how much each ellipse contributes per byte

This is an experimental SVGZ encoder. It fits a candidate set once with the existing fast placement and refinement networks. A small additional neural network ranks the candidates. The exporter keeps a high-scoring subset in the original drawing order, removes unused paints and checks the compressed file length. The regular SplatThis presets stay unchanged.

## Reproduce the experiment

Use the SplatThis checkout with Python 3.11 or newer. The renderer check uses `rsvg-convert` from librsvg. The image archive, feature files, learned weights and results stay under the ignored `./tmp/` directory. The source distribution includes the scripts. The wheel contains neither the dataset nor the experimental weights.

The source is [UC Berkeley's BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html). See P. Arbeláez, M. Maire, C. Fowlkes and J. Malik, *Contour Detection and Hierarchical Image Segmentation*, IEEE TPAMI 33(5), 898–916, 2011. This experiment evaluates image compression. It uses no segmentation annotations and reports no boundary detection scores.

```bash
python -m pip install -e ".[dev]"
mkdir -p ./tmp/ellipse-value
curl -fLS --retry 3 -o ./tmp/ellipse-value/BSR_bsds500.tgz \
  https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz
python tools/ellipse_dataset.py ./tmp/ellipse-value/BSR_bsds500.tgz ./tmp/ellipse-value/photos
python tools/train_ellipse_value.py ./tmp/ellipse-value/photos ./tmp/ellipse-value/run
python tools/benchmark_ellipse_value.py ./tmp/ellipse-value/photos \
  ./tmp/ellipse-value/run/model.npz ./tmp/ellipse-value/validation
python -m pytest -q tests/test_ellipse_value.py
```

The loader checks the archive SHA-256, accepts only the 500 numbered JPEGs in the expected directories and verifies distinct file hashes. Training uses the 200 training photographs. The benchmark defaults to a reproducible 24-image sample of the 100 validation photographs. Supply `--images 100` for the whole validation partition. The 200 test images are reserved for later evaluation.

Run training again to reuse completed per-image scenes and labels. Use a fresh output directory when changing model inputs, the feature or label calculation, or the number of candidates. A cached image with a different source hash or requested count is rejected.

## Try a byte limit

```bash
python tools/ellipse_value.py docs/corpus/src/chameleon.png \
  --model ./tmp/ellipse-value/run/model.npz --splats 2000 --max-bytes 36688 \
  -o ./tmp/ellipse-value/chameleon.svgz
```

Reproduce the chameleon comparison with its full, prefix, refitted and ranked outputs.

```bash
python tools/benchmark_ellipse_value.py ./tmp/ellipse-value/photos \
  ./tmp/ellipse-value/run/model.npz ./tmp/ellipse-value/chameleon \
  --chameleon --splats 2000 --fraction 0.80
```

Choose a new file. `--splats` sets the number of candidates before selection. The trained resolution range is narrow. The reference training run uses 640 candidates on 481 × 321 or 321 × 481 photographs. The 2,000-ellipse example tests transfer to a larger set. The file stays as editable SVG ellipses with shared paint definitions. Decompress the SVGZ for editors that require plain SVG.

This tool optimizes a byte budget. It pays the cost of fitting the entire candidate set and does not enforce a time budget. Binary search checks actual gzip bytes for progressively larger subsets. Since compression can be nonmonotonic, the result is a verified fit without a guarantee of the largest feasible count. If even the top-ranked ellipse fails to fit, no output is published.

## Training targets

* **Quality.** Two compositing passes measure how much squared sRGB error increases after removing each ellipse individually. This accounts for occlusion by nearer layers and the background exposed by removal. The measurement uses the internal Gaussian renderer. An independent test removes shapes one at a time and compares the full renders with this calculation.
* **Cost.** SVGZ shares dictionaries and masks, so an ellipse has no unique byte price. The labeler groups up to 16 elements of similar markup length, deletes each group from the original SVG and recompresses. It distributes the observed change by element length, flooring the group's savings at one byte per member. Paint definitions stay fixed during this estimate.
* **Ranking.** Each scene supplies a target ordering by error increase divided by estimated bytes. The network sees 107 existing refiner inputs and 10 corrected ellipse attributes. Two hidden layers of 48 and 16 units learn from within-image ranks and pairwise comparisons for 15 epochs on the CPU. The output score represents relative importance within one scene. Inference uses NumPy with half-precision weights stored on disk.
* **Validation.** Every method starts from the same ordered list of candidates. The full scene sets the reference byte count. The other methods share a limit of 80% of that count. The prefix control keeps the earliest corrected shapes. The refit control independently corrects the corresponding shorter starting list and trims again if needed. The learned method removes lower-ranked shapes anywhere in the list. All outputs are checked for native canvas size, ellipse count, valid paint references and absence of embedded images or scripts. SSIM and PSNR come from rendering the actual SVGZs with librsvg on the fitting grid.

The individual removal scores do not model interactions among multiple simultaneous deletions. The grouped byte estimates omit potential savings from dropping the last user of a paint. Evaluate the final exports before drawing conclusions about quality.

## First measured run

Training from the same cached 128,000 examples twice produced byte-identical 16,040-byte model files. The SHA-256 was `c2d617c624ce4923962e8d5c288e512789ec2022b07f68cd92e305882699acaa`. Median neural scoring time for 640 ellipses was 0.38 ms. This excludes placement, refinement, feature assembly, compression and writing the output.

| Method | Median ellipses | Median SVGZ bytes | Median SSIM | Median PSNR |
|---|---:|---:|---:|---:|
| Full | 640 | 15,522 | 0.6013 | 23.39 dB |
| Prefix | 494 | 12,410.5 | 0.5721 | 22.34 dB |
| Refit | 493 | 12,336.5 | 0.5756 | 22.58 dB |
| Ranked | 489 | 12,408 | 0.5932 | 22.80 dB |

On the 24 validation photographs the ranked subset beat both smaller controls on SSIM and PSNR in every case. The controls and learned selection had the same byte ceiling for each image, with small differences in the actual file sizes. The ranked output saved a median 20.04% of bytes relative to the full output, losing a median 0.0092 SSIM and 0.21 dB PSNR in paired comparisons. The median within-image rank correlation with the omission-based target was 0.859. These are development results on a sample of the validation split. The test split has not been used for fitting or evaluation.

For the chameleon, the original 2,000-ellipse file measured 45,861 bytes and 0.8873 SSIM. Under a 36,688-byte ceiling the ranked output used 1,567 ellipses and 36,669 bytes at 0.8821 SSIM. The smaller independently refined control scored 0.8741. This one image gives an initial check outside the 640-candidate training setting.

The [early placement experiment](early-placement.md) uses these same training labels to predict useful locations and scales before fitting. Enable it with the optional `--placement-model` argument to `tools/ellipse_value.py`.
