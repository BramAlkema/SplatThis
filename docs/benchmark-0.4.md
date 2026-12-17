# SplatThis 0.4.0 export benchmark

Each of the 21 images in `docs/corpus/src` was fitted once. All used 500
learned ellipses and 20 MLX updates. Every format used the same saved scene.
The EML output selected up to 285 shapes to keep its HTML small.

The measurements below are medians across the images on an Apple M5.
Each export time covers one call to `FittedScene.export`, including writing
the file. Fitting, validation and application startup are excluded. A small
export time says little about how long an editor takes to open the result.

| Output | Median bytes | Export time |
| --- | ---: | ---: |
| CSS-only HTML | 267,059 | 8.7 ms |
| Compact CSS-only HTML | 66,354 | 10.5 ms |
| Canvas HTML | 57,364 | 24.8 ms |
| SVG | 431,296 | 11.3 ms |
| EPUB | 116,952 | 488.1 ms |
| PPTX, standard | 41,912 | 35.5 ms |
| PPTX, PowerPoint | 41,807 | 35.3 ms |
| PPTX, EuroOffice | 56,031 | 37.2 ms |
| CSS email | 96,509 | 8.8 ms |

Compact CSS reduced median HTML size by 75%. After gzip the medians were
19,002 and 12,016 bytes, a 37% reduction. The compact profile rounds
colours and mask stops to eight bits and reuses matching gradients.

## What was checked

The benchmark checks shape counts in CSS, SVG, EPUB and PPTX, archive
integrity, native Canvas gradients and EML fallback structure. It rejects
image or script payloads in CSS. The two renderer-specific PPTX profiles
also reproduced the measured chameleon slide geometry and gradient settings
at 500 and 2,000 ellipses. These are structural checks. Cross-application
visual fidelity across all 21 images remains unmeasured.

## Reproduce from a source checkout

```bash
python tools/benchmark_formats.py --backend mlx --updates 20 --output ./tmp/benchmark
```

The script exits if MLX is requested and unavailable. Omit the backend
and update arguments to benchmark placement-only output on a CPU.
The output directory contains the artifacts, run manifests and
`results.json` with timings, sizes and internal fit scores. Internal SSIM
measures the fitted scene before an application renders the exported file.
