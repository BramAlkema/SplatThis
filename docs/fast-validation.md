# Fast mode on larger photographs

Seven photographs were converted to editable PowerPoint decks on an Apple M5
at 500 and 2,000 ellipses. The new fast preset scored higher on both sRGB
SSIM and PSNR in all 14 cases. Forest texture remained difficult even at
2,000 shapes.

The previous path used the standard learned initializer and 20 MLX updates
on the GPU. The new path uses the 147,146-byte placement model and a
144,306-byte correction network. It computes a local least-squares step,
adds a learned correction, then updates all shapes together on CPU. It
works at up to 768 pixels on the long side and maps each centre and
covariance matrix back to the requested canvas.

## Results

The table shows mean quality and median elapsed time across the seven
images. The timer covered decoding, fitting and writing the PowerPoint
file. Imports, scoring and opening the deck in an editor were excluded.
Each photo and method ran once in a fresh process. Some runs overlapped
with other work, so use the figures as indicative timings.

| Shapes | Method | SSIM | PSNR | Time | Peak process RSS |
| ---: | --- | ---: | ---: | ---: | ---: |
| 500 | 20 MLX updates | 0.6175 | 19.72 dB | 4.92 s | 588 MiB |
| 500 | New fast preset | 0.6480 | 22.60 dB | 0.52 s | 357 MiB |
| 2,000 | 20 MLX updates | 0.6518 | 22.21 dB | 6.45 s | 597 MiB |
| 2,000 | New fast preset | 0.6976 | 25.67 dB | 1.37 s | 372 MiB |

RSS is the process high-water mark through export. It does not account
for all GPU allocations. MLX separately reported peak allocations of
2,537 to 4,579 MiB on the previous path. These figures should not be added.

## Per-image comparison

The scores below use the same full output grid for both methods. We
rendered each population with the NumPy sRGB renderer and compared it
with the photograph at the listed canvas size. The figures describe
previews. They do not measure native PowerPoint or EuroOffice rendering.
The CLI's optional run manifest reports quality on the fitting grid, so
those values can differ from this table.

| Source | Canvas | Shapes | Previous SSIM | Fast SSIM | Previous PSNR | Fast PSNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lorikeet | 1527 × 1920 | 500 | 0.6454 | 0.6805 | 19.55 | 21.59 |
| Lorikeet | 1527 × 1920 | 2,000 | 0.7022 | 0.7582 | 22.84 | 25.74 |
| [Gull](https://commons.wikimedia.org/wiki/File:Gull_portrait_ca_usa.jpg) | 2272 × 1704 | 500 | 0.8434 | 0.8588 | 24.08 | 28.06 |
| [Gull](https://commons.wikimedia.org/wiki/File:Gull_portrait_ca_usa.jpg) | 2272 × 1704 | 2,000 | 0.8566 | 0.8776 | 26.77 | 33.48 |
| [Golden Gate Bridge](https://commons.wikimedia.org/wiki/File:Golden_Gate_Bridge_as_seen_from_Battery_East.jpg) | 2048 × 1280 | 500 | 0.5925 | 0.6441 | 15.37 | 20.21 |
| [Golden Gate Bridge](https://commons.wikimedia.org/wiki/File:Golden_Gate_Bridge_as_seen_from_Battery_East.jpg) | 2048 × 1280 | 2,000 | 0.6298 | 0.6870 | 17.96 | 22.68 |
| [Fronalpstock](https://commons.wikimedia.org/wiki/File:Fronalpstock_big.jpg) | 2560 × 1150 | 500 | 0.6135 | 0.6424 | 19.64 | 24.28 |
| [Fronalpstock](https://commons.wikimedia.org/wiki/File:Fronalpstock_big.jpg) | 2560 × 1150 | 2,000 | 0.6375 | 0.6731 | 22.61 | 26.40 |
| [Portrait](https://commons.wikimedia.org/wiki/File:Albert_Einstein_Head.jpg) | 1440 × 1920 | 500 | 0.4923 | 0.5284 | 19.17 | 20.79 |
| [Portrait](https://commons.wikimedia.org/wiki/File:Albert_Einstein_Head.jpg) | 1440 × 1920 | 2,000 | 0.5435 | 0.6101 | 21.08 | 23.14 |
| [Hopetoun Falls](https://commons.wikimedia.org/wiki/File:Hopetoun_falls.jpg) | 1920 × 1280 | 500 | 0.4020 | 0.4329 | 17.09 | 18.57 |
| [Hopetoun Falls](https://commons.wikimedia.org/wiki/File:Hopetoun_falls.jpg) | 1920 × 1280 | 2,000 | 0.4323 | 0.4949 | 18.68 | 20.88 |
| [Cat](https://commons.wikimedia.org/wiki/File:Cat_August_2010-4.jpg) | 1920 × 1174 | 500 | 0.7333 | 0.7487 | 23.13 | 24.71 |
| [Cat](https://commons.wikimedia.org/wiki/File:Cat_August_2010-4.jpg) | 1920 × 1174 | 2,000 | 0.7610 | 0.7826 | 25.55 | 27.36 |

The lorikeet was a local project fixture. On the first four photographs
we compared fitting at full canvas size and at 1,280 and 768 pixels on
the long side. The 768-pixel fit led on both measures for both shape
counts. We then held that choice fixed and checked the portrait,
waterfall and cat. None of the seven images were used for training.

The timing comparison includes the change in fitting resolution and both
models. A second check on the first four photos held placement and fitting
resolution constant. A single CPU pass also scored higher than 20 MLX
updates in all eight of those comparisons.

## Full canvas checks

A separate test kept the original 5,388 × 3,368 bridge and 10,109 × 4,542
panorama canvases. We compared the new method with the same model fitting
at full resolution. Both exported decks at each shape count retained the
requested dimensions in the saved scene. The decks contained the expected
gradient ellipses without embedded image media.

For the 500-shape panorama, the working-size limit reduced process RSS
from 4,067 to 641 MiB. On a common 1,536-pixel-wide display grid, SSIM
rose from 0.5903 to 0.6382. At 2,000 shapes it rose from 0.6144 to 0.6928.
The full-resolution comparison on these two largest photos used the CPU
model for both variants. No MLX runs were attempted at 18 or 46 megapixels.

## Repeat a comparison

With the gull photograph saved as `gull.jpg`, these commands produce
matching canvas sizes and explicit previews. The previous path needs
MLX and a working Metal device to reproduce the GPU comparison. Check
the selected backend with verbose logging.

```sh
splatthis gull.jpg --preset fast --target powerpoint --save-json --preview fast.png -o fast.pptx -v
splatthis gull.jpg --preset fast --stages 20 --optimizer-backend mlx --target powerpoint --save-json --preview previous.png -o previous.pptx -v
```

Use `--splats 2000` for the larger shape count. Add the same `--max-edge`
to both commands to match other canvas sizes. For exact numerical scoring,
use `FittedScene.load` on each saved JSON file, render with
`render_splats_numpy` using the saved dimensions, background and colour
space, and call `compute_quality_metrics` before PNG quantization.
