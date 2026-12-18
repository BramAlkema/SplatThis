# Changelog

## 0.5.0

- Add `--passes N` and `SplatConverter(refinement_passes=N)` to refine
  the same ellipses repeatedly with the bundled correction network. Keep
  one pass for untimed `--preset fast`. With `--preset fast --seconds S`,
  estimate how many complete passes fit before export, up to 64 by default.
  Record the pass limit, completed passes and individual timings.
- Align regular and compact SVG ellipses to pixel centres, including SVGZ
  and the SVG inside an EPUB. Preserve scene coordinates, background and
  embedded populations. See the [developer recipe](docs/refinement.md).

- Defer Torch startup for fast exports and reuse matching preview renders.
  Reduce per-ellipse validation and DrawingML formatting overhead.
- Add optional local Rust kernels for placement input sampling, candidate
  scoring and both compositing passes in the fast preset.
  Keep the NumPy reference implementation in the portable distribution.

- Select MLX automatically on Apple M5 for iterative fitting and the fast
  preset's correction network when Metal is usable. Keep explicit CPU
  selection and record the selected backend in the run manifest.
- Match the classic fitting background across optimizers and refresh MLX
  tile membership before scoring moving ellipses at stage boundaries.

- Reuse identical SVG paints and CSS masks. Add gzip output for `.svgz`
  and support population recovery, browser capture and EPUB input for SVGZ.
- Pack Canvas geometry and share gradient tables without changing the
  drawing commands. Keep a plain numeric fallback for oversized records.
- Add `--compact` for opt-in SVG, EPUB and CSS approximations, and
  `--svg-compact` to control SVG and EPUB together.
- Reduce scene JSON, email HTML and editable slide sizes. Keep the 285-shape
  email default and enforce the HTML size check for larger requests.
- Add a reproducible opacity quantization experiment to the checkout.
  The bundled neural network weights stay unchanged.

## 0.4.0

- Use one learned CPU correction for `--preset fast`. Fit large photos at
  up to 768 pixels per side while keeping the requested output dimensions.
  Use `--preset fast --stages 20` to retain the iterative fit.

- Generate CSS-only HTML with optional compact masks, responsive layout
  and a staggered reveal that respects reduced motion.
- Export all six formats with one fit using `--format all`. Reopen a
  saved scene JSON or run directory with the CLI or `FittedScene.load`.
- Add opt-in PowerPoint and EuroOffice gradient profiles with `--target`.
- Add instant, fast, balanced and quality presets, automatic MLX selection
  and soft time budgets for learned and residual fits. Report the actual
  optimizer, update count and elapsed time in run manifests.
- Add a repeatable 21-image export benchmark and check editable PPTX shapes.
- Compare 500 and 2,000 shapes across all 21 images in the fast mode gallery.
  Include CSS-only HTML, SVG, PowerPoint, EuroOffice and EPUB exports with
  separate fit and export timings. Preserve the 0.3.2 study and its files.

- Export learned or residual initial shapes directly with `--stages 0`.
- Add opt-in residual and learned initialization with a bundled ellipse model.
  Classic initialization remains the default.
- Cache per-stage Torch target statistics and evaluate the final update when
  selecting the best fit. Fix rotated ellipse bounds in NumPy previews.
- Group MLX tiles by ellipse count and accumulate optical depth for faster
  alpha blending. Reduce temporary memory use in windowed SSIM checks.
- Add a standalone calibrated stereo experiment to the source checkout.
- Add dependency-free, fixed-layout EPUB 3 export around the normal script-free
  SVG, including EPUB 3 navigation and EPUB 2 NCX compatibility.
- Add a progressive whole-artwork hover/touch probe and an EPUBCheck-backed
  chameleon fixture without presenting the flat source as inferred 2.5D depth.
- Add a first-spine cover page with live title treatment, a declared RGB PNG
  cover image for Apple Books, and EPUB cover/landmark semantics.
- Recover embedded Gaussian populations from SplatThis EPUB packages.

## 0.3.2

- Make the NUC Forgejo repository canonical for release commits and annotated
  tags.
- Add a guarded release bridge that fast-forwards only GitHub `main` and the
  immutable release tag, then lets the existing GitHub OIDC publisher promote
  the verified artifacts to PyPI.
- Retain GitHub as the public release/code downstream and Pages host while
  keeping all release authority on Forgejo.

## 0.3.1

- Recast the deployed 21-image corpus as a ledger-backed artifact study with
  an abstract, explicit experimental design, aggregate results, limitations,
  reproducibility instructions, and the live gallery as its qualitative
  appendix.
- Add a README showcase comparing the chameleon corpus image as scriptless
  CSS, live SVG, and an editable native PowerPoint deck.
- Allow the release workflow to be retriggered manually when GitHub Actions
  infrastructure loses the original tag-triggered run.

## 0.3.0

Breaking simplification:

- Keep one product path: bitmap to one fitted Gaussian population to direct
  SVG, native PPTX, Canvas HTML, CSS HTML, or CSS-in-EML emission.
- Keep one numerical backend: Torch.
- Reduce runtime dependencies to NumPy, Pillow, and Torch.
- Retain Canvas, CSS, email-safe CSS, and editable PowerPoint as small emitters
  with no additional runtime dependencies.
- Retain MLX optimization, Chromium capture, and population embedding as
  isolated opt-in capabilities with separate extras.
- Retain the macOS OSA screenshotter from `../svg2pptx` as a dependency-free
  native Microsoft PowerPoint capture path for generated PPTX files.
- Remove WebGL/pixel-runtime, fidelity-lab, corpus-publishing, and compatibility
  frameworks.
- Remove generated corpus artifacts, experiment ledgers, research documents,
  and one-off tools from the package repository.
- Replace SciPy and scikit-image feature/metric calls with local NumPy code.
- Replace Black, isort, flake8, and mypy maintenance with Ruff plus pytest.

The 0.2 history remains available in Git.
