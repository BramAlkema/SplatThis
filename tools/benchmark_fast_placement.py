"""Compare the experimental tile/scale selector with ordinary fast SVG at equal count."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter

from splatthis import FittedScene, fast, learned

if __package__:
    from .budget_controller import Source
    from .early_placement import Selector, load_model
    from .train_budget_controller import score
    from .train_ellipse_value import digest, sources
else:
    from budget_controller import Source
    from early_placement import Selector, load_model
    from train_budget_controller import score
    from train_ellipse_value import digest, sources


def convert(path, dest, count, selector, predict):
    start = perf_counter()
    src = Source.load(path)
    begin = perf_counter()
    placed = src.place(cap=count, selector=selector)
    elapsed = perf_counter() - begin
    shapes = fast.refine(placed, src.image, src.background, predict=predict)
    scene = FittedScene(
        fast.on_canvas(shapes, src.grid, src.canvas),
        *src.canvas,
        src.background,
        compositing_space="srgb",
    )
    scene.export(dest, "svg")
    total = perf_counter() - start
    if len(shapes) != count or dest.read_bytes().count(b"<ellipse ") != count:
        raise ValueError(f"{path} did not yield {count} ellipses")
    fits = (
        selector.fits
        if selector
        else sum(len(learned._steps(*src.grid, i)) for i in range(count))
    )
    return dict(
        file=dest.name,
        grid=src.grid,
        sha256=digest(dest),
        bytes=dest.stat().st_size,
        fits=fits,
        seconds=total,
        placement=elapsed,
    )


def measure(path, out, count, model, predict, repeats, index):
    rows = {}
    for rep in range(repeats):
        for name in ("ordinary", "selected")[:: (-1) ** (rep + index)]:
            selector = Selector(model) if name == "selected" else None
            dest = out / f"{index}-{path.stem}-{name}.svg"
            row = convert(path, dest, count, selector, predict)
            record = rows.setdefault(name, dict(**row, times=[], placement_times=[]))
            if record["sha256"] != row["sha256"]:
                raise RuntimeError(f"Different repeated export for {dest}")
            record["times"].append(row["seconds"])
            record["placement_times"].append(row["placement"])
    for row in rows.values():
        row["seconds"] = median(row["times"])
        row["placement"] = median(row["placement_times"])
    score(path, dict(grid=rows["ordinary"]["grid"], rows=list(rows.values())), out)
    a, b = rows["ordinary"], rows["selected"]
    return dict(
        image=path.name,
        sha256=digest(path),
        **rows,
        seconds_saved=1 - b["seconds"] / a["seconds"],
        bytes_change=b["bytes"] / a["bytes"] - 1,
        ssim_change=b["ssim"] - a["ssim"],
        psnr_change=b["psnr"] - a["psnr"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument(
        "--photos", type=Path, help="Also use eight BSDS500 validation images"
    )
    parser.add_argument("--splats", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--backend", choices=("numpy", "mlx", "auto"), default="auto")
    args = parser.parse_args()
    if args.repeats < 1 or args.splats < 1:
        parser.error("Use positive counts")
    if args.photos:
        paths = [p for p, _ in sources(args.photos, "val")]
        random.Random(421).shuffle(paths)
        if len(paths) < 56:
            parser.error("Expected the BSDS500 validation partition")
        args.images.extend(paths[48:56])
    args.out.mkdir(parents=True, exist_ok=False)
    model = load_model(args.placement)
    backend, predict = learned.batched_predictor(args.backend)
    if args.backend == "mlx" and backend != "mlx":
        parser.error("MLX requested but unavailable")
    src = Source.load(args.images[0])
    fast.refine(
        src.place(cap=128, selector=Selector(model)),
        src.image,
        src.background,
        predict=predict,
    )
    rows = []
    report = dict(
        count=args.splats,
        network=backend,
        selector_sha256=digest(args.placement),
        images=rows,
    )
    for i, path in enumerate(args.images):
        r = measure(path, args.out, args.splats, model, predict, args.repeats, i)
        rows.append(r)
        print(
            path.name,
            *(
                f"{r[k]:.6f}"
                for k in ("seconds_saved", "bytes_change", "ssim_change", "psnr_change")
            ),
            flush=True,
        )
        (args.out / "results.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
