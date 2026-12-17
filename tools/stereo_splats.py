"""Experimental stereo reconstruction from a calibrated rectified image pair.

Outputs a coloured point cloud and a Gaussian PLY in the left camera frame.
The matcher needs NumPy 2 and SciPy. Only --demo uses scikit-image.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def census(rgb):
    g = ndi.gaussian_filter(np.mean(rgb, axis=2, dtype=np.float32), 0.75)
    bits = np.zeros_like(g, dtype=np.uint32)
    padded = np.pad(g, 2, mode="edge")
    h, w = g.shape
    for j in range(5):
        for i in range(5):
            if (i, j) != (2, 2):
                bits = bits * 2 + (padded[j : j + h, i : i + w] < g)
    return g, bits


def match(left, right, nd=80):
    g, a = census(left)
    gr, b = census(right)
    h, w = g.shape
    cost = np.full((nd, h, w), 48, dtype=np.float32)
    for k in range(nd):
        raw = np.bitwise_count(a[:, k:] ^ b[:, : w - k]) + np.minimum(
            np.abs(g[:, k:] - gr[:, : w - k]) * 0.25, 8
        )
        cost[k, :, k:] = ndi.uniform_filter(raw, size=5)
    C = np.ascontiguousarray(cost.transpose(1, 2, 0))
    del cost
    agg = np.zeros_like(C)
    # Four-path semi-global matching with an intensity-adaptive jump penalty.
    for axis in (0, 1):
        for direction in (1, -1):
            paths = [m.swapaxes(0, axis)[::direction] for m in (C, agg, g)]
            prev = paths[0][0]
            paths[1][0] += prev
            for i in range(1, len(paths[0])):
                best = prev.min(axis=1, keepdims=True)
                jump = 7 + 32 / (1 + abs(paths[2][i] - paths[2][i - 1])[:, None] / 10)
                m = np.minimum(prev, best + jump)
                np.minimum(m[:, 1:], prev[:, :-1] + 2.5, out=m[:, 1:])
                np.minimum(m[:, :-1], prev[:, 1:] + 2.5, out=m[:, :-1])
                prev = paths[0][i] + (m - best)
                paths[1][i] += prev
    del C, paths
    y, x = np.indices((h, w))
    j = agg.argmin(2)
    lo = agg[y, x, np.maximum(j - 1, 0)]
    mid = agg[y, x, j]
    hi = agg[y, x, np.minimum(j + 1, nd - 1)]
    delta = 0.5 * (lo - hi) / np.maximum(lo + hi - 2 * mid, 1e-4)
    d = ndi.median_filter((j + np.clip(delta, -0.5, 0.5)).astype(np.float32), size=3)
    # Reciprocal winner using the same cost volume in right coordinates.
    rightwinner = np.zeros_like(j)
    mincost = np.full((h, w), np.inf, np.float32)
    for k in range(nd):
        vals = agg[:, k:, k]
        better = vals < mincost[:, : w - k]
        rightwinner[:, : w - k][better] = k
        mincost[:, : w - k][better] = vals[better]
    xr = np.rint(x - d).astype(int)
    ok = (
        (d > 0)
        & (d < nd - 1)
        & (xr >= 0)
        & (np.abs(d - rightwinner[y, np.maximum(0, xr)]) < 1.6)
        & (mid < 45)
    )
    return d, ok


def ply(path, coords, colour, sigma, gs):
    fields = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    head = [
        "ply",
        "format binary_little_endian 1.0",
        "comment camera x right y down z forward in metres",
        f"element vertex {len(coords)}",
    ]
    if gs:
        head += ["property float " + s for s in fields.split()]
        payload = np.zeros((len(coords), 17), dtype="<f4")
        payload[:, :3] = coords
        payload[:, 6:9] = (colour / 255.0 - 0.5) / 0.28209479177387814
        payload[:, 9] = np.log(0.97 / 0.03)
        payload[:, 10:13] = np.log(sigma[:, None] * [1, 1, 0.15])
        payload[:, 13] = 1
    else:
        head += ["property float " + s for s in "xyz"] + [
            "property uchar " + s for s in ("red", "green", "blue")
        ]
        payload = np.empty(
            len(coords), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))]
        )
        payload["xyz"] = coords
        payload["rgb"] = colour
    with path.open("wb") as file:
        file.write(("\n".join(head + ["end_header"]) + "\n").encode())
        file.write(payload.tobytes())


def reconstruct(
    left, right, out, *, focal_px, cx, cy, baseline_m, offset_px=0, disparities=80
):
    """Use x_left - x_right disparity and cx_right - cx_left offset, in pixels."""
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Both inputs must be RGB images of the same size")
    if (
        not np.isfinite([focal_px, cx, cy, baseline_m, offset_px]).all()
        or min(focal_px, baseline_m) <= 0
    ):
        raise ValueError(
            "Use finite calibration values and positive focal length and baseline"
        )
    if not 3 <= disparities <= left.shape[1]:
        raise ValueError("Disparity count must be between 3 and the image width")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory. {out} already exists")
    disparity, accepted = match(left, right, disparities)
    accepted &= disparity + offset_px > 0
    # Subsample accepted pixel centres at a fixed three-pixel spacing.
    y, x = np.where(accepted[1::3, 1::3])
    if not len(x):
        raise ValueError("No consistent stereo points found")
    x, y = 3 * x + 1, 3 * y + 1
    z = focal_px * baseline_m / (disparity[y, x] + offset_px)
    coords = np.column_stack(((x - cx) * z / focal_px, (y - cy) * z / focal_px, z))
    colour = (
        ndi.gaussian_filter(left.astype("f4"), (0.85, 0.85, 0))[y, x]
        .round()
        .astype("u1")
    )
    sigma = z / focal_px * 2.35
    out.mkdir(parents=True)
    ply(out / "gaussians.ply", coords, colour, sigma, True)
    ply(out / "points.ply", coords, colour, sigma, False)
    summary = dict(
        accepted=int(accepted.sum()),
        points=len(x),
        focal_px=focal_px,
        cx=cx,
        cy=cy,
        baseline_m=baseline_m,
        offset_px=offset_px,
        disparities=disparities,
    )
    (out / "scene.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, nargs="?")
    parser.add_argument("right", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use the calibrated Middlebury motorcycle pair",
    )
    parser.add_argument("--focal-px", type=float)
    parser.add_argument("--cx", type=float, help="Left principal point x, in pixels")
    parser.add_argument("--cy", type=float, help="Left principal point y, in pixels")
    parser.add_argument("--baseline-m", type=float)
    parser.add_argument(
        "--offset-px", type=float, help="Right cx minus left cx, in pixels (default 0)"
    )
    parser.add_argument(
        "--disparities",
        type=int,
        default=80,
        help="Search from zero up to this many pixels, exclusive",
    )
    args = parser.parse_args(argv)
    calibration = [args.focal_px, args.cx, args.cy, args.baseline_m]
    if args.demo:
        if any(
            v is not None for v in [args.left, args.right, args.offset_px, *calibration]
        ):
            parser.error("--demo supplies both images and calibration")
        from skimage import data

        # The third return value is reference disparity. Never use it to reconstruct.
        left, right, _ = data.stereo_motorcycle()
        focal, cx, cy, baseline, offset = 994.978, 311.193, 254.877, 0.193001, 31.086
    else:
        if None in [args.left, args.right, *calibration]:
            parser.error(
                "Provide left right --focal-px --cx --cy --baseline-m or use --demo"
            )
        with Image.open(args.left) as a, Image.open(args.right) as b:
            left, right = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
        focal, cx, cy, baseline = calibration
        offset = args.offset_px or 0
    try:
        summary = reconstruct(
            left,
            right,
            args.out,
            focal_px=focal,
            cx=cx,
            cy=cy,
            baseline_m=baseline,
            offset_px=offset,
            disparities=args.disparities,
        )
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
