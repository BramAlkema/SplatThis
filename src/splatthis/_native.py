"""Optional, locally built Rust kernels. The package works without a compiler."""

import ctypes
import logging
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

_SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
LIBRARY = Path(__file__).with_name("_fit" + _SUFFIX)


@lru_cache(maxsize=1)
def _load(path):
    lib = ctypes.CDLL(str(path))
    ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32
    lib.splatthis_fit_v1.argtypes = [ptr, ptr, size, size, ptr, size, ptr, ptr, size]
    lib.splatthis_patches_v1.argtypes = [
        ptr,
        ptr,
        size,
        size,
        size,
        size,
        ptr,
        size,
        ctypes.c_float,
        ptr,
    ]
    lib.splatthis_sweep_v1.argtypes = [
        ptr,
        ptr,
        ptr,
        size,
        size,
        size,
        integer,
        integer,
        ptr,
        ptr,
        ptr,
        ptr,
        size,
    ]
    for func in (
        lib.splatthis_fit_v1,
        lib.splatthis_patches_v1,
        lib.splatthis_sweep_v1,
    ):
        func.restype = integer
    return lib


def _library():
    mode = os.environ.get("SPLATTHIS_NATIVE", "auto")
    if mode == "0" or (mode == "auto" and not LIBRARY.is_file()):
        return None
    if mode not in ("auto", "1"):
        raise ValueError("SPLATTHIS_NATIVE must be auto, 0 or 1")
    try:
        return _load(LIBRARY)
    except (OSError, AttributeError) as exc:
        if mode == "1":
            raise RuntimeError("Run python tools/build_native.py first") from exc
        logging.getLogger(__name__).warning(
            "Could not load %s. Using NumPy. %s", LIBRARY, exc
        )
        return None


def _canvas(target, pixels):
    if (
        target.ndim != 3
        or target.shape[-1] != 3
        or target.shape != pixels.shape
        or any(
            a.dtype != np.float32 or not a.flags.c_contiguous or not a.flags.aligned
            for a in (target, pixels)
        )
    ):
        return None
    h, w, _ = target.shape
    return (
        target.ctypes.data_as(ctypes.c_void_p),
        pixels.ctypes.data_as(ctypes.c_void_p),
        w,
        h,
    )


def patch_sampler(target, pixels):
    """Return a per-fit sampler whose output is consumed before the next call."""
    lib = _library()
    inputs = _canvas(target, pixels)
    if lib is None or inputs is None:
        return None
    kernel = lib.splatthis_patches_v1
    buffer = np.empty((4, 81), np.float32)
    address = buffer.ctypes.data
    step_array = ctypes.c_int32 * 4

    def sample(x, y, steps):
        # Keep NumPy's three-channel dot product. BLAS may associate the
        # additions differently from the einsum used in the patch itself.
        center = target[y, x] - pixels[y, x]
        denom = max(center @ center, 1e-5)
        count = len(steps)
        if count > 4 or kernel(
            *inputs, x, y, step_array(*steps), count, denom, address
        ):
            raise ValueError("Invalid placement patch request")
        return buffer[:count]

    return sample


def scorer(target, pixels, fallback):
    """Bind the canvas and scratch space for one placement loop."""
    lib = _library()
    inputs = _canvas(target, pixels)
    if lib is None or inputs is None:
        return fallback
    kernel = lib.splatthis_fit_v1
    capacity = min(target.shape[0] * target.shape[1], 512 * 512)
    updates = np.empty((capacity, 3), np.float32)
    result = np.empty(8, np.float64)
    outputs = (result.ctypes.data, updates.ctypes.data, capacity)

    def score(proposals):
        geometries = list(proposals)
        batch = np.asarray(geometries, dtype=np.float64, order="C")
        if batch.shape != (len(geometries), 5):
            return fallback(geometries)
        i = kernel(*inputs, batch.ctypes.data, len(batch), *outputs)
        if i < 0:
            return fallback(geometries)
        y0, y1, x0, x1 = map(int, result[4:])
        rows, cols = y1 - y0, x1 - x0
        delta = updates[: rows * cols].reshape(rows, cols, 3)
        return (
            result[0],
            geometries[i],
            result[1:4].astype(np.float32),
            slice(y0, y1),
            slice(x0, x1),
            delta,
        )

    return score


# Ten float32 planes per covered pixel, bounded to 10 MiB even if a large
# number of ellipses overlap. The forward pass needs no feature buffer.
_TILE_PIXELS = 512 * 512


def composite(p, geom, indices, box, img, errors, out, reduce):
    """Return a composited tile, or None to request the portable sweep."""
    lib = _library()
    if lib is None:
        return None
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if (
        p.ndim != 2
        or p.shape[1] != 9
        or p.dtype != np.float32
        or geom.shape != (len(p), 6)
        or geom.dtype != np.float32
        or indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or min(x0, y0) < 0
        or min(w, h) <= 0
        or max(x1, y1) > 2**31 - 1
        or w * h > (524 * 524 if img is None else _TILE_PIXELS)
        or (img is None) != (out is None)
        or (errors is None) != (out is None)
        or (img is not None and (img.dtype != np.float32 or img.shape != (3, h, w)))
    ):
        return None
    kernel = lib.splatthis_sweep_v1
    color = np.zeros((3, h, w), np.float32)
    trans = np.ones((h, w), np.float32)
    boxes = geom[indices, 2:].astype(np.int32) - np.array(
        [x0, y0, x0, y0], dtype=np.int32
    )
    boxes[:, 0:3:2] = boxes[:, 0:3:2].clip(0, w)
    boxes[:, 1:4:2] = boxes[:, 1:4:2].clip(0, h)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = area > 0
    indices = indices[keep]
    boxes = np.ascontiguousarray(boxes[keep])
    ps = np.ascontiguousarray(p[indices])
    gs = np.ascontiguousarray(geom[indices])
    count = len(ps)
    if not count:
        return color, trans
    total = area[keep].cumsum(dtype=np.int64)
    buf = None
    if img is not None:
        img = np.require(img, requirements=["C", "A"])
        buf = np.empty(min(int(total[-1]), _TILE_PIXELS) * 10, dtype=np.float32)
    start = 0
    while start < count:
        end = (
            count
            if buf is None
            else int(
                total.searchsorted(
                    (int(total[start - 1]) if start else 0) + _TILE_PIXELS, side="right"
                )
            )
        )
        if end <= start:
            raise RuntimeError("The tile exceeds the native workspace")
        status = kernel(
            ps[start:].ctypes.data,
            gs[start:].ctypes.data,
            boxes[start:].ctypes.data,
            end - start,
            w,
            h,
            x0,
            y0,
            color.ctypes.data,
            trans.ctypes.data,
            img.ctypes.data if img is not None else None,
            buf.ctypes.data if buf is not None else None,
            buf.size // 10 if buf is not None else 0,
        )
        if status:
            raise RuntimeError(f"Native compositor rejected tile ({status})")
        if buf is not None:
            pos = 0
            for k, (left, top, right, bottom) in zip(
                indices[start:end], boxes[start:end].tolist()
            ):
                size = (right - left) * (bottom - top)
                view = buf[pos : pos + 10 * size].reshape(10, size)
                pos += 10 * size
                f, q, z = view[:6], view[6:9], view[9]
                e = errors[:, :, top:bottom, left:right].reshape(3, 3, -1)
                # Match the standalone weight array's alignment for the
                # BLAS dot product, including its rounding order.
                reduce(out[k], f, q, e, z.copy())
        start = end
    return color, trans
