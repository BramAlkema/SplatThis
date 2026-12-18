"""NumPy rendering for previews, exports and validation."""

from typing import List, Optional

import numpy as np

from .color import linear_to_srgb_float32, srgb_to_linear_float32
from .splat import GaussianSplat


def render_splats_numpy(
    splats: List[GaussianSplat],
    width: int,
    height: int,
    background_linear_rgb: Optional[np.ndarray] = None,
    footprint_sigma: float = 3.0,
    compositing_space: str = "linear",
) -> np.ndarray:
    """
    Simple NumPy renderer for validation and debugging.

    Args:
        splats: List of splats
        width: Image width
        height: Image height

    Returns:
        Rendered image [H, W, 3]
    """
    if background_linear_rgb is None:
        background = np.zeros(3, dtype=np.float32)
    else:
        background = np.asarray(background_linear_rgb, dtype=np.float32).reshape(-1)
        if background.size != 3:
            raise ValueError("background_linear_rgb must have 3 values")
        background = np.clip(background, 0.0, 1.0).astype(np.float32)

    if not splats:
        return (
            np.broadcast_to(background.reshape(1, 1, 3), (height, width, 3))
            .astype(np.float32)
            .copy()
        )

    if compositing_space == "srgb":
        background = linear_to_srgb_float32(background)
    # Create output image and transmittance for alpha-over.
    output = np.zeros((height, width, 3), dtype=np.float32)
    transmittance = np.ones((height, width), dtype=np.float32)

    # Composite low-importance -> high-importance.
    ordered = sorted(splats, key=lambda s: float(s.importance))

    for splat in ordered:
        raw = splat.to_raw_splat()
        cx = float(np.clip(raw.x, 0.0, width - 1.0))
        cy = float(np.clip(raw.y, 0.0, height - 1.0))
        sx = max(float(raw.sx), 1e-4)
        sy = max(float(raw.sy), 1e-4)
        theta = float(raw.theta)

        cos_t = float(np.cos(theta))
        sin_t = float(np.sin(theta))
        extent = max(1.0, footprint_sigma)
        radius_x = int(np.ceil(extent * np.hypot(sx * cos_t, sy * sin_t)))
        radius_y = int(np.ceil(extent * np.hypot(sx * sin_t, sy * cos_t)))
        x0 = max(0, int(np.floor(cx - radius_x)))
        x1 = min(width, int(np.ceil(cx + radius_x + 1)))
        y0 = max(0, int(np.floor(cy - radius_y)))
        y1 = min(height, int(np.ceil(cy + radius_y + 1)))
        if x0 >= x1 or y0 >= y1:
            continue

        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dx = gx - cx
        dy = gy - cy
        u = cos_t * dx + sin_t * dy
        v = -sin_t * dx + cos_t * dy
        quadratic = (u * u) / (sx * sx) + (v * v) / (sy * sy)

        density = np.clip(float(raw.a), 0.0, 1.0) * np.exp(-0.5 * quadratic)
        layer_alpha = 1.0 - np.exp(-density)
        local_trans = transmittance[y0:y1, x0:x1]
        contrib = local_trans * layer_alpha
        color = np.array([raw.r, raw.g, raw.b], dtype=np.float32).reshape(1, 1, 3)

        if compositing_space == "srgb":
            color = linear_to_srgb_float32(color)
        output[y0:y1, x0:x1] += contrib[..., None] * color
        transmittance[y0:y1, x0:x1] = local_trans * (1.0 - layer_alpha)

    output += transmittance[..., None] * background.reshape(1, 1, 3)
    if compositing_space == "srgb":
        return srgb_to_linear_float32(output)
    return np.clip(output, 0.0, 1.0).astype(np.float32)
