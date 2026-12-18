//! Prepare the placement network's 9x9 residual patches at one location.

use std::slice;

fn coordinates(center: usize, step: i32, limit: usize) -> [usize; 9] {
    std::array::from_fn(|i| {
        let delta = (i as isize - 4) * step as isize;
        center.saturating_add_signed(delta).min(limit - 1)
    })
}

/// Sample one to four scales in model order, repeating image edges.
/// The caller supplies the NumPy dot-product denominator. Its float32
/// reduction order can differ from the per-sample einsum below.
///
/// # Safety
/// Both RGB inputs contain width*height aligned pixels. Steps and output
/// have count entries. The writable output must not alias any input.
#[no_mangle]
pub unsafe extern "C" fn splatthis_patches_v1(
    target: *const [f32; 3],
    pixels: *const [f32; 3],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    steps: *const i32,
    count: usize,
    denom: f32,
    output: *mut [f32; 81],
) -> i32 {
    if x >= width || y >= height || !(1..=4).contains(&count) || !denom.is_finite() || denom <= 0.0
    {
        return -1;
    }
    let target = slice::from_raw_parts(target, width * height);
    let pixels = slice::from_raw_parts(pixels, width * height);
    let steps = slice::from_raw_parts(steps, count);
    let output = slice::from_raw_parts_mut(output, count);
    let residual = |i: usize| -> [f32; 3] { std::array::from_fn(|k| target[i][k] - pixels[i][k]) };
    let center = residual(y * width + x);
    for (&step, patch) in steps.iter().zip(output) {
        if !(1..=24).contains(&step) {
            return -1;
        }
        let cols = coordinates(x, step, width);
        let rows = coordinates(y, step, height);
        for (row, py) in patch.chunks_exact_mut(9).zip(rows) {
            for (value, px) in row.iter_mut().zip(cols) {
                let rgb = residual(py * width + px);
                let projection = rgb[0] * center[0] + rgb[1] * center[1] + rgb[2] * center[2];
                *value = (projection / denom).clamp(-1.5, 1.5);
            }
        }
    }
    0
}
