//! Optional CPU kernel for learned._fit. Keep the same f32 intermediates,
//! f64 reductions and first-winner tie break as the NumPy reference.
mod patches;
mod sweep;

use std::slice;

#[derive(Default)]
struct Fit {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    alpha: Vec<f32>,
    rgb: [f32; 3],
    gain: f64,
}

impl Fit {
    fn score(
        &mut self,
        target: &[[f32; 3]],
        pixels: &[[f32; 3]],
        width: usize,
        geometry: &[f64; 5],
        capacity: usize,
    ) -> bool {
        let [x, y, sx, sy, angle] = *geometry;
        if !geometry.iter().all(|v| v.is_finite()) || sx <= 0.0 || sy <= 0.0 {
            return false;
        }
        let (c, s) = (angle.cos(), angle.sin());
        let rx = 3.0 * (sx * c).hypot(sy * s);
        let ry = 3.0 * (sx * s).hypot(sy * c);
        let height = target.len() / width;
        // The centres passed by the placement network lie on the canvas.
        self.x0 = (x - rx) as usize;
        self.y0 = (y - ry) as usize;
        self.x1 = ((x + rx) as usize).saturating_add(1).min(width);
        self.y1 = ((y + ry) as usize).saturating_add(1).min(height);
        if self.x1 <= self.x0 || self.y1 <= self.y0 {
            return false;
        }
        let n = (self.x1 - self.x0) * (self.y1 - self.y0);
        if n > capacity {
            return false;
        }
        self.alpha.clear();
        self.alpha.reserve(n);
        let (c, s) = (c as f32, s as f32);
        let mut rhs = [0.0f64; 3];
        let mut weight = 0.0;
        for j in self.y0..self.y1 {
            let dy = j as f32 - y as f32;
            for i in self.x0..self.x1 {
                let dx = i as f32 - x as f32;
                let u = (c * dx + s * dy) / sx as f32;
                let v = (c * dy - s * dx) / sy as f32;
                let a = -(-(-0.5 * (u * u + v * v)).exp()).exp_m1();
                self.alpha.push(a);
                weight += f64::from(a) * f64::from(a);
                let idx = j * width + i;
                for k in 0..3 {
                    let p = pixels[idx][k];
                    let error = target[idx][k] - p;
                    rhs[k] += f64::from(a) * f64::from(error + a * p);
                }
            }
        }
        self.rgb = rhs.map(|v| (v / weight.max(1e-16)).clamp(0.0, 1.0) as f32);
        self.gain = 0.0;
        for (row, j) in self
            .alpha
            .chunks_exact(self.x1 - self.x0)
            .zip(self.y0..self.y1)
        {
            for (i, &a) in row.iter().enumerate() {
                let idx = j * width + self.x0 + i;
                for k in 0..3 {
                    let p = pixels[idx][k];
                    let delta = a * (self.rgb[k] - p);
                    let error = target[idx][k] - p;
                    self.gain += f64::from(delta) * f64::from(2.0 * error - delta);
                }
            }
        }
        self.gain.is_finite()
    }
}

/// Score all scales at one location. Return a negative index to request a
/// NumPy retry. Only the winning ROI needs a three-channel update buffer.
///
/// # Safety
/// Caller supplies contiguous, aligned buffers: two width*height RGB images,
/// count five-double proposals, eight result doubles and capacity RGB outputs.
/// Writable buffers must be disjoint from all other inputs and each other.
#[no_mangle]
pub unsafe extern "C" fn splatthis_fit_v1(
    target: *const [f32; 3],
    pixels: *const [f32; 3],
    width: usize,
    height: usize,
    proposals: *const [f64; 5],
    count: usize,
    result: *mut [f64; 8],
    updates: *mut [f32; 3],
    capacity: usize,
) -> i32 {
    if width == 0 || height == 0 || !(1..=4).contains(&count) {
        return -1;
    }
    let target = slice::from_raw_parts(target, width * height);
    let pixels = slice::from_raw_parts(pixels, width * height);
    let proposals = slice::from_raw_parts(proposals, count);
    let mut best = Fit::default();
    let mut trial = Fit::default();
    let mut index = 0;
    for (i, g) in proposals.iter().enumerate() {
        if !trial.score(target, pixels, width, g, capacity) {
            return -1;
        }
        if i == 0 || trial.gain > best.gain {
            std::mem::swap(&mut best, &mut trial);
            index = i;
        }
    }
    *result = [
        best.gain,
        best.rgb[0] as f64,
        best.rgb[1] as f64,
        best.rgb[2] as f64,
        best.y0 as f64,
        best.y1 as f64,
        best.x0 as f64,
        best.x1 as f64,
    ];
    let row_len = best.x1 - best.x0;
    for (r, row) in best.alpha.chunks_exact(row_len).enumerate() {
        let start = (r + best.y0) * width + best.x0;
        for (col, &a) in row.iter().enumerate() {
            let pixel = pixels[start + col];
            updates
                .add(r * row_len + col)
                .write(std::array::from_fn(|k| a * (best.rgb[k] - pixel[k])));
        }
    }
    index as i32
}
