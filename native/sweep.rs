//! Front-to-back tile compositor. Stage two prepares f, q and z for the
//! original NumPy reduction, keeping its float32 summation order.
use std::slice;

/// Composite a consecutive batch of ellipses into a tile in painter order.
///
/// # Safety
/// The three input tables each contain n contiguous, aligned rows. rgb,
/// trans and the optional target contain 3*w*h, w*h and 3*w*h floats.
/// With a target, workspace holds 10*capacity floats. All writable buffers
/// are disjoint from one another and the inputs.
#[no_mangle]
pub unsafe extern "C" fn splatthis_sweep_v1(
    param: *const [f32; 9],
    geom: *const [f32; 6],
    bounds: *const [i32; 4],
    n: usize,
    w: usize,
    h: usize,
    x0: i32,
    y0: i32,
    rgb: *mut f32,
    trans: *mut f32,
    target: *const f32,
    workspace: *mut f32,
    capacity: usize,
) -> i32 {
    if w == 0 || h == 0 || w.saturating_mul(h) > i32::MAX as usize || x0 < 0 || y0 < 0 {
        return 1;
    }
    let p = slice::from_raw_parts(param, n);
    let g = slice::from_raw_parts(geom, n);
    let bb = slice::from_raw_parts(bounds, n);
    let area = w * h;
    let color = slice::from_raw_parts_mut(rgb, 3 * area);
    let t = slice::from_raw_parts_mut(trans, area);
    let features = !target.is_null();
    let img = if features {
        slice::from_raw_parts(target, 3 * area)
    } else {
        &[]
    };
    let mut offset = 0;
    for k in 0..n {
        let [x, y, a, b, _, r, gc, bc, opacity] = p[k];
        let [c, s, _, _, _, _] = g[k];
        let [left, top, right, bottom] = bb[k];
        if left < 0
            || top < 0
            || right > w as i32
            || bottom > h as i32
            || left >= right
            || top >= bottom
        {
            return 1;
        }
        let cnt = ((right - left) * (bottom - top)) as usize;
        if features && offset + cnt > capacity {
            return 2;
        }
        let data = if features {
            slice::from_raw_parts_mut(workspace.add(offset * 10), cnt * 10)
        } else {
            &mut []
        };
        let ratio = a / b - b / a;
        let ratio = ratio / ratio.abs().max(1.0);
        let mut j = 0;
        for row in top..bottom {
            let dy = (y0 as usize + row as usize) as f32 - y;
            for col in left..right {
                let at = row as usize * w + col as usize;
                let dx = (x0 as usize + col as usize) as f32 - x;
                let u = dx * (c / a) + dy * (s / a);
                let v = dy * (c / b) - dx * (s / b);
                let rad = u * u + v * v;
                let depth = if rad > 22.0 {
                    0.0
                } else {
                    opacity * (-0.5 * rad).exp()
                };
                let attenuation = (-depth).exp();
                let weight = t[at] * (1.0 - attenuation);
                if features {
                    data[j] = u;
                    data[cnt + j] = v;
                    data[2 * cnt + j] = u * u;
                    data[3 * cnt + j] = v * v;
                    data[4 * cnt + j] = ratio * u * v;
                    data[5 * cnt + j] = 1.0;
                    data[9 * cnt + j] = weight;
                }
                for (ch, channel) in [r, gc, bc].into_iter().enumerate() {
                    let v = at + ch * area;
                    if features {
                        data[(6 + ch) * cnt + j] = depth * (color[v] + t[at] * channel - img[v]);
                    }
                    color[v] += weight * channel;
                }
                t[at] *= attenuation;
                j += 1;
            }
        }
        offset += cnt;
    }
    0
}
