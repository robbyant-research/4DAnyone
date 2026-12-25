//! CPU side of the browser 4DGS player.
//!
//! `prepare` runs once per model and mirrors `covariance4()` in
//! `fdanyone/reconstruction/gaussian.py`: it turns each stored 4D Gaussian into
//! the time-conditioned 3D Gaussian the renderer needs (spatial covariance,
//! velocity, temporal variance). `sort` runs once per displayed frame: it keeps
//! the Gaussians that exist at that time and orders them back to front.
//!
//! No bindings layer: JavaScript calls these exports with raw pointers into the
//! module's linear memory.

use std::alloc::{alloc as system_alloc, dealloc as system_dealloc, Layout};

const ALIGN: usize = 16;
const BUCKETS: usize = 1 << 16;

#[no_mangle]
pub extern "C" fn alloc(bytes: usize) -> *mut u8 {
    unsafe { system_alloc(Layout::from_size_align_unchecked(bytes.max(1), ALIGN)) }
}

#[no_mangle]
pub unsafe extern "C" fn free(pointer: *mut u8, bytes: usize) {
    system_dealloc(pointer, Layout::from_size_align_unchecked(bytes.max(1), ALIGN));
}

/// IEEE 754 half to single precision.
#[inline]
fn half(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exponent = ((bits >> 10) & 0x1f) as u32;
    let mantissa = (bits & 0x3ff) as u32;
    let value = if exponent == 0 {
        if mantissa == 0 {
            sign
        } else {
            let mut biased = 113u32;
            let mut shifted = mantissa;
            while shifted & 0x400 == 0 {
                shifted <<= 1;
                biased -= 1;
            }
            sign | (biased << 23) | ((shifted & 0x3ff) << 13)
        }
    } else if exponent == 31 {
        sign | 0x7f80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 112) << 23) | (mantissa << 13)
    };
    f32::from_bits(value)
}

#[inline]
fn unit(q: [f64; 4]) -> [f64; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-12);
    [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm]
}

/// Fill four RGBA32F texel buffers, `count` texels each:
///
/// * `t0` = x, y, z, time centre
/// * `t1` = velocity x, y, z, and -0.5 / temporal variance
/// * `t2` = covariance xx, xy, xz, yy
/// * `t3` = covariance yz, zz, opacity (after sigmoid), squared time radius
///
/// A Gaussian is active at time `t` when `(t - centre)^2 < radius^2`, which is
/// the stored marginal threshold solved for time: `window` is `-2 ln(threshold)`.
#[no_mangle]
pub unsafe extern "C" fn prepare(
    count: usize,
    xyz: *const f32,
    time: *const f32,
    scale: *const u16,
    time_scale: *const f32,
    left: *const u16,
    right: *const u16,
    opacity: *const u16,
    window: f32,
    t0: *mut f32,
    t1: *mut f32,
    t2: *mut f32,
    t3: *mut f32,
) {
    for i in 0..count {
        let s = [
            (half(*scale.add(i * 3)) as f64).exp(),
            (half(*scale.add(i * 3 + 1)) as f64).exp(),
            (half(*scale.add(i * 3 + 2)) as f64).exp(),
            (*time_scale.add(i) as f64).exp(),
        ];
        let [a, b, c, d] = unit([
            half(*left.add(i * 4)) as f64,
            half(*left.add(i * 4 + 1)) as f64,
            half(*left.add(i * 4 + 2)) as f64,
            half(*left.add(i * 4 + 3)) as f64,
        ]);
        let [p, q, r, w] = unit([
            half(*right.add(i * 4)) as f64,
            half(*right.add(i * 4 + 1)) as f64,
            half(*right.add(i * 4 + 2)) as f64,
            half(*right.add(i * 4 + 3)) as f64,
        ]);
        let l = [[a, -b, -c, -d], [b, a, -d, c], [c, d, a, -b], [d, -c, b, a]];
        let m = [[p, q, r, w], [-q, p, -w, r], [-r, w, p, -q], [-w, -r, q, p]];
        // F = L M diag(s); the joint 4D covariance is F F^T.
        let mut f = [[0f64; 4]; 4];
        for row in 0..4 {
            for column in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += l[row][k] * m[k][column];
                }
                f[row][column] = sum * s[column];
            }
        }
        let joint = |row: usize, column: usize| -> f64 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += f[row][k] * f[column][k];
            }
            sum
        };
        let variance = joint(3, 3);
        let cross = [joint(0, 3), joint(1, 3), joint(2, 3)];
        let velocity = [cross[0] / variance, cross[1] / variance, cross[2] / variance];
        let spatial = |row: usize, column: usize| (joint(row, column) - cross[row] * velocity[column]) as f32;

        let o = i * 4;
        *t0.add(o) = *xyz.add(i * 3);
        *t0.add(o + 1) = *xyz.add(i * 3 + 1);
        *t0.add(o + 2) = *xyz.add(i * 3 + 2);
        *t0.add(o + 3) = *time.add(i);
        *t1.add(o) = velocity[0] as f32;
        *t1.add(o + 1) = velocity[1] as f32;
        *t1.add(o + 2) = velocity[2] as f32;
        *t1.add(o + 3) = (-0.5 / variance) as f32;
        *t2.add(o) = spatial(0, 0);
        *t2.add(o + 1) = spatial(0, 1);
        *t2.add(o + 2) = spatial(0, 2);
        *t2.add(o + 3) = spatial(1, 1);
        *t3.add(o) = spatial(1, 2);
        *t3.add(o + 1) = spatial(2, 2);
        *t3.add(o + 2) = (1.0 / (1.0 + (-(half(*opacity.add(i)) as f64)).exp())) as f32;
        *t3.add(o + 3) = (window as f64 * variance) as f32;
    }
}

/// Write the indices of the Gaussians that exist at `time` and lie between the
/// near and far planes into `out`, farthest first. `row` and `offset` are the
/// camera's forward axis and translation, so depth is `row . position + offset`.
/// `depth` and `index` are scratch buffers of `count` entries. Returns how many
/// indices were written.
#[no_mangle]
pub unsafe extern "C" fn sort(
    count: usize,
    t0: *const f32,
    t1: *const f32,
    t3: *const f32,
    time: f32,
    row_x: f32,
    row_y: f32,
    row_z: f32,
    offset: f32,
    near: f32,
    far: f32,
    min_opacity: f32,
    depth: *mut f32,
    index: *mut u32,
    out: *mut u32,
) -> usize {
    let mut active = 0usize;
    let mut nearest = f32::INFINITY;
    let mut farthest = f32::NEG_INFINITY;
    for i in 0..count {
        let o = i * 4;
        let dt = time - *t0.add(o + 3);
        if !(dt * dt < *t3.add(o + 3)) || *t3.add(o + 2) < min_opacity {
            continue;
        }
        let z = row_x * (*t0.add(o) + *t1.add(o) * dt)
            + row_y * (*t0.add(o + 1) + *t1.add(o + 1) * dt)
            + row_z * (*t0.add(o + 2) + *t1.add(o + 2) * dt)
            + offset;
        if !(z > near && z < far) {
            continue;
        }
        *depth.add(active) = z;
        *index.add(active) = i as u32;
        active += 1;
        nearest = nearest.min(z);
        farthest = farthest.max(z);
    }
    if active == 0 {
        return 0;
    }
    // Counting sort on quantised depth; bucket 0 holds the farthest Gaussians.
    static mut COUNTS: [u32; BUCKETS] = [0; BUCKETS];
    let counts = &mut *core::ptr::addr_of_mut!(COUNTS);
    counts.fill(0);
    let scale = (BUCKETS - 1) as f32 / (farthest - nearest).max(1e-9);
    for k in 0..active {
        let bucket = ((farthest - *depth.add(k)) * scale) as usize;
        // Reuse the depth slot for the bucket so the second pass skips the float math.
        *(depth.add(k) as *mut u32) = bucket as u32;
        counts[bucket] += 1;
    }
    let mut start = 0u32;
    for slot in counts.iter_mut() {
        let size = *slot;
        *slot = start;
        start += size;
    }
    for k in 0..active {
        let bucket = *(depth.add(k) as *const u32) as usize;
        *out.add(counts[bucket] as usize) = *index.add(k);
        counts[bucket] += 1;
    }
    active
}
