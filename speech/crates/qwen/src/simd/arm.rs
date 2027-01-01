//! Keep the polynomial coefficients, FMA order and eight-lane reduction
//! tree of the AVX2 backend, even though NEON vectors only have four lanes.
#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::aarch64::*;
#[inline(always)]
unsafe fn exp(x: float32x4_t) -> float32x4_t {
    let f = vdupq_n_f32;
    let x = vmaxq_f32(f(-87.), vminq_f32(f(88.), x));
    let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
    let r = vfmsq_n_f32(x, n, 0.693145751953125);
    let r = vfmsq_n_f32(r, n, 1.42860677e-6);
    let mut p = f(1. / 5040.);
    for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        p = vfmaq_f32(f(c), p, r)
    }
    let pow = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)));
    vmulq_f32(p, vreinterpretq_f32_s32(pow))
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn swiglu(up: &[f32], gate: &[f32], row: &mut [f32]) {
    for i in (0..64).step_by(4) {
        let u = vld1q_f32(up.as_ptr().add(i));
        let g = vld1q_f32(gate.as_ptr().add(i));
        let den = vaddq_f32(vdupq_n_f32(1.), exp(vnegq_f32(g)));
        vst1q_f32(row.as_mut_ptr().add(i), vmulq_f32(u, vdivq_f32(g, den)))
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn snake(row: &mut [f32], a: &[f32], b: &[f32]) {
    for i in (0..row.len()).step_by(4) {
        let x = vld1q_f32(row.as_ptr().add(i));
        let u = vmulq_f32(x, vld1q_f32(a.as_ptr().add(i)));
        let n = vrndnq_f32(vmulq_n_f32(u, std::f32::consts::FRAC_1_PI));
        let r = vfmsq_n_f32(u, n, 3.1415927410125732);
        let r = vfmsq_n_f32(r, n, -8.742278e-8);
        let r2 = vmulq_f32(r, r);
        let mut p = vdupq_n_f32(1. / 6227020800.);
        for c in [
            -1. / 39916800.,
            1. / 362880.,
            -1. / 5040.,
            1. / 120.,
            -1. / 6.,
            1.,
        ] {
            p = vfmaq_f32(vdupq_n_f32(c), p, r2)
        }
        let s = vmulq_f32(r, p);
        vst1q_f32(
            row.as_mut_ptr().add(i),
            vfmaq_f32(x, vmulq_f32(s, s), vld1q_f32(b.as_ptr().add(i))),
        )
    }
}
#[inline(always)]
unsafe fn sum(x: float32x4_t) -> f32 {
    vaddv_f32(vadd_f32(vget_low_f32(x), vget_high_f32(x)))
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn attention_128(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
) {
    let mut max = f32::NEG_INFINITY;
    for (i, s) in scores.iter_mut().enumerate() {
        let mut acc = [vdupq_n_f32(0.); 8];
        for u in 0..4 {
            for j in 0..8 {
                let d = u * 32 + j * 4;
                acc[j] = vfmaq_f32(
                    acc[j],
                    vld1q_f32(q.as_ptr().add(d)),
                    vld1q_f32(k.as_ptr().add(128 * i + d)),
                );
            }
        }
        let half = |j: usize| {
            vaddq_f32(
                vaddq_f32(acc[j], acc[j + 2]),
                vaddq_f32(acc[j + 4], acc[j + 6]),
            )
        };
        *s = sum(vaddq_f32(half(0), half(1))) * (1. / 128f32.sqrt());
        max = max.max(*s);
    }
    let mut total = [vdupq_n_f32(0.); 2];
    let mut chunks = scores.chunks_exact_mut(8);
    for row in &mut chunks {
        for j in 0..2 {
            let p = row.as_mut_ptr().add(j * 4);
            let e = exp(vsubq_f32(vld1q_f32(p), vdupq_n_f32(max)));
            total[j] = vaddq_f32(total[j], e);
            vst1q_f32(p, e)
        }
    }
    let mut den = sum(vaddq_f32(total[0], total[1]));
    for s in chunks.into_remainder() {
        *s = (*s - max).exp();
        den += *s
    }
    let inv = 1. / den;
    for half in 0..2 {
        let mut acc = [vdupq_n_f32(0.); 16];
        for (i, &w) in scores.iter().enumerate() {
            let p = v.as_ptr().add(128 * i + 64 * half);
            for j in 0..16 {
                acc[j] = vfmaq_n_f32(acc[j], vld1q_f32(p.add(4 * j)), w)
            }
        }
        for j in 0..16 {
            vst1q_f32(
                out.as_mut_ptr().add(64 * half + 4 * j),
                vmulq_n_f32(acc[j], inv),
            )
        }
    }
}
