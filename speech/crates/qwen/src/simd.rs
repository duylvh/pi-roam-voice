//! Vector pointwise operations with portable scalar fallbacks.
use crate::pool::Pool;
#[cfg(target_arch = "aarch64")]
mod arm;
#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "aarch64")]
use arm as vector;
#[cfg(target_arch = "x86_64")]
use x86 as vector;
#[inline]
pub fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    return std::arch::is_aarch64_feature_detected!("neon");
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}
pub fn swiglu(p: &Pool, x: &[f32], ff: usize) -> Vec<f32> {
    let mut y = vec![0.; x.len() / 2];
    assert!(ff % 64 == 0 && x.len() % (2 * ff) == 0);
    let run = |start: usize, out: &mut [f32]| {
        for (i, row) in out.chunks_exact_mut(64).enumerate() {
            let off = (start + i) * 64;
            let j = off + off / ff * ff;
            let up = &x[j..][..64];
            let gate = &x[j + ff..][..64];
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            if fast() {
                unsafe { vector::swiglu(up, gate, row) }
                continue;
            }
            for i in 0..64 {
                row[i] = up[i] * crate::graph::silu(gate[i])
            }
        }
    };
    if y.len() >= 16000
        || (y.len() > ff && ff / 64 >= p.n() && crate::mat::Isa::detect() == crate::mat::Isa::Vnni)
    {
        p.chunks(&mut y, 64, run)
    } else {
        run(0, &mut y)
    }
    y
}
pub fn snake(row: &mut [f32], a: &[f32], b: &[f32]) {
    assert_eq!(row.len(), a.len());
    assert_eq!(row.len(), b.len());
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fast() && row.len() % 8 == 0 {
        unsafe { vector::snake(row, a, b) }
        return;
    }
    for (i, x) in row.iter_mut().enumerate() {
        let s = (*x * a[i]).sin();
        *x += s * s * b[i]
    }
}
pub fn attention(q: &[f32], k: &[f32], v: &[f32], scores: &mut [f32], out: &mut [f32]) {
    let d = q.len();
    assert_eq!(d, out.len());
    assert_eq!(k.len(), v.len());
    assert_eq!(k.len(), scores.len() * d);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if fast() && d == 128 {
        unsafe { vector::attention_128(q, k, v, scores, out) }
        return;
    }
    let scale = (d as f32).sqrt().recip();
    let mut max = f32::NEG_INFINITY;
    for (z, key) in scores.iter_mut().zip(k.chunks_exact(d)) {
        *z = crate::graph::dot(q, key) * scale;
        max = max.max(*z)
    }
    let mut sum = 0.;
    for value in scores.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    out.fill(0.);
    for (&a, value) in scores.iter().zip(v.chunks_exact(d)) {
        for (k, s) in out.iter_mut().zip(value) {
            *k += a * s;
        }
    }
    for x in out {
        *x *= 1. / sum;
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn gated64(up: &[f32], gate: &[f32], row: &mut [f32; 64]) {
    debug_assert!(up.len() == 64 && gate.len() == 64);
    unsafe { x86::swiglu(up, gate, row) }
}
#[cfg(target_arch = "x86_64")]
pub(crate) fn pair(
    a: &[f32],
    b: &[f32],
    k: &[f32],
    v: &[f32],
    sa: &mut [f32],
    sb: &mut [f32],
    ya: &mut [f32],
    yb: &mut [f32],
) {
    assert!(fast() && a.len() == 128 && b.len() == 128 && ya.len() == 128 && yb.len() == 128);
    assert!(k.len() == v.len() && sb.len() == sa.len() + 1 && k.len() == 128 * sb.len());
    unsafe { x86::pair(a, b, k, v, sa, sb, ya, yb) }
}
