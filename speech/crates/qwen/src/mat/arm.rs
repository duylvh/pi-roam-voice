//! Same packed quads, correction and floating-point order as x86. SDOT uses
//! the four bytes of one activation lane against four output columns. I8MM
//! builds pairs of K=8 vectors locally; no second weight pack is needed.
//! All kernels write disjoint rows or whole 16-column tiles from mul_as.
#![allow(unsafe_op_in_unsafe_fn)]
use super::{Act, Mat};
use std::arch::{aarch64::*, asm};

// Rust's dotprod and i8mm intrinsics are unstable on the minimum toolchain.
#[inline(always)]
unsafe fn dot<const L: usize>(mut c: int32x4_t, w: int8x16_t, x: int8x16_t) -> int32x4_t {
    asm!("sdot {c:v}.4s, {w:v}.16b, {x:v}.4b[{lane}]", c=inout(vreg)c,w=in(vreg)w,x=in(vreg)x,lane=const L,options(pure,nomem,nostack));
    c
}
#[inline(always)]
unsafe fn mm(mut c: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
    asm!("smmla {c:v}.4s, {x:v}.16b, {w:v}.16b", c=inout(vreg)c,w=in(vreg)w,x=in(vreg)x,options(pure,nomem,nostack));
    c
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn quant(x: &[f32], y: &mut [u8], four: bool) -> (f32, i32) {
    debug_assert!(x.len() == y.len() && x.len() % 16 == 0);
    let mut peaks = [vdupq_n_f32(0.); 4];
    for i in (0..x.len()).step_by(16) {
        for j in 0..4 {
            peaks[j] = vmaxq_f32(peaks[j], vabsq_f32(vld1q_f32(x.as_ptr().add(i + j * 4))))
        }
    }
    let s = vmaxvq_f32(vmaxq_f32(
        vmaxq_f32(peaks[0], peaks[1]),
        vmaxq_f32(peaks[2], peaks[3]),
    ))
    .max(1e-30)
        / 127.;
    let inv = s.recip();
    let mut sum = vdupq_n_s16(0);
    for i in (0..x.len()).step_by(16) {
        let get = |j| {
            vqmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(
                vld1q_f32(x.as_ptr().add(i + j)),
                inv,
            )))
        };
        let lo = vmovn_s16(vcombine_s16(get(0), get(4)));
        let hi = vmovn_s16(vcombine_s16(get(8), get(12)));
        let mut q = vcombine_s8(lo, hi);
        if four {
            sum = vpadalq_s8(sum, q)
        } else {
            q = veorq_s8(q, vdupq_n_s8(-128))
        }
        vst1q_s8(y.as_mut_ptr().add(i).cast(), q)
    }
    (s, vaddlvq_s16(sum) * 8)
}

#[inline(always)]
unsafe fn kernel<const G: usize, const R: usize, const MM: bool>(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    r: usize,
    t: usize,
) {
    // G=0 denotes Q8. G=32 or 64 uses biased nibbles and a per-group correction.
    let k = mat.k;
    let g = if G == 0 { k } else { G };
    let groups = k / g;
    let mut sums = [[vdupq_n_f32(0.); 4]; R];
    let weights = mat
        .w
        .lines()
        .as_ptr()
        .cast::<i8>()
        .add(t * k * if G == 0 { 16 } else { 8 });
    let mask = vdupq_n_s8(15);
    for b in 0..groups {
        let x = a.data.as_ptr().add(r * k + b * g).cast::<i8>();
        let w = weights.add(b * g * 8);
        let mut acc = [[vdupq_n_s32(0); 4]; R];
        if MM {
            for i in 0..g / 8 {
                let mut acts = [vdupq_n_s8(0); R];
                for j in (0..R).step_by(2) {
                    let p = x.add(j * k + 8 * i);
                    let pair = vcombine_s8(vld1_s8(p), vld1_s8(p.add(k)));
                    acts[j] = if G == 0 {
                        veorq_s8(pair, vdupq_n_s8(-128))
                    } else {
                        pair
                    };
                }
                for l in 0..4 {
                    let p = w.add(i * if G == 0 { 128 } else { 64 } + 16 * l);
                    let q = vld1q_s8(p);
                    let (lo, hi) = if G == 0 {
                        (q, vld1q_s8(p.add(64)))
                    } else {
                        (
                            vandq_s8(q, mask),
                            vreinterpretq_s8_u8(vshrq_n_u8::<4>(vreinterpretq_u8_s8(q))),
                        )
                    };
                    let a = vreinterpretq_s8_s32(vzip1q_s32(
                        vreinterpretq_s32_s8(lo),
                        vreinterpretq_s32_s8(hi),
                    ));
                    let b = vreinterpretq_s8_s32(vzip2q_s32(
                        vreinterpretq_s32_s8(lo),
                        vreinterpretq_s32_s8(hi),
                    ));
                    for j in (0..R).step_by(2) {
                        acc[j][l] = mm(acc[j][l], acts[j], a);
                        acc[j + 1][l] = mm(acc[j + 1][l], acts[j], b);
                    }
                }
            }
            for j in (0..R).step_by(2) {
                for l in 0..4 {
                    let u = vreinterpretq_s64_s32(acc[j][l]);
                    let v = vreinterpretq_s64_s32(acc[j + 1][l]);
                    acc[j][l] = vreinterpretq_s32_s64(vzip1q_s64(u, v));
                    acc[j + 1][l] = vreinterpretq_s32_s64(vzip2q_s64(u, v));
                }
            }
        } else {
            for i in 0..g / 16 {
                let mut acts = [vdupq_n_s8(0); R];
                for j in 0..R {
                    let vec = vld1q_s8(x.add(j * k + 16 * i));
                    acts[j] = if G == 0 {
                        veorq_s8(vec, vdupq_n_s8(-128))
                    } else {
                        vec
                    };
                }
                for l in 0..4 {
                    if G == 0 {
                        let p = w.add(i * 256 + l * 16);
                        let (a, b, c, d) = (
                            vld1q_s8(p),
                            vld1q_s8(p.add(64)),
                            vld1q_s8(p.add(128)),
                            vld1q_s8(p.add(192)),
                        );
                        for j in 0..R {
                            let v = acts[j];
                            acc[j][l] = dot::<3>(
                                dot::<2>(dot::<1>(dot::<0>(acc[j][l], a, v), b, v), c, v),
                                d,
                                v,
                            );
                        }
                    } else {
                        let p = w.add(i * 128 + l * 16);
                        let (a, b) = (vld1q_s8(p), vld1q_s8(p.add(64)));
                        let hi = |q| vreinterpretq_s8_u8(vshrq_n_u8::<4>(vreinterpretq_u8_s8(q)));
                        for j in 0..R {
                            let v = acts[j];
                            let val = dot::<1>(dot::<0>(acc[j][l], vandq_s8(a, mask), v), hi(a), v);
                            acc[j][l] = dot::<3>(dot::<2>(val, vandq_s8(b, mask), v), hi(b), v);
                        }
                    }
                }
            }
            if G == 0 {
                for i in (g / 16 * 16..g).step_by(4) {
                    for j in 0..R {
                        let v = veorq_s8(
                            vreinterpretq_s8_s32(vdupq_n_s32(
                                x.add(j * k + i).cast::<i32>().read_unaligned(),
                            )),
                            vdupq_n_s8(-128),
                        );
                        for l in 0..4 {
                            acc[j][l] = dot::<0>(acc[j][l], vld1q_s8(w.add(16 * (i + l))), v)
                        }
                    }
                }
            }
        }
        for l in 0..4 {
            let z = vld1q_f32(
                mat.w
                    .scales()
                    .get_unchecked(t * groups + b)
                    .0
                    .as_ptr()
                    .add(l * 4),
            );
            for j in 0..R {
                let idx = (r + j) * groups + b;
                let scale = *a.scales.get_unchecked(idx);
                if G == 0 {
                    let bias = vld1q_f32(mat.bias.as_ptr().add(t * 16 + l * 4));
                    sums[j][l] = vfmaq_f32(bias, vmulq_n_f32(vcvtq_f32_s32(acc[j][l]), scale), z);
                } else {
                    let v = vsubq_s32(acc[j][l], vdupq_n_s32(*a.sums.get_unchecked(idx)));
                    sums[j][l] = vfmaq_f32(sums[j][l], vcvtq_f32_s32(v), vmulq_n_f32(z, scale));
                }
            }
        }
    }
    for j in 0..R {
        for l in 0..4 {
            let col = t * 16 + l * 4;
            let val = if G == 0 {
                sums[j][l]
            } else {
                vaddq_f32(sums[j][l], vld1q_f32(mat.bias.as_ptr().add(col)))
            };
            vst1q_f32(y.add((r + j) * mat.n + col), val);
        }
    }
}

#[target_feature(enable = "dotprod,i8mm")]
unsafe fn gemm<const G: usize>(mat: &Mat, a: &Act, y: *mut f32, r: usize, t: usize) {
    kernel::<G, 4, true>(mat, a, y, r, t)
}
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn run<const G: usize>(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    lo: usize,
    hi: usize,
    t0: usize,
    t1: usize,
) {
    let use_mm = hi - lo >= 4 && mat.k % 8 == 0 && std::arch::is_aarch64_feature_detected!("i8mm");
    for t in t0..t1 {
        let mut r = lo;
        while r + 4 <= hi {
            if use_mm {
                gemm::<G>(mat, a, y, r, t)
            } else if G == 0 {
                kernel::<G, 4, false>(mat, a, y, r, t)
            } else {
                break;
            }
            r += 4;
        }
        while r + 2 <= hi {
            kernel::<G, 2, false>(mat, a, y, r, t);
            r += 2
        }
        if r < hi {
            kernel::<G, 1, false>(mat, a, y, r, t)
        }
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn fp(mat: &Mat, x: &[f32], y: *mut f32, m: usize, t0: usize, t1: usize) {
    for t in t0..t1 {
        for r in 0..m {
            let mut acc = [vdupq_n_f32(0.); 4];
            for j in 0..4 {
                acc[j] = vld1q_f32(mat.bias.as_ptr().add(t * 16 + j * 4))
            }
            for i in 0..mat.k {
                let w = mat.w.fp.as_ptr().add((t * mat.k + i) * 16);
                let v = *x.get_unchecked(r * mat.k + i);
                for j in 0..4 {
                    acc[j] = vfmaq_n_f32(acc[j], vld1q_f32(w.add(j * 4)), v)
                }
            }
            for j in 0..4 {
                vst1q_f32(y.add(r * mat.n + t * 16 + 4 * j), acc[j])
            }
        }
    }
}
pub(super) unsafe fn q8(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    lo: usize,
    hi: usize,
    t0: usize,
    t1: usize,
) {
    run::<0>(mat, a, y, lo, hi, t0, t1)
}

/// Q4 prefill. Unpack each 16-column weight group only once for all tokens.
/// The 16 x M tile of partial sums stays in local scratch through K.
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn panel<const G: usize>(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    m: usize,
    t0: usize,
    t1: usize,
    stride: usize,
    base: usize,
) {
    #[inline(always)]
    unsafe fn block<const G: usize, const R: usize, const MM: bool>(
        w: *const int8x16_t,
        x: *const i8,
        z: *const f32,
        sc: *const f32,
        dst: *mut f32,
    ) {
        let mut acc = [[vdupq_n_s32(0); 4]; R];
        if MM {
            for i in 0..G / 8 {
                for j in (0..R).step_by(2) {
                    let a = x.add(j * G + i * 8);
                    let pair = vcombine_s8(vld1_s8(a), vld1_s8(a.add(G)));
                    for l in 0..4 {
                        acc[j][l] = mm(acc[j][l], pair, *w.add(i * 8 + 2 * l));
                        acc[j + 1][l] = mm(acc[j + 1][l], pair, *w.add(i * 8 + 2 * l + 1));
                    }
                }
            }
            for j in (0..R).step_by(2) {
                for l in 0..4 {
                    let a = vreinterpretq_s64_s32(acc[j][l]);
                    let b = vreinterpretq_s64_s32(acc[j + 1][l]);
                    acc[j][l] = vreinterpretq_s32_s64(vzip1q_s64(a, b));
                    acc[j + 1][l] = vreinterpretq_s32_s64(vzip2q_s64(a, b));
                }
            }
        } else {
            for i in 0..G / 16 {
                let mut acts = [vdupq_n_s8(0); R];
                for j in 0..R {
                    acts[j] = vld1q_s8(x.add(j * G + i * 16));
                }
                for l in 0..4 {
                    let p = w.add(i * 16 + l);
                    for j in 0..R {
                        let v = acts[j];
                        let c = dot::<1>(dot::<0>(acc[j][l], *p, v), *p.add(4), v);
                        acc[j][l] = dot::<3>(dot::<2>(c, *p.add(8), v), *p.add(12), v);
                    }
                }
            }
        }
        let ws = [
            vld1q_f32(z),
            vld1q_f32(z.add(4)),
            vld1q_f32(z.add(8)),
            vld1q_f32(z.add(12)),
        ];
        for j in 0..R {
            let a = *sc.add(j);
            for l in 0..4 {
                let y = dst.add(j * 16 + 4 * l);
                let scale = vmulq_n_f32(ws[l], a);
                vst1q_f32(y, vfmaq_f32(vld1q_f32(y), vcvtq_f32_s32(acc[j][l]), scale))
            }
        }
    }
    #[target_feature(enable = "i8mm")]
    unsafe fn paired<const G: usize>(
        w: *const int8x16_t,
        x: *const i8,
        z: *const f32,
        sc: *const f32,
        dst: *mut f32,
        m: usize,
    ) {
        for i in (0..m).step_by(4) {
            block::<G, 4, true>(w, x.add(G * i), z, sc.add(i), dst.add(16 * i))
        }
    }
    static I8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_mm = *I8.get_or_init(|| std::arch::is_aarch64_feature_detected!("i8mm"));
    let groups = mat.k / G;
    let mut tile = vec![0.; 16 * m];
    let mut unpack = [vdupq_n_s8(0); 64];
    let mut interleaved = unpack;
    let weights = mat.w.lines().as_ptr().cast::<u8>();
    for t in t0..t1 {
        tile.fill(0.);
        for g in 0..groups {
            let idx = t * groups + g;
            let src = weights.add(idx * G * 8);
            for i in 0..G / 8 {
                for l in 0..4 {
                    let q = vld1q_u8(src.add(64 * i + 16 * l));
                    let lo =
                        vreinterpretq_s8_u8(vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), vdupq_n_u8(8)));
                    let hi = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(q), vdupq_n_u8(8)));
                    unpack[8 * i + l] = lo;
                    unpack[8 * i + l + 4] = hi;
                    if use_mm {
                        interleaved[8 * i + 2 * l] = vreinterpretq_s8_s32(vzip1q_s32(
                            vreinterpretq_s32_s8(lo),
                            vreinterpretq_s32_s8(hi),
                        ));
                        interleaved[8 * i + 2 * l + 1] = vreinterpretq_s8_s32(vzip2q_s32(
                            vreinterpretq_s32_s8(lo),
                            vreinterpretq_s32_s8(hi),
                        ));
                    }
                }
            }
            let x = a.data.as_ptr().add(g * m * G).cast::<i8>();
            let sc = a.scales.as_ptr().add(g * m);
            let z = mat.w.scales().get_unchecked(idx).0.as_ptr();
            let w = unpack.as_ptr();
            let dst = tile.as_mut_ptr();
            let mut r = 0;
            if use_mm {
                r = m / 4 * 4;
                paired::<G>(interleaved.as_ptr(), x, z, sc, dst, r);
            }
            while r + 4 <= m {
                block::<G, 4, false>(w, x.add(G * r), z, sc.add(r), dst.add(16 * r));
                r += 4;
            }
            while r < m {
                block::<G, 1, false>(w, x.add(G * r), z, sc.add(r), dst.add(16 * r));
                r += 1;
            }
        }
        for r in 0..m {
            for l in 0..4 {
                let b = vld1q_f32(mat.bias.as_ptr().add(16 * t + 4 * l));
                let s = vld1q_f32(tile.as_ptr().add(16 * r + 4 * l));
                vst1q_f32(y.add(r * stride + (t - base) * 16 + 4 * l), vaddq_f32(s, b));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        mat::{Isa, Prec},
        pool::Pool,
    };
    // Unit scales make the full range of dot products representable exactly as
    // f32. Check the packed integer arithmetic, not just output tolerances.
    #[test]
    fn exact_dots() {
        if Isa::detect() != Isa::Dot {
            return;
        }
        let pool = Pool::new(&[0, 1, 2]);
        for (prec, k) in [
            (Prec::Q4, 192),
            (Prec::Q4, 256),
            (Prec::Q4G32, 96),
            (Prec::Q8, 192),
            (Prec::Q8, 40),
            (Prec::Q8, 36),
        ] {
            let n = 80;
            let g = if prec == Prec::Q8 { k } else { prec.group() };
            let mut rng = 777u32;
            let mut rand = |width| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((rng >> 7) % width) as f32
            };
            let w = (0..n * k)
                .map(|i| {
                    if prec == Prec::Q8 {
                        if i % g == 0 { 127. } else { rand(255) - 127. }
                    } else if i % g == 0 {
                        -8.
                    } else {
                        rand(16) - 8.
                    }
                })
                .collect::<Vec<_>>();
            let mat = Mat::pack(&pool, k, &w, vec![], prec);
            let x = (0..67 * k)
                .map(|i| if i % g == 0 { 127. } else { rand(255) - 127. })
                .collect::<Vec<_>>();
            for m in [1, 2, 4, 7, 20, 67] {
                let a = &x[..m * k];
                let expected = mat.mul_as(&pool, a, Isa::Scalar);
                assert_eq!(expected, mat.mul(&pool, a), "{prec:?} k={k} m={m}");
                for (i, &dot) in expected.iter().enumerate() {
                    let row = &w[(i % n) * k..][..k];
                    let input = &a[(i / n) * k..][..k];
                    assert_eq!(dot, row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>());
                }
            }
        }
    }
}
