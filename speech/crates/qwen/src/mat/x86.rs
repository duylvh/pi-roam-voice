//! Inner kernels. K is a multiple of 64; N a multiple of 16. All pointer bounds
//! follow from Mat::pack and Mat::mul_as, which shard by 16-column tile.
#![allow(unsafe_op_in_unsafe_fn)]
use super::{Act, Mat};
use std::arch::x86_64::*;

// A single stream can look ahead one L1D way without occupying more than
// one line in each cache set. Detect on the executing lane, since hybrid
// cores may have different L1 shapes. Unknown geometry = no software hint.
fn way_bytes(ebx: u32, ecx: u32) -> Option<usize> {
    let line = ((ebx & 0xfff) + 1) as usize;
    let partitions = (((ebx >> 12) & 0x3ff) + 1) as usize;
    let sets = (ecx as usize) + 1;
    if !line.is_power_of_two() || line < 16 || sets < 2 {
        return None;
    }
    line.checked_mul(partitions)?.checked_mul(sets)
}
fn l1d_way() -> Option<usize> {
    let leaf = if __cpuid(0x8000_0000).eax >= 0x8000_001d {
        0x8000_001d
    } else if __cpuid(0).eax >= 4 {
        4
    } else {
        return None;
    };
    for i in 0..32 {
        let c = __cpuid_count(leaf, i);
        let kind = c.eax & 31;
        if kind == 0 {
            break;
        }
        if (kind == 1 || kind == 3) && ((c.eax >> 5) & 7) == 1 {
            return way_bytes(c.ebx, c.ecx);
        }
    }
    None
}
#[inline]
pub(super) fn lookahead() -> Option<usize> {
    thread_local! {static DISTANCE:Option<usize>=l1d_way();}
    DISTANCE.with(|d| *d)
}
#[cfg(test)]
#[test]
fn prefetch_one_way() {
    // 32 KiB / 8 ways, 48 KiB / 12 ways, 64 KiB / 8 ways.
    for (ways, sets) in [(8, 64), (12, 64), (8, 128), (4, 32)] {
        assert_eq!(
            way_bytes(((ways - 1) << 22) | 63, sets - 1),
            Some(64 * sets as usize)
        );
    }
    assert_eq!(way_bytes(127, 63), Some(8192));
    assert_eq!(way_bytes(63 | (1 << 12), 31), Some(4096));
    assert_eq!(way_bytes(0, 0), None);
}

macro_rules! dot8 {
    (vnni,$sum:expr,$x:expr,$w:expr) => {
        _mm256_dpbusd_avx_epi32($sum, $x, $w)
    };
    (avx,$sum:expr,$x:expr,$w:expr) => {{
        // Avoid maddubs saturation: |signed x| <=127, |w| <=127.
        let x = _mm256_xor_si256($x, _mm256_set1_epi8(-128));
        let pair = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8($w, x));
        _mm256_add_epi32($sum, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)))
    }};
}
macro_rules! dot4 {
    (vnni,$sum:expr,$x:expr,$w:expr) => {
        _mm256_dpbusd_avx_epi32($sum, $w, $x)
    };
    (avx,$sum:expr,$x:expr,$w:expr) => {
        _mm256_add_epi16($sum, _mm256_maddubs_epi16($w, $x))
    };
}
// Keep the low and high pair sums of each 4-byte dot separate. A single
// unsigned-nibble × signed-byte pair fits i16 (2 × 15 × 127). Accumulation
// and the zero-point subtraction wrap modulo 2^16. After subtracting the
// two 8*sum(x_pair) corrections, each signed lane is exact: at G=64 the
// centered magnitude is at most 32 × 8 × 127 = 32512. Only then widen.
#[inline(always)]
unsafe fn center_pairs(acc: __m256i, c: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_sub_epi16(acc, c), _mm256_set1_epi16(1))
}
macro_rules! kernels {
    ($feature:literal,$isa:ident,$f8:ident,$f4:ident) => {
        #[target_feature(enable=$feature)]
        pub(super) unsafe fn $f8(
            mat: &Mat,
            a: &Act,
            y: *mut f32,
            start: usize,
            m: usize,
            t0: usize,
            t1: usize,
        ) {
            #[inline(always)]
            unsafe fn tile<const R: usize>(mat: &Mat, a: &Act, y: *mut f32, t: usize, r: usize) {
                let k = mat.k;
                let n = mat.n;
                let w = mat.w.lines().as_ptr().add(t * k / 4).cast::<__m256i>();
                let x = a.data.as_ptr().add(r * k);
                let mut acc = [[_mm256_setzero_si256(); 2]; R];
                for b in 0..k / 4 {
                    let lo = _mm256_load_si256(w.add(2 * b));
                    let hi = _mm256_load_si256(w.add(2 * b + 1));
                    for j in 0..R {
                        let xx =
                            _mm256_set1_epi32(x.add(j * k + 4 * b).cast::<i32>().read_unaligned());
                        acc[j][0] = dot8!($isa, acc[j][0], xx, lo);
                        acc[j][1] = dot8!($isa, acc[j][1], xx, hi);
                    }
                }
                for half in 0..2 {
                    let c = _mm256_loadu_si256(
                        mat.w
                            .correction()
                            .as_ptr()
                            .cast::<__m256i>()
                            .add(t * 2 + half),
                    );
                    let scale = _mm256_load_ps(
                        mat.w.scales().as_ptr().cast::<f32>().add(t * 16 + half * 8),
                    );
                    let bias = _mm256_loadu_ps(mat.bias.as_ptr().add(t * 16 + half * 8));
                    for j in 0..R {
                        let val = if stringify!($isa) == "vnni" {
                            _mm256_sub_epi32(acc[j][half], c)
                        } else {
                            acc[j][half]
                        };
                        let v = _mm256_mul_ps(
                            _mm256_cvtepi32_ps(val),
                            _mm256_set1_ps(*a.scales.get_unchecked(r + j)),
                        );
                        _mm256_storeu_ps(
                            y.add((r + j) * n + t * 16 + half * 8),
                            _mm256_fmadd_ps(v, scale, bias),
                        );
                    }
                }
            }
            for t in t0..t1 {
                let mut r = start;
                while r + 5 <= m {
                    tile::<5>(mat, a, y, t, r);
                    r += 5
                }
                if stringify!($isa) == "vnni" {
                    if r + 4 == m {
                        tile::<4>(mat, a, y, t, r);
                        continue;
                    }
                    if r + 3 == m {
                        tile::<3>(mat, a, y, t, r);
                        continue;
                    }
                }
                if r + 2 <= m {
                    tile::<2>(mat, a, y, t, r);
                    r += 2
                }
                while r < m {
                    tile::<1>(mat, a, y, t, r);
                    r += 1
                }
            }
        }
        #[target_feature(enable=$feature)]
        pub(super) unsafe fn $f4<const G: usize>(
            mat: &Mat,
            a: &Act,
            y: *mut f32,
            m: usize,
            t0: usize,
            t1: usize,
        ) {
            #[inline(always)]
            unsafe fn tile<const R: usize, const G: usize>(
                mat: &Mat,
                a: &Act,
                y: *mut f32,
                t: usize,
                r: usize,
            ) {
                let k = mat.k;
                let n = mat.n;
                let w = mat.w.lines().as_ptr().add(t * k / 8).cast::<__m256i>();
                let x = a.data.as_ptr().add(r * k);
                let pf = if G == 64 && stringify!($isa) == "vnni" {
                    lookahead()
                } else {
                    None
                };
                let mask = _mm256_set1_epi8(15);
                let mut sum = [[_mm256_setzero_ps(); 2]; R];
                for b in 0..k / G {
                    let mut acc = [[_mm256_setzero_si256(); 2]; R];
                    for u in 0..G / 8 {
                        let wi = w.add(b * (G / 4) + u * 2);
                        if let Some(distance) = pf {
                            _mm_prefetch::<_MM_HINT_T0>(wi.wrapping_byte_add(distance).cast());
                        }
                        for half in 0..2 {
                            let packed = _mm256_load_si256(wi.add(half));
                            let low = _mm256_and_si256(packed, mask);
                            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
                            for j in 0..R {
                                let xx = x.add(j * k + b * G + 8 * u).cast::<i32>();
                                let xl = _mm256_set1_epi32(xx.read_unaligned());
                                let xh = _mm256_set1_epi32(xx.add(1).read_unaligned());
                                acc[j][half] =
                                    dot4!($isa, dot4!($isa, acc[j][half], xl, low), xh, high);
                            }
                        }
                    }
                    for j in 0..R {
                        let idx = (r + j) * k / G + b;
                        let c = _mm256_set1_epi32(*a.sums.get_unchecked(idx));
                        let d = _mm256_set1_ps(*a.scales.get_unchecked(idx));
                        for half in 0..2 {
                            let z = _mm256_load_ps(
                                mat.w
                                    .scales()
                                    .as_ptr()
                                    .cast::<f32>()
                                    .add((t * k / G + b) * 16 + half * 8),
                            );
                            let val = _mm256_cvtepi32_ps(if stringify!($isa) == "avx" {
                                center_pairs(acc[j][half], c)
                            } else {
                                _mm256_sub_epi32(acc[j][half], c)
                            });
                            sum[j][half] = _mm256_fmadd_ps(val, _mm256_mul_ps(d, z), sum[j][half]);
                        }
                    }
                }
                for j in 0..R {
                    for half in 0..2 {
                        let bias = _mm256_loadu_ps(mat.bias.as_ptr().add(t * 16 + half * 8));
                        _mm256_storeu_ps(
                            y.add((r + j) * n + t * 16 + half * 8),
                            _mm256_add_ps(sum[j][half], bias),
                        );
                    }
                }
            }
            for t in t0..t1 {
                let mut r = 0;
                // Share each unpack across all active sequences in a small batch.
                // Four rows already use eight independent VNNI accumulators
                // and eight floating-point partial sums on a 16-YMM target.
                if stringify!($isa) == "vnni" && G == 64 {
                    while r + 4 <= m {
                        tile::<4, G>(mat, a, y, t, r);
                        r += 4;
                    }
                    if r + 3 == m {
                        tile::<3, G>(mat, a, y, t, r);
                        continue;
                    }
                }
                while r + 2 <= m {
                    tile::<2, G>(mat, a, y, t, r);
                    r += 2
                }
                if r < m {
                    tile::<1, G>(mat, a, y, t, r)
                }
            }
        }
    };
}
kernels!("avx2,fma,avxvnni", vnni, q8, q4);
kernels!("avx2,fma", avx, q8_avx, q4_avx);

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn fp(mat: &Mat, x: &[f32], y: *mut f32, m: usize, t0: usize, t1: usize) {
    #[inline(always)]
    unsafe fn tile<const R: usize>(mat: &Mat, x: &[f32], y: *mut f32, t: usize, r: usize) {
        let k = mat.k;
        let n = mat.n;
        let w = mat.w.fp.as_ptr().add(t * k * 16);
        let x = x.as_ptr().add(r * k);
        let mut acc = [[
            _mm256_loadu_ps(mat.bias.as_ptr().add(t * 16)),
            _mm256_loadu_ps(mat.bias.as_ptr().add(t * 16 + 8)),
        ]; R];
        for d in 0..k {
            let lo = _mm256_loadu_ps(w.add(16 * d));
            let hi = _mm256_loadu_ps(w.add(16 * d + 8));
            for j in 0..R {
                let xx = _mm256_set1_ps(*x.add(j * k + d));
                acc[j][0] = _mm256_fmadd_ps(xx, lo, acc[j][0]);
                acc[j][1] = _mm256_fmadd_ps(xx, hi, acc[j][1]);
            }
        }
        for j in 0..R {
            for half in 0..2 {
                _mm256_storeu_ps(y.add((r + j) * n + t * 16 + half * 8), acc[j][half]);
            }
        }
    }
    for t in t0..t1 {
        let mut r = 0;
        while r + 5 <= m {
            tile::<5>(mat, x, y, t, r);
            r += 5
        }
        while r < m {
            tile::<1>(mat, x, y, t, r);
            r += 1
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn quant(x: &[f32], y: &mut [u8], four: bool) -> (f32, i32) {
    if four && super::Isa::detect() == super::Isa::Avx2 {
        quant_impl::<true>(x, y, true)
    } else {
        quant_impl::<false>(x, y, four)
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn quant_impl<const PAIRS: bool>(
    x: &[f32],
    y: &mut [u8],
    four: bool,
) -> (f32, i32) {
    // absmax with independent reduction lanes, 32 activation values at a time.
    let mut peak = [_mm256_setzero_ps(); 4];
    let sign = _mm256_set1_ps(-0.);
    for base in (0..x.len()).step_by(32) {
        for i in 0..4 {
            let v = _mm256_loadu_ps(x.as_ptr().add(base + i * 8));
            peak[i] = _mm256_max_ps(peak[i], _mm256_andnot_ps(sign, v));
        }
    }
    let high = _mm256_max_ps(
        _mm256_max_ps(peak[0], peak[1]),
        _mm256_max_ps(peak[2], peak[3]),
    );
    let half = _mm_max_ps(
        _mm256_castps256_ps128(high),
        _mm256_extractf128_ps::<1>(high),
    );
    let t = _mm_max_ps(half, _mm_movehl_ps(half, half));
    let s = _mm_cvtss_f32(_mm_max_ss(t, _mm_shuffle_ps::<0x55>(t, t))).max(1e-30) / 127.;
    let inv = _mm256_set1_ps(s.recip());
    let mut sum = _mm256_setzero_si256();
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for base in (0..x.len()).step_by(32) {
        let mut q = [_mm256_setzero_si256(); 4];
        for i in 0..4 {
            let v = _mm256_loadu_ps(x.as_ptr().add(base + i * 8));
            q[i] = _mm256_cvtps_epi32(_mm256_mul_ps(v, inv));
        }
        let lo = _mm256_packs_epi32(q[0], q[1]);
        let hi = _mm256_packs_epi32(q[2], q[3]);
        let bytes = _mm256_packs_epi16(lo, hi);
        let val = if four && PAIRS {
            // perm changes the order of whole 4-byte words, never the
            // low/high pair within a word. Return two i16 sums in one i32.
            sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(_mm256_set1_epi8(8), bytes));
            bytes
        } else if four {
            sum = _mm256_add_epi32(
                sum,
                _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes),
                    _mm256_set1_epi16(1),
                ),
            );
            bytes
        } else {
            _mm256_xor_si256(bytes, _mm256_set1_epi8(-128))
        };
        _mm256_storeu_si256(
            y.as_mut_ptr().add(base).cast(),
            _mm256_permutevar8x32_epi32(val, perm),
        );
    }
    if PAIRS {
        let a = _mm_add_epi16(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let b = _mm_add_epi16(a, _mm_srli_si128::<8>(a));
        return (
            s,
            _mm_cvtsi128_si32(_mm_add_epi16(b, _mm_srli_si128::<4>(b))),
        );
    }
    let a = _mm_add_epi32(
        _mm256_castsi256_si128(sum),
        _mm256_extracti128_si256::<1>(sum),
    );
    let b = _mm_hadd_epi32(a, a);
    (s, _mm_cvtsi128_si32(_mm_hadd_epi32(b, b)) * 8)
}

/// Q4 prefill: unpack 16×G panels once, and keep the query block's partial
/// sums in L1. AVX2 and VNNI have the same integer and FP reduction order.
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
    debug_assert_ne!(super::Isa::detect(), super::Isa::Scalar);
    if super::Isa::detect() == super::Isa::Vnni {
        panel_vnni::<G>(mat, a, y, m, t0, t1, stride, base)
    } else {
        panel_avx::<G>(mat, a, y, m, t0, t1, stride, base)
    }
}
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn panel_vnni<const G: usize>(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    m: usize,
    t0: usize,
    t1: usize,
    stride: usize,
    base: usize,
) {
    panel_impl::<G, 5, true>(mat, a, y, m, t0, t1, stride, base)
}
#[target_feature(enable = "avx2,fma")]
unsafe fn panel_avx<const G: usize>(
    mat: &Mat,
    a: &Act,
    y: *mut f32,
    m: usize,
    t0: usize,
    t1: usize,
    stride: usize,
    base: usize,
) {
    panel_impl::<G, 4, false>(mat, a, y, m, t0, t1, stride, base)
}
#[inline(always)]
unsafe fn panel_impl<const G: usize, const R: usize, const VNNI: bool>(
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
    unsafe fn gemm<const G: usize, const R: usize, const VNNI: bool>(
        panel: *const __m256i,
        x: *const u8,
        scale: *const f32,
        cs: *const i32,
        z: *const f32,
        y: *mut f32,
    ) {
        let mut acc = [[_mm256_setzero_si256(); 2]; R];
        for d in 0..G / 4 {
            let lo = _mm256_load_si256(panel.add(2 * d));
            let hi = _mm256_load_si256(panel.add(2 * d + 1));
            for r in 0..R {
                let v = _mm256_set1_epi32(x.add(r * G + 4 * d).cast::<i32>().read_unaligned());
                if VNNI {
                    acc[r][0] = _mm256_dpbusd_avx_epi32(acc[r][0], lo, v);
                    acc[r][1] = _mm256_dpbusd_avx_epi32(acc[r][1], hi, v);
                } else {
                    acc[r][0] = dot4!(avx, acc[r][0], v, lo);
                    acc[r][1] = dot4!(avx, acc[r][1], v, hi);
                }
            }
        }
        for r in 0..R {
            let c = _mm256_set1_epi32(*cs.add(r));
            let s = _mm256_set1_ps(*scale.add(r));
            for i in 0..2 {
                let val = _mm256_cvtepi32_ps(if VNNI {
                    _mm256_sub_epi32(acc[r][i], c)
                } else {
                    center_pairs(acc[r][i], c)
                });
                let dst = y.add(16 * r + 8 * i);
                let out = _mm256_fmadd_ps(
                    val,
                    _mm256_mul_ps(s, _mm256_load_ps(z.add(8 * i))),
                    _mm256_loadu_ps(dst),
                );
                _mm256_storeu_ps(dst, out);
            }
        }
    }
    let k = mat.k;
    let groups = k / G;
    let mut scratch = vec![0f32; m * 16];
    let mask = _mm256_set1_epi8(15);
    let mut panel = [_mm256_setzero_si256(); 32];
    let z = mat.w.scales().as_ptr().cast::<f32>();
    let lines = mat.w.lines().as_ptr().cast::<__m256i>();
    for t in t0..t1 {
        scratch.fill(0.);
        let buf = scratch.as_mut_ptr();
        for g in 0..groups {
            let idx = t * groups + g;
            let w = lines.add(idx * G / 4);
            for d in 0..G / 8 {
                for i in 0..2 {
                    let packed = _mm256_load_si256(w.add(2 * d + i));
                    panel[4 * d + i] = _mm256_and_si256(packed, mask);
                    panel[4 * d + i + 2] = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
                }
            }
            let mut r = 0;
            let x = a.data.as_ptr().add(g * m * G);
            let scale = a.scales.as_ptr().add(g * m);
            let cs = a.sums.as_ptr().add(g * m);
            while r + R <= m {
                gemm::<G, R, VNNI>(
                    panel.as_ptr(),
                    x.add(r * G),
                    scale.add(r),
                    cs.add(r),
                    z.add(16 * idx),
                    buf.add(16 * r),
                );
                r += R;
            }
            while r < m {
                gemm::<G, 1, VNNI>(
                    panel.as_ptr(),
                    x.add(r * G),
                    scale.add(r),
                    cs.add(r),
                    z.add(16 * idx),
                    buf.add(16 * r),
                );
                r += 1;
            }
        }
        for r in 0..m {
            for i in 0..2 {
                let v = _mm256_add_ps(
                    _mm256_loadu_ps(buf.add(r * 16 + 8 * i)),
                    _mm256_loadu_ps(mat.bias.as_ptr().add(t * 16 + 8 * i)),
                );
                _mm256_storeu_ps(y.add(r * stride + (t - base) * 16 + 8 * i), v)
            }
        }
    }
}
