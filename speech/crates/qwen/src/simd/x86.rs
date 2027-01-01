#![allow(unsafe_op_in_unsafe_fn)]
use std::arch::x86_64::*;
#[inline(always)]
unsafe fn exp(x: __m256) -> __m256 {
    // x = n*ln2 + r, |r| <= ln2/2. Evaluate Taylor through order 7 on r.
    let f = _mm256_set1_ps;
    let x = _mm256_max_ps(f(-87.), _mm256_min_ps(f(88.), x));
    let n = _mm256_round_ps::<8>(_mm256_mul_ps(x, f(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, f(0.693145751953125), x);
    let r = _mm256_fnmadd_ps(n, f(1.42860677e-6), r);
    let mut p = f(1. / 5040.);
    for c in [1. / 720., 1. / 120., 1. / 24., 1. / 6., 0.5, 1., 1.] {
        p = _mm256_fmadd_ps(p, r, f(c));
    }
    let pow = _mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(n),
        _mm256_set1_epi32(127),
    ));
    _mm256_mul_ps(p, _mm256_castsi256_ps(pow))
}
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn swiglu(up: &[f32], gate: &[f32], row: &mut [f32]) {
    for i in 0..8 {
        let g = _mm256_loadu_ps(gate.as_ptr().add(8 * i));
        let u = _mm256_loadu_ps(up.as_ptr().add(8 * i));
        let den = _mm256_add_ps(
            _mm256_set1_ps(1.),
            exp(_mm256_sub_ps(_mm256_setzero_ps(), g)),
        );
        let sig = _mm256_div_ps(g, den);
        _mm256_storeu_ps(row.as_mut_ptr().add(8 * i), _mm256_mul_ps(u, sig));
    }
}
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn snake(row: &mut [f32], a: &[f32], b: &[f32]) {
    // sin² has period pi. On [-pi/2,pi/2] an order-13 Taylor polynomial suffices.
    let f = _mm256_set1_ps;
    for i in (0..row.len()).step_by(8) {
        let x = _mm256_loadu_ps(row.as_ptr().add(i));
        let u = _mm256_mul_ps(x, _mm256_loadu_ps(a.as_ptr().add(i)));
        let n = _mm256_round_ps::<8>(_mm256_mul_ps(u, f(std::f32::consts::FRAC_1_PI)));
        let r = _mm256_fnmadd_ps(n, f(3.1415927410125732), u);
        let r = _mm256_fnmadd_ps(n, f(-8.742278e-8), r);
        let r2 = _mm256_mul_ps(r, r);
        let mut p = f(1. / 6227020800.);
        for c in [
            -1. / 39916800.,
            1. / 362880.,
            -1. / 5040.,
            1. / 120.,
            -1. / 6.,
            1.,
        ] {
            p = _mm256_fmadd_ps(p, r2, f(c))
        }
        let s = _mm256_mul_ps(r, p);
        _mm256_storeu_ps(
            row.as_mut_ptr().add(i),
            _mm256_fmadd_ps(_mm256_mul_ps(s, s), _mm256_loadu_ps(b.as_ptr().add(i)), x),
        );
    }
}
#[inline(always)]
unsafe fn sum(x: __m256) -> f32 {
    let a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps::<1>(x));
    let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<0x55>(b, b)))
}
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn attention_128(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    scores: &mut [f32],
    out: &mut [f32],
) {
    let mut max = f32::NEG_INFINITY;
    for (i, score) in scores.iter_mut().enumerate() {
        let mut acc = [_mm256_setzero_ps(); 4];
        let key = k.as_ptr().add(128 * i);
        for u in 0..4 {
            for j in 0..4 {
                let off = 32 * u + 8 * j;
                acc[j] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(q.as_ptr().add(off)),
                    _mm256_loadu_ps(key.add(off)),
                    acc[j],
                );
            }
        }
        let val = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
        *score = sum(val) * (1. / 128f32.sqrt());
        max = max.max(*score);
    }
    let mut total = _mm256_setzero_ps();
    let mut chunks = scores.chunks_exact_mut(8);
    for lane in &mut chunks {
        let e = exp(_mm256_sub_ps(
            _mm256_loadu_ps(lane.as_ptr()),
            _mm256_set1_ps(max),
        ));
        total = _mm256_add_ps(total, e);
        _mm256_storeu_ps(lane.as_mut_ptr(), e);
    }
    let mut den = sum(total);
    for s in chunks.into_remainder() {
        *s = (*s - max).exp();
        den += *s;
    }
    let inv = _mm256_set1_ps(1. / den);
    for half in 0..2 {
        let mut acc = [_mm256_setzero_ps(); 8];
        for (i, &s) in scores.iter().enumerate() {
            let val = v.as_ptr().add(128 * i + 64 * half);
            let weight = _mm256_set1_ps(s);
            for j in 0..8 {
                acc[j] = _mm256_fmadd_ps(weight, _mm256_loadu_ps(val.add(8 * j)), acc[j]);
            }
        }
        for j in 0..8 {
            _mm256_storeu_ps(
                out.as_mut_ptr().add(64 * half + 8 * j),
                _mm256_mul_ps(acc[j], inv),
            );
        }
    }
}

/// Paired Qwen talker prefill. Dot products and the value-weighted sums keep
/// exactly the same per-lane reduction order as the decode kernel. Interleave
/// the two queries to share loads of the 128-wide keys and values.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn pair(
    a: &[f32],
    b: &[f32],
    k: &[f32],
    v: &[f32],
    sa: &mut [f32],
    sb: &mut [f32],
    ya: &mut [f32],
    yb: &mut [f32],
) {
    let n = sa.len();
    let mut hi = [f32::NEG_INFINITY; 2];
    for i in 0..=n {
        let mut acc = [[_mm256_setzero_ps(); 4]; 2];
        for u in 0..4 {
            for j in 0..4 {
                let d = u * 32 + j * 8;
                let key = _mm256_loadu_ps(k.as_ptr().add(i * 128 + d));
                acc[0][j] = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(d)), key, acc[0][j]);
                acc[1][j] = _mm256_fmadd_ps(_mm256_loadu_ps(b.as_ptr().add(d)), key, acc[1][j]);
            }
        }
        let dot = |r: [__m256; 4]| {
            sum(_mm256_add_ps(
                _mm256_add_ps(r[0], r[1]),
                _mm256_add_ps(r[2], r[3]),
            )) * (1. / 128f32.sqrt())
        };
        if i < n {
            sa[i] = dot(acc[0]);
            hi[0] = hi[0].max(sa[i])
        }
        sb[i] = dot(acc[1]);
        hi[1] = hi[1].max(sb[i]);
    }
    let mut inv = [0f32; 2];
    for (i, scores) in [&mut *sa, &mut *sb].into_iter().enumerate() {
        let mut total = _mm256_setzero_ps();
        let mut chunks = scores.chunks_exact_mut(8);
        for lane in &mut chunks {
            let e = exp(_mm256_sub_ps(
                _mm256_loadu_ps(lane.as_ptr()),
                _mm256_set1_ps(hi[i]),
            ));
            total = _mm256_add_ps(total, e);
            _mm256_storeu_ps(lane.as_mut_ptr(), e);
        }
        let mut den = sum(total);
        for s in chunks.into_remainder() {
            *s = (*s - hi[i]).exp();
            den += *s
        }
        inv[i] = 1. / den;
    }
    for block in 0..4 {
        let mut z = [[_mm256_setzero_ps(); 4]; 2];
        for i in 0..n {
            let x = _mm256_set1_ps(sa[i]);
            let y = _mm256_set1_ps(sb[i]);
            for j in 0..4 {
                let value = _mm256_loadu_ps(v.as_ptr().add(128 * i + 32 * block + 8 * j));
                z[0][j] = _mm256_fmadd_ps(x, value, z[0][j]);
                z[1][j] = _mm256_fmadd_ps(y, value, z[1][j])
            }
        }
        for j in 0..4 {
            let d = 32 * block + 8 * j;
            let last = _mm256_loadu_ps(v.as_ptr().add(128 * n + d));
            let b = _mm256_fmadd_ps(_mm256_set1_ps(sb[n]), last, z[1][j]);
            _mm256_storeu_ps(
                ya.as_mut_ptr().add(d),
                _mm256_mul_ps(z[0][j], _mm256_set1_ps(inv[0])),
            );
            _mm256_storeu_ps(
                yb.as_mut_ptr().add(d),
                _mm256_mul_ps(b, _mm256_set1_ps(inv[1])),
            );
        }
    }
}
