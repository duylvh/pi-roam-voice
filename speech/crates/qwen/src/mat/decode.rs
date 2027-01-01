//! Q4G64 projections for a few CP rows. A lane owns the same output slice
//! for both prompt and generated rows. Keep scales with their bytes so that
//! lanes packing adjacent groups need not share a separate scale cache line.
#![allow(unsafe_op_in_unsafe_fn)]
use super::{Mat, Prec, x86};
use std::arch::x86_64::*;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Q {
    data: [u8; 64],
    s: f32,
    c: i32,
}
impl Q {
    pub(crate) const ZERO: Self = Self {
        data: [0; 64],
        s: 0.,
        c: 0,
    };
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(crate) unsafe fn pack(row: &[f32], out: &mut [Self]) {
        assert_eq!(row.len(), out.len() * 64);
        for (x, a) in row.chunks_exact(64).zip(out) {
            (a.s, a.c) = x86::quant(x, &mut a.data, true);
        }
    }
}
impl Mat {
    pub(crate) fn for_decode(&self, k: usize, n: usize) -> bool {
        self.prec == Prec::Q4 && self.k == k && self.n == n && self.rescale.is_empty()
    }
    /// A fixed slice of output rows, in the same arithmetic order as x86::q4.
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(crate) unsafe fn part<const R: usize, const N: usize>(
        &self,
        a: &[[Q; R]],
        off: usize,
        y: &mut [[f32; N]; R],
    ) {
        let groups = self.k / 64;
        assert!(self.prec == Prec::Q4 && a.len() == groups);
        assert!(off % 16 == 0 && N % 16 == 0 && off + N <= self.n);
        let weights = self.w.lines().as_ptr();
        let scales = self.w.scales().as_ptr();
        let pf = x86::lookahead();
        let mask = _mm256_set1_epi8(15);
        for t in off / 16..(off + N) / 16 {
            let mut sum = [[_mm256_setzero_ps(); 2]; R];
            for (g, x) in a.iter().enumerate() {
                let mut acc = [[_mm256_setzero_si256(); 2]; R];
                for k in 0..8 {
                    let w = weights.add((t * groups + g) * 8 + k);
                    if let Some(distance) = pf {
                        _mm_prefetch::<_MM_HINT_T0>(w.wrapping_byte_add(distance).cast());
                    }
                    for h in 0..2 {
                        let ww = _mm256_load_si256(w.cast::<__m256i>().add(h));
                        let wl = _mm256_and_si256(ww, mask);
                        let wh = _mm256_and_si256(_mm256_srli_epi16::<4>(ww), mask);
                        for j in 0..R {
                            let p = x[j].data.as_ptr().add(k * 8).cast::<i32>();
                            let xl = _mm256_set1_epi32(p.read_unaligned());
                            let xh = _mm256_set1_epi32(p.add(1).read_unaligned());
                            acc[j][h] = _mm256_dpbusd_avx_epi32(
                                _mm256_dpbusd_avx_epi32(acc[j][h], wl, xl),
                                wh,
                                xh,
                            );
                        }
                    }
                }
                for j in 0..R {
                    let c = _mm256_set1_epi32(x[j].c);
                    let d = _mm256_set1_ps(x[j].s);
                    for h in 0..2 {
                        let z = _mm256_load_ps(scales.add(t * groups + g).cast::<f32>().add(8 * h));
                        let f = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc[j][h], c));
                        sum[j][h] = _mm256_fmadd_ps(f, _mm256_mul_ps(z, d), sum[j][h]);
                    }
                }
            }
            for h in 0..2 {
                let bias = _mm256_loadu_ps(self.bias.as_ptr().add(16 * t + 8 * h));
                for j in 0..R {
                    _mm256_storeu_ps(
                        y[j].as_mut_ptr().add(t * 16 - off + 8 * h),
                        _mm256_add_ps(sum[j][h], bias),
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{mat::Isa, pool::Pool};
    #[test]
    fn packed_slices_match_single_row() {
        if Isa::detect() != Isa::Vnni {
            return;
        }
        let p = Pool::new(&[0]);
        let data = |n: usize| {
            (0..n)
                .map(|i| (i as f32 * 0.1827).sin())
                .collect::<Vec<_>>()
        };
        for k in [1024, 2048, 3072] {
            let m = Mat::pack(&p, k, &data(k * 256), data(256), Prec::Q4);
            fn check<const R: usize>(p: &Pool, m: &Mat, x: &[f32]) {
                let mut src = vec![[Q::ZERO; R]; m.k / 64];
                let mut out = [[0.; 128]; R];
                unsafe {
                    for (r, row) in x.chunks_exact(m.k).enumerate() {
                        let mut q = vec![Q::ZERO; m.k / 64];
                        Q::pack(row, &mut q);
                        for (dst, val) in src.iter_mut().zip(q) {
                            dst[r] = val;
                        }
                    }
                    for off in [0, 128] {
                        m.part(&src, off, &mut out);
                        for (row, got) in x.chunks_exact(m.k).zip(&out) {
                            let expected = m.mul(p, row);
                            assert!(
                                expected[off..off + 128]
                                    .iter()
                                    .zip(got)
                                    .all(|(a, b)| a.to_bits() == b.to_bits())
                            );
                        }
                    }
                }
            }
            check::<1>(&p, &m, &data(k));
            check::<2>(&p, &m, &data(2 * k));
            check::<3>(&p, &m, &data(3 * k));
            check::<4>(&p, &m, &data(4 * k));
        }
    }
}
