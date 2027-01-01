//! Q8 decoder convolution: 32×32 signed integer outer products with one
//! conversion per output and no changes to the archive's weight layout.
use super::{Act, Mat, Pool};
use std::{
    arch::aarch64::*,
    sync::atomic::{AtomicUsize, Ordering},
};
std::arch::global_asm!(include_str!("q8.S"), options(raw));
unsafe extern "C" {
    fn qwen_engine_q8_32(
        a: *const u8,
        w: *const u8,
        scale: *const f32,
        z: *const f32,
        bias: *const f32,
        y: *mut f32,
        stride: usize,
        steps: usize,
    );
}
// Transpose four rows of four packed input words at once. The existing
// activation format is unsigned biased by 128, but SMOPA uses signed bytes.
unsafe fn transpose4(a: *const u8, b: *mut u8, k: usize) {
    unsafe {
        let load = |r: usize| veorq_u32(vld1q_u32(a.add(k * r).cast()), vdupq_n_u32(0x80808080));
        let (a, c, d, e) = (load(0), load(1), load(2), load(3));
        let ac0 = vreinterpretq_u64_u32(vzip1q_u32(a, c));
        let ac1 = vreinterpretq_u64_u32(vzip2q_u32(a, c));
        let de0 = vreinterpretq_u64_u32(vzip1q_u32(d, e));
        let de1 = vreinterpretq_u64_u32(vzip2q_u32(d, e));
        vst1q_u64(b.cast(), vzip1q_u64(ac0, de0));
        vst1q_u64(b.add(64).cast(), vzip2q_u64(ac0, de0));
        vst1q_u64(b.add(128).cast(), vzip1q_u64(ac1, de1));
        vst1q_u64(b.add(192).cast(), vzip2q_u64(ac1, de1));
    }
}
pub(super) fn run(mat: &Mat, p: &Pool, a: &Act, y: &mut Vec<f32>, m: usize) -> bool {
    let k = mat.k;
    let n = mat.n;
    if m < 32 || m % 32 != 0 || n % 32 != 0 || k == 0 || k % 32 != 0 || !super::sme::available() {
        return false;
    }
    // The caller supplies uninitialized output storage; only publish its length
    // after all workers have joined. Each activation row consists of K bytes.
    let len = m.checked_mul(n).unwrap();
    let bytes = m.checked_mul(k).unwrap();
    assert!(y.capacity() >= len && a.data.len() == bytes && a.scales.len() == m);
    assert!(
        mat.w.lines().len() >= n / 16 * (k / 4)
            && mat.w.scales().len() >= n / 16
            && mat.bias.len() >= n
    );

    let mut packed = Vec::<super::Line>::with_capacity(bytes / 64);
    let slots = &mut packed.spare_capacity_mut()[..bytes / 64];
    // In each 16-row panel two chunks of 8*K bytes each cover a K half.
    // Each transpose writes four adjacent int32 lanes of four consecutive
    // lines. All 64 bytes of every line are initialized before use.
    p.chunks(slots, k / 8, |start, buf| unsafe {
        for (i, dst) in buf.chunks_exact_mut(k / 8).enumerate() {
            // Assign consecutive K halves of a 16-row block independently.
            let idx = start + i;
            let row = (idx / 2) * 16;
            let col = idx % 2 * (k / 2);
            let ptr = dst.as_mut_ptr().cast::<u8>();
            for j in (0..k / 2).step_by(16) {
                for r in (0..16).step_by(4) {
                    transpose4(
                        a.data.as_ptr().add((row + r) * k + col + j),
                        ptr.add(j * 16 + r * 4),
                        k,
                    );
                }
            }
        }
    });
    unsafe { packed.set_len(bytes / 64) };
    let next = AtomicUsize::new(0);
    let out = y.as_mut_ptr() as usize;
    // Every task claims a unique 32x32 tile. No assumption about which
    // physical CPU or SME unit the scheduler chooses. A worker with dormant
    // ZA must leave that state alone and can use the original NEON path.
    p.run(|_| unsafe {
        let sme = super::sme::qwen_engine_za_free() == 1;
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= (m / 32) * (n / 32) {
                break;
            }
            let r = index / (n / 32) * 32;
            let t = index % (n / 32) * 2;
            if sme {
                qwen_engine_q8_32(
                    packed.as_ptr().cast::<u8>().add(r * k),
                    mat.w.lines().as_ptr().cast::<u8>().add(t * 16 * k),
                    a.scales.as_ptr().add(r),
                    mat.w.scales()[t].0.as_ptr(),
                    mat.bias.as_ptr().add(t * 16),
                    (out as *mut f32).add(r * n + t * 16),
                    n * 4,
                    k / 32,
                );
            } else {
                super::arm::run::<0>(mat, a, out as *mut f32, r, r + 32, t, t + 2);
            }
        }
    });
    unsafe { y.set_len(len) };
    true
}
#[cfg(test)]
#[test]
fn exact_tiles() {
    if !super::sme::available() {
        return;
    }
    use super::{Isa, Prec};
    for lanes in [1, 6] {
        let p = Pool::for_engine(&(0..lanes).collect::<Vec<_>>()).unwrap();
        for (m, k, n) in [
            (32, 32, 32),
            (16, 32, 16),
            (32, 64, 96),
            (32, 672, 96),
            (64, 1344, 192),
            (32, 5376, 64),
        ] {
            let data = |size| {
                (0..size)
                    .map(|i| ((i * 11117usize) % 859) as f32 / 512. - 0.8)
                    .collect::<Vec<_>>()
            };
            let mat = Mat::pack(&p, k, &data(k * n), data(n), Prec::Q8);
            let x = data(m * k);
            let expected = x
                .chunks_exact(k)
                .flat_map(|row| mat.mul_as(&p, row, Isa::Dot))
                .collect::<Vec<_>>();
            for width in [lanes, lanes.div_ceil(2), (lanes / 3).max(1), lanes] {
                let _guard = p.narrow(width);
                let got = mat.mul_as(&p, &x, Isa::Dot);
                assert_eq!(expected.len(), got.len());
                for (i, (a, b)) in expected.iter().zip(got.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{m} {k} {n} at {i} {a} {b}");
                }
            }
        }
    }
}
