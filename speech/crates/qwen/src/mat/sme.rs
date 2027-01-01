//! Apple SME2, 16x16 outer products for full prompt Q4. A subset of workers
//! share the normal NEON work queue: SME compute units are shared by cores.
use super::{Act, Mat, Pool};
use std::{
    arch::aarch64::*,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};
std::arch::global_asm!(include_str!("sme.S"), options(raw));
unsafe extern "C" {
    fn qwen_engine_svl() -> usize;
    pub(super) fn qwen_engine_za_free() -> usize;
    fn qwen_engine_q4_16(
        a: *const Panel,
        w: *const i8,
        z: *const f32,
        bias: *const f32,
        y: *mut f32,
        stride: usize,
        groups: usize,
        m: usize,
    );
}
pub(super) fn available() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        let has = |feature: &std::ffi::CStr| unsafe {
            let mut value = 0i32;
            let mut len = 4;
            libc::sysctlbyname(
                feature.as_ptr(),
                (&mut value as *mut i32).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            ) == 0
                && value == 1
        };
        has(c"hw.optional.arm.FEAT_SME2")
            && has(c"hw.optional.arm.SME_I8I32")
            && has(c"hw.optional.arm.SME_F32F32")
            && unsafe { qwen_engine_svl() == 64 }
    })
}
#[repr(C, align(64))]
#[derive(Copy, Clone)]
struct Panel {
    quads: [[u32; 16]; 16],
    scales: [f32; 16],
}
struct Plan {
    active: usize,
    total: usize,
    tiles: Vec<Panel>,
}
impl Plan {
    fn owns(&self, id: usize) -> bool {
        // Spread across the pool; never clobber a caller's dormant ZA. The
        // non-streaming Rust path can also be called from a private-ZA function.
        (id * self.active) % self.total < self.active && unsafe { qwen_engine_za_free() == 1 }
    }
    // Each claimed tile is an independent 16-column slice of a range of rows.
    // Expand one K×16 stripe per task. The assembly requires an even number of
    // groups and reads only padded panels (including the final short tile).
    unsafe fn run(&self, mat: &Mat, y: *mut f32, m: usize, next: &AtomicUsize, width: usize) {
        let groups = mat.k / 64;
        let mut scratch = vec![super::Line([0; 64]); mat.k / 4];
        loop {
            let Some((t, row, count)) = job(next, m, mat.n, width) else {
                break;
            };
            unsafe {
                let src = mat.w.lines().as_ptr().add(t * groups * 8).cast::<u8>();
                let dst = scratch.as_mut_ptr().cast::<u8>();
                for i in 0..groups * 8 {
                    for j in 0..4 {
                        let q = vld1q_u8(src.add(64 * i + 16 * j));
                        let lo = vsubq_u8(vandq_u8(q, vdupq_n_u8(15)), vdupq_n_u8(8));
                        let hi = vsubq_u8(vshrq_n_u8::<4>(q), vdupq_n_u8(8));
                        vst1q_u8(dst.add(i * 128 + j * 16), lo);
                        vst1q_u8(dst.add(i * 128 + j * 16 + 64), hi);
                    }
                }
                qwen_engine_q4_16(
                    self.tiles.as_ptr().add(row / 16 * groups),
                    dst.cast(),
                    mat.w.scales().as_ptr().add(t * groups).cast(),
                    mat.bias.as_ptr().add(t * 16),
                    y.add(t * 16 + row * mat.n),
                    mat.n * 4,
                    groups,
                    count,
                );
            }
        }
    }
}
std::arch::global_asm!(include_str!("neon.S"), options(raw));
unsafe extern "C" {
    fn qwen_engine_pair(
        w: *const u8,
        x: *const u8,
        z: *const f32,
        sc: *const f32,
        dst: *mut f32,
        loops: usize,
    );
}
pub(super) struct Pairs {
    data: Vec<super::Line>,
    scales: Vec<[f32; 4]>,
}
impl Pairs {
    pub(super) fn pack(p: &Pool, a: &Act, m: usize, k: usize) -> Option<Self> {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return None;
        }
        let groups = k / 64;
        let rows = m.div_ceil(6) * 6;
        let mut data = vec![super::Line([0; 64]); groups * rows];
        let mut scales = vec![[0.; 4]; groups * rows / 2];
        let addr = scales.as_mut_ptr() as usize;
        // Interleave input pairs at 8-byte granularity for SMMLA. Each
        // pair belongs to just one chunk, including its [a,a,b,b] scales.
        // Zero-pad to a multiple of six rows for the unrolled loop.
        p.chunks(&mut data, 2, |start, buf| unsafe {
            for i in 0..buf.len() / 2 {
                let t = 2 * (start + i);
                let r = t % rows;
                if r >= m {
                    continue;
                }
                let g = t / rows * m + r;
                let a0 = a.scales[g];
                let a1 = if r + 1 < m { a.scales[g + 1] } else { 0. };
                *(addr as *mut [f32; 4]).add(t / 2) = [a0, a0, a1, a1];
                let x = a.data.as_ptr().add(g * 64);
                let y = if r + 1 < m { x.add(64) } else { x };
                let dst = buf.as_mut_ptr().add(i * 2).cast::<u8>();
                for j in 0..4 {
                    let a = vld1q_u64(x.add(16 * j).cast());
                    let b = vld1q_u64(y.add(16 * j).cast());
                    vst1q_u64(dst.add(32 * j).cast(), vzip1q_u64(a, b));
                    vst1q_u64(dst.add(32 * j + 16).cast(), vzip2q_u64(a, b));
                }
            }
        });
        Some(Self { data, scales })
    }
    pub(super) unsafe fn run(
        &self,
        mat: &Mat,
        y: *mut f32,
        m: usize,
        next: &AtomicUsize,
        width: usize,
    ) {
        unsafe {
            let groups = mat.k / 64;
            let rows = m.div_ceil(6) * 6;
            // Tile stays in SMMLA lane order through all K groups. Each
            // six-row block is [3 row pairs][8 col pairs][2 rows][2 cols].
            // Deinterleave only at the final store, skipping padded rows.
            let mut tile = vec![0f32; 16 * rows];
            let mut w = [vdupq_n_s8(0); 64];
            loop {
                let Some((t, row, count)) = job(next, m, mat.n, width) else {
                    break;
                };
                tile[..count.div_ceil(6) * 96].fill(0.);
                for g in 0..groups {
                    let idx = t * groups + g;
                    let src = mat.w.lines().as_ptr().add(idx * 8).cast::<u8>();
                    for i in 0..32 {
                        let q = vld1q_u8(src.add(16 * i));
                        let l = vreinterpretq_s32_u8(vsubq_u8(
                            vandq_u8(q, vdupq_n_u8(15)),
                            vdupq_n_u8(8),
                        ));
                        let h = vreinterpretq_s32_u8(vsubq_u8(vshrq_n_u8::<4>(q), vdupq_n_u8(8)));
                        w[2 * i] = vreinterpretq_s8_s32(vzip1q_s32(l, h));
                        w[2 * i + 1] = vreinterpretq_s8_s32(vzip2q_s32(l, h));
                    }
                    qwen_engine_pair(
                        w.as_ptr().cast(),
                        self.data.as_ptr().add(g * rows + row).cast(),
                        mat.w.scales()[idx].0.as_ptr(),
                        self.scales.as_ptr().add((g * rows + row) / 2).cast(),
                        tile.as_mut_ptr(),
                        count.div_ceil(6),
                    );
                }
                for i in (0..count).step_by(2) {
                    for j in 0..4 {
                        let src = tile.as_ptr().add(i * 16 + 8 * j);
                        let a = vld1q_u64(src.cast());
                        let b = vld1q_u64(src.add(4).cast());
                        let col = t * 16 + j * 4;
                        let bias = vld1q_f32(mat.bias.as_ptr().add(col));
                        vst1q_f32(
                            y.add((row + i) * mat.n + col),
                            vaddq_f32(bias, vreinterpretq_f32_u64(vzip1q_u64(a, b))),
                        );
                        if i + 1 < count {
                            vst1q_f32(
                                y.add((row + i + 1) * mat.n + col),
                                vaddq_f32(bias, vreinterpretq_f32_u64(vzip2q_u64(a, b))),
                            )
                        }
                    }
                }
            }
        }
    }
}
// Quantize once into a small block of sixteen rows. While hot, store both the
// SME quad-transpose and I8MM pair-interleave. Do not materialize a third
// full-size activation array, unused correction sums, or separate zero fills.
pub(super) fn fused(p: &Pool, mat: &Mat, x: &[f32], m: usize, out: &mut Vec<f32>) -> bool {
    let k = mat.k;
    if m < 20
        || k == 0
        || k % 128 != 0
        || !available()
        || !std::arch::is_aarch64_feature_detected!("i8mm")
    {
        return false;
    }
    let groups = k / 64;
    let rows = m.div_ceil(6) * 6;
    let count = m.div_ceil(16) * groups;
    let len = m.checked_mul(mat.n).unwrap();
    assert!(x.len() == m * k && out.capacity() >= len);
    let mut pairs = Pairs {
        data: Vec::with_capacity(rows * groups),
        scales: Vec::with_capacity(rows * groups / 2),
    };
    let mut plan = Plan {
        tiles: Vec::with_capacity(count),
        active: crate::apple::sme_lanes(p.n()),
        total: p.n(),
    };
    // One chunk per (16-row block, K group). The pair layout has a
    // multiple-of-six row stride; a chunk owns its even row range there
    // as well, with the last chunk of each group initializing its padding.
    let b = pairs.data.as_mut_ptr() as usize;
    let s = pairs.scales.as_mut_ptr() as usize;
    p.chunks(
        &mut plan.tiles.spare_capacity_mut()[..count],
        1,
        |start, buf| unsafe {
            for (i, panel) in buf.iter_mut().enumerate() {
                let idx = i + start;
                let row = 16 * (idx / groups);
                let g = idx % groups;
                let take = (m - row).min(16);
                let mut a = [super::Line([0; 64]); 16];
                let tile = panel.as_mut_ptr();
                let sc = std::ptr::addr_of_mut!((*tile).scales).cast::<f32>();
                for r in 0..take {
                    let z = (row + r) * k + g * 64;
                    let (scale, _) = super::arm::quant(&x[z..z + 64], &mut a[r].0, true);
                    sc.add(r).write(scale);
                }
                for r in take..16 {
                    sc.add(r).write(0.);
                }
                let dst = std::ptr::addr_of_mut!((*tile).quads).cast::<u8>();
                for r in (0..16).step_by(4) {
                    for j in 0..4 {
                        let load = |t: usize| vld1q_u32(a[r + t].0.as_ptr().add(j * 16).cast());
                        let (a, b, c, d) = (load(0), load(1), load(2), load(3));
                        let ab0 = vreinterpretq_u64_u32(vzip1q_u32(a, b));
                        let ab1 = vreinterpretq_u64_u32(vzip2q_u32(a, b));
                        let cd0 = vreinterpretq_u64_u32(vzip1q_u32(c, d));
                        let cd1 = vreinterpretq_u64_u32(vzip2q_u32(c, d));
                        let d = dst.add(j * 256 + r * 4);
                        vst1q_u64(d.cast(), vzip1q_u64(ab0, cd0));
                        vst1q_u64(d.add(64).cast(), vzip2q_u64(ab0, cd0));
                        vst1q_u64(d.add(128).cast(), vzip1q_u64(ab1, cd1));
                        vst1q_u64(d.add(192).cast(), vzip2q_u64(ab1, cd1));
                    }
                }
                // A block ending exactly at m may own up to four additional rows.
                // For an odd m the mate of row m-1 is the zero-filled scratch row.
                let end = if m - row <= 16 { rows - row } else { 16 };
                for r in (0..end).step_by(2) {
                    let idx = g * rows + row + r;
                    let dst = (b as *mut super::Line).add(idx).cast::<u8>();
                    let scale = (s as *mut [f32; 4]).add(idx / 2);
                    if r >= take {
                        dst.write_bytes(0, 128);
                        scale.write([0.; 4]);
                        continue;
                    }
                    let (a0, a1) = (*sc.add(r), *sc.add(r + 1));
                    scale.write([a0, a0, a1, a1]);
                    for j in 0..4 {
                        let x = vld1q_u64(a[r].0.as_ptr().add(j * 16).cast());
                        let y = vld1q_u64(a[r + 1].0.as_ptr().add(j * 16).cast());
                        vst1q_u64(dst.add(32 * j).cast(), vzip1q_u64(x, y));
                        vst1q_u64(dst.add(32 * j + 16).cast(), vzip2q_u64(x, y));
                    }
                }
            }
        },
    );
    // Both layouts are fully initialized and the packing workers have joined.
    unsafe {
        plan.tiles.set_len(count);
        pairs.data.set_len(rows * groups);
        pairs.scales.set_len(rows * groups / 2);
    }
    let next = AtomicUsize::new(0);
    let y = out.as_mut_ptr() as usize;
    let width = p.n();
    p.run(|id| unsafe {
        if plan.owns(id) {
            plan.run(mat, y as *mut f32, m, &next, width);
        } else {
            pairs.run(mat, y as *mut f32, m, &next, width);
        }
    });
    unsafe {
        out.set_len(len);
    }
    true
}

// For large prompts a whole M×16 slice can strand the other workers behind
// one slow lane. Subdivide only the last pool-width of slices, to retain weight
// reuse for the common case. 96 rows = two common periods of six-row I8MM
// blocks and sixteen-row SME blocks. Earlier Macs keep the whole-slice queue.
#[inline]
fn job(next: &AtomicUsize, m: usize, n: usize, width: usize) -> Option<(usize, usize, usize)> {
    const BLOCK: usize = 2 * 48;
    let idx = next.fetch_add(1, Ordering::Relaxed);
    let first = (n / 16).saturating_sub(width);
    if idx < first {
        return Some((idx, 0, m));
    }
    let pieces = m.div_ceil(BLOCK);
    let t = first + (idx - first) / pieces;
    if t >= n / 16 {
        return None;
    }
    let row = (idx - first) % pieces * BLOCK;
    Some((t, row, (m - row).min(BLOCK)))
}

#[test]
fn mixed_panels_match_serial() {
    if !available() {
        return;
    }
    let p = Pool::for_engine(&[0, 1, 2, 3, 4, 5]).unwrap();
    let k = 256;
    let n = 160;
    let seq = |size| {
        (0..size)
            .map(|i| ((i * 11117usize) % 859) as f32 / 512. - 0.8)
            .collect::<Vec<_>>()
    };
    let mat = Mat::pack(&p, k, &seq(n * k), seq(n), super::Prec::Q4);
    let x = seq(309 * k);
    let expected = x
        .chunks_exact(k)
        .flat_map(|row| mat.mul(&p, row))
        .collect::<Vec<_>>();
    for m in [20, 21, 32, 63, 95, 96, 97, 145, 192, 193, 308, 309] {
        for width in [2, 3, 6] {
            let _guard = p.narrow(width);
            let got = mat.mul(&p, &x[..m * k]);
            assert_eq!(got.len(), m * n);
            for (i, (a, b)) in expected.iter().zip(got.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{width} lanes, {m} rows, at {i}");
            }
        }
    }
}
