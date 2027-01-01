//! Linear layer storage: one 64-byte line of weights holds 4 consecutive input
//! weights for each of 16 outputs. One broadcast and two VNNI dots consume it.
//! Q4 packs consecutive K quads into paired nibbles; per-64 least-squares scales.
use crate::pool::Pool;
#[cfg(target_arch = "aarch64")]
mod arm;
mod packed;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod sme;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod sme8;
#[cfg(target_arch = "aarch64")]
use arm as direct;
#[cfg(target_arch = "x86_64")]
use x86 as direct;
#[cfg(target_arch = "x86_64")]
pub(crate) mod decode;
#[cfg(target_arch = "x86_64")]
mod x86;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prec {
    Q8,
    Q4,
    Q4G32,
    F32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Avx2,
    Vnni,
    #[cfg(target_arch = "aarch64")]
    Dot,
}
impl Prec {
    pub fn group(self) -> usize {
        match self {
            Prec::Q4 => 64,
            Prec::Q4G32 => 32,
            _ => 0,
        }
    }
}
impl Isa {
    pub(crate) fn direct() -> bool {
        #[cfg(target_arch = "aarch64")]
        return Self::detect() == Self::Dot;
        #[cfg(not(target_arch = "aarch64"))]
        return Self::detect() != Self::Scalar;
    }
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            if !cfg!(feature = "avx2-only") && is_x86_feature_detected!("avxvnni") {
                return Self::Vnni;
            }
            return Self::Avx2;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Self::Dot;
        }
        Self::Scalar
    }
}
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Group([f32; 16]);
struct Archive {
    file: std::sync::Arc<memmap2::Mmap>,
    start: usize,
    bytes: usize,
    scales: usize,
    n: usize,
}
struct Storage {
    data: Vec<Line>,
    mapped: Option<memmap2::Mmap>,
    archive: Option<Archive>,
    scales: Vec<Group>,
    correction: Vec<[i32; 16]>,
    fp: Vec<f32>,
}
pub struct Mat {
    pub(crate) k: usize,
    pub(crate) n: usize,
    pub(crate) prec: Prec,
    w: Storage,
    rescale: Vec<f32>,
    bias: Vec<f32>,
}
struct Act {
    data: Vec<u8>,
    scales: Vec<f32>,
    sums: Vec<i32>,
}
fn max_abs(x: &[f32]) -> f32 {
    let mut peak = 0f32;
    for &a in x {
        peak = peak.max(a.abs());
    }
    peak
}
// Signed Q4, range [-8,7] with sign chosen to keep the larger extreme.
fn q4(x: &[f32]) -> f32 {
    let mut peak = 0f32;
    for &a in x {
        if a.abs() > peak.abs() {
            peak = a
        }
    }
    let mut scale = peak * (-1. / 8.);
    if scale == 0. {
        return 1.;
    }
    for _ in 0..2 {
        let r = scale.recip();
        let (mut num, mut den) = (0f32, 0f32);
        for &a in x {
            let q = (a * r).round_ties_even().clamp(-8., 7.);
            num += a * q;
            den += q * q;
        }
        scale = num / den;
    }
    scale
}
impl Act {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn panel_acts(p: &Pool, x: &[f32], k: usize, g: usize) -> Self {
        let m = x.len() / k;
        let groups = k / g;
        let mut data = vec![0u8; x.len()];
        let mut scales = vec![0.; m * groups];
        let mut sums = vec![0; m * groups];
        let d = scales.as_mut_ptr() as usize;
        let c = sums.as_mut_ptr() as usize;
        // Activation groups become contiguous along M. Each thread owns a
        // subset of K groups from every row of the input.
        p.chunks(&mut data, m * g, |start, buf| {
            let end = buf.len() / (m * g);
            for i in 0..m {
                for j in 0..end {
                    let src = &x[i * k + (j + start) * g..][..g];
                    let dst = &mut buf[(j * m + i) * g..][..g];
                    let idx = (j + start) * m + i;
                    unsafe {
                        let (s, b) = direct::quant(src, dst, true);
                        *(d as *mut f32).add(idx) = s;
                        *(c as *mut i32).add(idx) = b;
                    }
                }
            }
        });
        Self { data, scales, sums }
    }
    fn new(p: &Pool, x: &[f32], k: usize, group: usize, _isa: Isa) -> Self {
        #[cfg(target_arch = "x86_64")]
        let quant = if _isa == Isa::Avx2 {
            x86::quant_impl::<true>
        } else {
            x86::quant_impl::<false>
        };
        #[cfg(target_arch = "aarch64")]
        let quant = direct::quant;
        let q4 = group > 0;
        let block = if q4 { group } else { k };
        let len = x.len() / block;
        let mut data = vec![0; x.len()];
        let mut scales = vec![0f32; len];
        let mut sums = vec![0i32; len];
        let ss = scales.as_mut_ptr() as usize;
        let cs = sums.as_mut_ptr() as usize;
        let act = |start: usize, out: &mut [u8]| {
            for (i, y) in out.chunks_exact_mut(block).enumerate() {
                let i = start + i;
                let row = &x[i * block..][..block];
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if block % 32 == 0 && crate::simd::fast() {
                    unsafe {
                        let (scale, sum) = quant(row, y, q4);
                        *(ss as *mut f32).add(i) = scale;
                        *(cs as *mut i32).add(i) = sum;
                    }
                    continue;
                }
                let scale = max_abs(row).max(1e-30) / 127.;
                let inv = scale.recip();
                let mut sum = 0;
                for (dst, &v) in y.iter_mut().zip(row) {
                    let a = (v * inv).round_ties_even() as i8;
                    *dst = if q4 { a as u8 } else { (a as u8) ^ 128 };
                    sum += a as i32;
                }
                unsafe {
                    *(ss as *mut f32).add(i) = scale;
                    *(cs as *mut i32).add(i) = sum * 8;
                }
            }
        };
        if x.len() >= 16000
            || (group == 64 && x.len() > k && len / p.n() >= 8 && Isa::detect() == Isa::Vnni)
        {
            p.chunks(&mut data, block, act)
        } else {
            act(0, &mut data)
        }
        Self { data, scales, sums }
    }
}
impl Mat {
    pub fn pack(p: &Pool, k: usize, w: &[f32], bias: Vec<f32>, prec: Prec) -> Self {
        let n = w.len() / k;
        assert_eq!(k * n, w.len());
        assert_eq!(n % 16, 0);
        assert!(bias.is_empty() || bias.len() == n);
        let bias = if bias.is_empty() { vec![0.; n] } else { bias };
        let mut s = Storage {
            data: vec![],
            mapped: None,
            archive: None,
            scales: vec![],
            correction: vec![],
            fp: vec![],
        };
        if prec == Prec::F32 {
            s.fp = vec![0.; n * k];
            p.chunks(&mut s.fp, k * 16, |start, dst| {
                for (i, tile) in dst.chunks_exact_mut(k * 16).enumerate() {
                    for j in 0..16 {
                        let row = &w[((start + i) * 16 + j) * k..][..k];
                        for d in 0..k {
                            tile[d * 16 + j] = row[d]
                        }
                    }
                }
            });
        } else {
            assert_eq!(k % prec.group().max(4), 0);
            let four = prec.group() > 0;
            let block = if four { prec.group() } else { k };
            let groups = k / block;
            let lines = k / if four { 8 } else { 4 };
            s.scales = vec![Group([0.; 16]); groups * n / 16];
            s.correction = vec![[0; 16]; n / 16];
            s.data = vec![Line([0; 64]); lines * n / 16];
            let scales = s.scales.as_mut_ptr() as usize;
            let corrections = s.correction.as_mut_ptr() as usize;
            p.chunks(&mut s.data, lines, |start, dst| {
                for (i, tile) in dst.chunks_exact_mut(lines).enumerate() {
                    let t = i + start;
                    let mut correction = [0; 16];
                    for b in 0..groups {
                        let mut scale = [0.; 16];
                        for j in 0..16 {
                            let row = &w[(t * 16 + j) * k + b * block..][..block];
                            let d = if four {
                                q4(row)
                            } else {
                                max_abs(row).max(1e-30) / 127.
                            };
                            scale[j] = d;
                            let r = 1. / d;
                            if four {
                                for (idx, a) in row.chunks_exact(8).enumerate() {
                                    let pack = |v: f32| {
                                        ((v * r).round_ties_even().clamp(-8., 7.) as i32 + 8) as u8
                                    };
                                    let line = &mut tile[b * (block / 8) + idx].0;
                                    for u in 0..4 {
                                        line[4 * j + u] = pack(a[u]) | (pack(a[u + 4]) << 4);
                                    }
                                }
                            } else {
                                let mut sum = 0;
                                for (idx, a) in row.chunks_exact(4).enumerate() {
                                    let line = &mut tile[idx].0;
                                    for u in 0..4 {
                                        let q = (a[u] * r).round_ties_even() as i8;
                                        sum += q as i32;
                                        line[4 * j + u] = q as u8;
                                    }
                                }
                                correction[j] = sum * 128;
                            }
                        }
                        unsafe {
                            *(scales as *mut Group).add(t * groups + b) = Group(scale);
                        }
                    }
                    unsafe {
                        *(corrections as *mut [i32; 16]).add(t) = correction;
                    }
                }
            });
        }
        Self {
            k,
            n,
            prec,
            w: s,
            rescale: vec![],
            bias,
        }
    }
    /// Interleave causal window construction and activation quantization. One
    /// worker-local scratch row replaces the f32 history and im2col matrices.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn causal_q8(
        &self,
        p: &Pool,
        past: &mut [f32],
        x: &[f32],
        ic: usize,
        dil: usize,
    ) -> Vec<f32> {
        let k = self.k;
        let n = self.n;
        let m = x.len() / ic;
        let taps = k / ic;
        assert_eq!(self.prec, Prec::Q8);
        assert!(Isa::direct());
        assert_eq!(k % 32, 0);
        assert_eq!(k % ic, 0);
        assert_eq!(x.len() % ic, 0);
        assert_eq!(past.len(), (taps - 1) * ic * dil);
        let bytes = m.checked_mul(k).unwrap();
        let mut a = Act {
            data: Vec::with_capacity(bytes),
            scales: vec![0.; m],
            sums: vec![],
        };
        let ss = a.scales.as_mut_ptr() as usize;
        let storage = &mut a.data.spare_capacity_mut()[..bytes];
        p.chunks(storage, k, |start, rows| {
            // Keep the first write local to each worker. A serial zero-fill
            // can be more expensive than the quantization for short filters.
            let rows = unsafe {
                let p = rows.as_mut_ptr().cast::<u8>();
                p.write_bytes(0, rows.len());
                std::slice::from_raw_parts_mut(p, rows.len())
            };
            let mut work = vec![0.; k];
            for (i, dst) in rows.chunks_exact_mut(k).enumerate() {
                let offset = (start + i) * ic;
                let row = if dil == 1 && offset >= past.len() {
                    &x[offset - past.len()..][..k]
                } else {
                    for (t, part) in work.chunks_exact_mut(ic).enumerate() {
                        let pos = offset + t * dil * ic;
                        let src = if pos < past.len() {
                            &past[pos..]
                        } else {
                            &x[pos - past.len()..]
                        };
                        part.copy_from_slice(&src[..ic]);
                    }
                    &work[..]
                };
                // The pool owns disjoint intervals of both activation arrays.
                unsafe { *(ss as *mut f32).add(start + i) = direct::quant(row, dst, false).0 }
            }
        });
        // All rows initialized above.
        unsafe {
            a.data.set_len(bytes);
        }
        let keep = past.len().min(x.len());
        let off = past.len() - keep;
        past.copy_within(keep.., 0);
        past[off..].copy_from_slice(&x[x.len() - keep..]);
        let len = m.checked_mul(n).unwrap();
        let mut out = Vec::<f32>::with_capacity(len);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if sme8::run(self, p, &a, &mut out, m) {
            return out;
        }
        let y = out.as_mut_ptr() as usize;
        let split = p.split();
        #[cfg(target_arch = "x86_64")]
        let kernel = if Isa::detect() == Isa::Vnni {
            x86::q8
        } else {
            x86::q8_avx
        };
        #[cfg(target_arch = "aarch64")]
        let kernel = direct::q8;
        p.run(|id| unsafe {
            if n <= 192 && m >= 96 {
                let (lo, hi) = split.range(id, m);
                kernel(self, &a, y as *mut f32, lo, hi, 0, n / 16)
            } else {
                let (t0, t1) = split.range(id, n / 16);
                kernel(self, &a, y as *mut f32, 0, m, t0, t1)
            }
        });
        // The GEMM workers fully initialize either disjoint time ranges or
        // disjoint sets of 16-column tiles, just as in mul_as.
        unsafe {
            out.set_len(len);
        }
        out
    }
    /// Fused prefill feed-forward. Keep 64 adjacent columns per worker,
    /// discard their fp32 intermediates as soon as down's inputs are packed.
    /// Shape and quantization gates exclude student/custom projection scales.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn feedforward(&self, p: &Pool, x: &[f32], down: &Mat) -> Option<Vec<f32>> {
        let m = x.len() / self.k;
        if m < 20
            || self.prec != Prec::Q4
            || down.prec != Prec::Q4
            || self.n != 2 * down.k
            || !self.rescale.is_empty()
            || !down.rescale.is_empty()
            || Isa::detect() == Isa::Scalar
            || (!p.library && std::env::var_os("FUSE").is_none())
        {
            return None;
        }
        assert_eq!(x.len(), m * self.k);
        assert_eq!(down.k % 64, 0);
        let a = Act::panel_acts(p, x, self.k, 64);
        let groups = down.k / 64;
        let mut packed = Act {
            data: vec![0; down.k * m],
            scales: vec![0.; groups * m],
            sums: vec![0; groups * m],
        };
        let x = packed.data.as_mut_ptr() as usize;
        let z = packed.scales.as_mut_ptr() as usize;
        let c = packed.sums.as_mut_ptr() as usize;
        let split = p.split();
        p.run(|id| {
            let (lo, hi) = split.range(id, groups);
            let mut up = vec![0.; 64 * m];
            let mut gate = vec![0.; 64 * m];
            let mut row = [0.; 64];
            for g in lo..hi {
                unsafe {
                    // Each g is exclusively owned by one worker. panel writes the
                    // specified four tiles into a contiguous row-major 64-wide slab.
                    x86::panel::<64>(self, &a, up.as_mut_ptr(), m, 4 * g, 4 * g + 4, 64, 4 * g);
                    let h = 4 * (g + groups);
                    x86::panel::<64>(self, &a, gate.as_mut_ptr(), m, h, h + 4, 64, h);
                    for i in 0..m {
                        crate::simd::gated64(&up[i * 64..][..64], &gate[i * 64..][..64], &mut row);
                        let offset = g * m + i;
                        let dst =
                            std::slice::from_raw_parts_mut((x as *mut u8).add(64 * offset), 64);
                        let (s, b) = x86::quant(&row, dst, true);
                        *(z as *mut f32).add(offset) = s;
                        *(c as *mut i32).add(offset) = b;
                    }
                }
            }
        });
        let len = m.checked_mul(down.n).unwrap();
        let mut out = Vec::<f32>::with_capacity(len);
        let y = out.as_mut_ptr() as usize;
        p.run(|id| {
            let (lo, hi) = split.range(id, down.n / 16);
            unsafe { x86::panel::<64>(down, &packed, y as *mut f32, m, lo, hi, down.n, 0) }
        });
        // panel writes all rows of every column tile before returning.
        unsafe { out.set_len(len) }
        Some(out)
    }
    pub fn mul(&self, p: &Pool, x: &[f32]) -> Vec<f32> {
        self.mul_as(p, x, Isa::detect())
    }
    fn mul_as(&self, p: &Pool, x: &[f32], isa: Isa) -> Vec<f32> {
        let k = self.k;
        let n = self.n;
        assert_eq!(x.len() % k, 0);
        let m = x.len() / k;
        let scaled;
        let x = if self.rescale.is_empty() {
            x
        } else {
            let mut y = x.to_vec();
            let f = |_: usize, rows: &mut [f32]| {
                for row in rows.chunks_exact_mut(k) {
                    for (v, z) in row.iter_mut().zip(&self.rescale) {
                        *v *= z;
                    }
                }
            };
            if x.len() >= 16000 {
                p.chunks(&mut y, k, f)
            } else {
                f(0, &mut y)
            }
            scaled = y;
            &scaled[..]
        };
        let len = n.checked_mul(m).unwrap();
        let mut out = Vec::<f32>::with_capacity(len);
        let dst = out.as_mut_ptr() as usize;
        #[cfg(target_arch = "x86_64")]
        let panel = m >= 20
            && self.prec.group() > 0
            && isa != Isa::Scalar
            && (p.library || std::env::var_os("PANEL").is_some());
        #[cfg(target_arch = "aarch64")]
        let panel = m >= 20 && self.prec == Prec::Q4 && isa == Isa::Dot;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if panel && sme::fused(p, self, x, m, &mut out) {
            return out;
        }
        let acts = || {
            if self.prec == Prec::F32 {
                Act {
                    data: vec![],
                    scales: vec![],
                    sums: vec![],
                }
            } else {
                Act::new(p, x, k, self.prec.group(), isa)
            }
        };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let a = if panel {
            Act::panel_acts(p, x, k, self.prec.group())
        } else {
            acts()
        };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let a = acts();
        #[cfg(target_arch = "aarch64")]
        let next = std::sync::atomic::AtomicUsize::new(0);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if isa == Isa::Dot && self.prec == Prec::Q8 && sme8::run(self, p, &a, &mut out, m) {
            return out;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let pairs = if panel {
            sme::Pairs::pack(p, &a, m, k)
        } else {
            None
        };
        let split = p.split();
        p.run(|id| {
            let (t0, t1) = split.range(id, n / 16);
            // Static kernels own [16*t0,16*t1); dynamic kernels claim disjoint jobs.
            let y = dst as *mut f32;
            #[cfg(target_arch = "aarch64")]
            if isa == Isa::Dot {
                unsafe {
                    match self.prec {
                        Prec::Q8 if m >= 96 && n <= 192 => {
                            let (lo, hi) = split.range(id, m);
                            arm::run::<0>(self, &a, y, lo, hi, 0, n / 16)
                        }
                        Prec::Q8 => arm::run::<0>(self, &a, y, 0, m, t0, t1),
                        Prec::Q4 if panel => {
                            // Mixed-speed Apple cores: give each freed worker another
                            // 16-column tile. Each tile has just one writer.
                            #[cfg(target_os = "macos")]
                            if let Some(pairs) = &pairs {
                                pairs.run(self, y, m, &next, 0);
                                return;
                            }
                            loop {
                                let t = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if t >= n / 16 {
                                    break;
                                }
                                arm::panel::<64>(self, &a, y, m, t, t + 1, n, 0)
                            }
                        }
                        Prec::Q4 => arm::run::<64>(self, &a, y, 0, m, t0, t1),
                        Prec::Q4G32 => arm::run::<32>(self, &a, y, 0, m, t0, t1),
                        Prec::F32 => arm::fp(self, x, y, m, t0, t1),
                    }
                    return;
                }
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                if panel {
                    if self.prec.group() == 64 {
                        x86::panel::<64>(self, &a, y, m, t0, t1, n, 0)
                    } else {
                        x86::panel::<32>(self, &a, y, m, t0, t1, n, 0)
                    }
                    return;
                }
                if isa != Isa::Scalar {
                    match self.prec {
                        Prec::Q8 => {
                            if isa == Isa::Vnni {
                                if m >= 96 && n <= 192 {
                                    let (lo, hi) = split.range(id, m);
                                    x86::q8(self, &a, y, lo, hi, 0, n / 16)
                                } else {
                                    x86::q8(self, &a, y, 0, m, t0, t1)
                                }
                            } else {
                                if m >= 96 && n <= 192 {
                                    let (lo, hi) = split.range(id, m);
                                    x86::q8_avx(self, &a, y, lo, hi, 0, n / 16)
                                } else {
                                    x86::q8_avx(self, &a, y, 0, m, t0, t1)
                                }
                            }
                        }
                        Prec::Q4 => {
                            if isa == Isa::Vnni {
                                x86::q4::<64>(self, &a, y, m, t0, t1)
                            } else {
                                x86::q4_avx::<64>(self, &a, y, m, t0, t1)
                            }
                        }
                        Prec::Q4G32 => {
                            if isa == Isa::Vnni {
                                x86::q4::<32>(self, &a, y, m, t0, t1)
                            } else {
                                x86::q4_avx::<32>(self, &a, y, m, t0, t1)
                            }
                        }
                        Prec::F32 => x86::fp(self, x, y, m, t0, t1),
                    }
                    return;
                }
            }
            for t in t0..t1 {
                for j in 0..16 {
                    for r in 0..m {
                        let col = t * 16 + j;
                        let mut v = self.bias[col];
                        match self.prec {
                            Prec::F32 => {
                                for d in 0..k {
                                    v += x[r * k + d] * self.w.fp[(t * k + d) * 16 + j]
                                }
                            }
                            Prec::Q8 => {
                                let mut sum = 0i32;
                                for d in 0..k {
                                    let w = self.w.lines()[(t * k + d) / 4].0[4 * j + d % 4] as i8;
                                    sum += w as i32 * (a.data[r * k + d] as i32 - 128)
                                }
                                v += sum as f32 * a.scales[r] * self.w.scales()[t].0[j];
                            }
                            Prec::Q4 | Prec::Q4G32 => {
                                let g = self.prec.group();
                                for b in 0..k / g {
                                    let mut sum = 0i32;
                                    for d in b * g..(b + 1) * g {
                                        let w = self.w.lines()[(t * k + d) / 8].0[4 * j + d % 4]
                                            >> (d % 8 / 4 * 4);
                                        sum +=
                                            ((w & 15) as i32 - 8) * (a.data[r * k + d] as i8 as i32)
                                    }
                                    v += sum as f32
                                        * a.scales[r * k / g + b]
                                        * self.w.scales()[t * k / g + b].0[j];
                                }
                            }
                        }
                        unsafe {
                            *y.add(r * n + col) = v;
                        }
                    }
                }
            }
        });
        // Every kernel above writes all M×N results, using disjoint 16-wide
        // column tiles or disjoint row ranges. No read is made from the fresh
        // output before the pool has successfully joined all writers.
        unsafe { out.set_len(len) }
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4_pair_wrap() {
        if Isa::detect() == Isa::Scalar {
            return;
        }
        // Force the i16 partial totals past both endpoints. In addition,
        // opposite signs in the two pairs make a single global correction
        // inadequate. Unit scales and integral sums make this bit-exact.
        let pool = Pool::for_engine(&[0, 2, 4]).unwrap();
        let (k, n) = (128, 48);
        let w = (0..k * n)
            .map(|i| {
                if i % 32 == 0 || i / k % 3 == 0 || (i / k % 3 == 1 && i & 2 == 0) {
                    -8.
                } else {
                    7.
                }
            })
            .collect::<Vec<_>>();
        for prec in [Prec::Q4, Prec::Q4G32] {
            let mat = Mat::pack(&pool, k, &w, vec![], prec);
            for m in [1, 2, 7, 23] {
                let x = (0..k * m)
                    .map(|i| {
                        if (i / k & 1 != 0) ^ (i / k & 2 != 0 && i & 2 != 0) {
                            -127.
                        } else {
                            127.
                        }
                    })
                    .collect::<Vec<_>>();
                let gold = mat.mul_as(&pool, &x, Isa::Scalar);
                let got = mat.mul_as(&pool, &x, Isa::Avx2);
                assert_eq!(got, gold, "{prec:?} m={m}");
            }
        }
    }
    #[test]
    fn compare_to_scalar() {
        let pool = Pool::new(&[0, 2, 4]);
        for prec in [Prec::Q4, Prec::Q4G32, Prec::Q8, Prec::F32] {
            let k = 192;
            let n = 64;
            let seq = |a: usize| (0..a).map(|i| (i as f32 * 3.4).sin()).collect::<Vec<_>>();
            let w = seq(k * n);
            let b = seq(n);
            let mat = Mat::pack(&pool, k, &w, b.clone(), prec);
            for m in [1, 2, 3, 4, 5, 6, 8, 9, 65] {
                let x = seq(m * k);
                let gold = mat.mul_as(&pool, &x, Isa::Scalar);
                let mut err = 0.;
                let mut sq = 0.;
                for (i, &g) in gold.iter().enumerate() {
                    let v = b[i % n]
                        + w[i % n * k..][..k]
                            .iter()
                            .zip(&x[i / n * k..])
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                    err += (v - g) * (v - g);
                    sq += v * v;
                }
                assert!(
                    err < sq * 0.005,
                    "{prec:?} {m} rel error {}",
                    (err / sq).sqrt()
                );
                let max = Isa::detect();
                for isa in [max, if max == Isa::Vnni { Isa::Avx2 } else { max }] {
                    let v = mat.mul_as(&pool, &x, isa);
                    if isa == Isa::Vnni && m <= 8 && matches!(prec, Prec::Q4 | Prec::Q8) {
                        for (row, want) in x.chunks_exact(k).zip(v.chunks_exact(n)) {
                            let one = mat.mul_as(&pool, row, isa);
                            assert!(
                                one.iter()
                                    .zip(want)
                                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                                "{prec:?} m={m} batch differs from serial"
                            );
                        }
                    }
                    for (&a, &b) in v.iter().zip(&gold) {
                        assert!((a - b).abs() < 2e-4, "{prec:?} {isa:?} {a} {b}")
                    }
                }
            }
        }
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn direct_delay_lines() {
        if !Isa::direct() {
            return;
        }
        let p = Pool::new(&[0, 2, 4, 6]);
        for (taps, ic, dil, n) in [(7, 96, 9, 96), (7, 32, 1, 16), (7, 64, 3, 192)] {
            let k = taps * ic;
            let seq = |a: usize| {
                (0..a)
                    .map(|i| (i as f32 * 0.4833).sin())
                    .collect::<Vec<_>>()
            };
            let w = seq(n * k);
            let mat = Mat::pack(&p, k, &w, seq(n), Prec::Q8);
            let history_len = (taps - 1) * ic * dil;
            let mut gold = seq(history_len);
            let mut history = gold.clone();
            for m in [1, 2, 96, 7, 99] {
                let x = seq(m * ic);
                let mut rows = Vec::new();
                gold.extend_from_slice(&x);
                for r in 0..m {
                    for d in 0..taps {
                        rows.extend_from_slice(&gold[(r + d * dil) * ic..][..ic])
                    }
                }
                gold.drain(..x.len());
                let want = mat.mul(&p, &rows);
                let out = mat.causal_q8(&p, &mut history, &x, ic, dil);
                assert_eq!(out, want);
                assert_eq!(history, gold);
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_prefill() {
        if Isa::detect() == Isa::Scalar || std::env::var_os("FUSE").is_none() {
            return;
        }
        let p = Pool::new(&[0, 2, 4, 6]);
        let seq = |a: usize| (0..a).map(|i| (i as f32 * 0.137).sin()).collect::<Vec<_>>();
        let d = 192;
        let f = 384;
        let up = Mat::pack(&p, d, &seq(d * f * 2), seq(f * 2), Prec::Q4);
        let down = Mat::pack(&p, f, &seq(d * f), seq(d), Prec::Q4);
        for m in [20, 32, 57, 346] {
            let x = seq(d * m);
            let u = up.mul_as(&p, &x, Isa::Avx2);
            let z = crate::simd::swiglu(&p, &u, f);
            let want = down.mul_as(&p, &z, Isa::Avx2);
            let actual = up.feedforward(&p, &x, &down).unwrap();
            assert_eq!(actual, want);
        }
    }
}
