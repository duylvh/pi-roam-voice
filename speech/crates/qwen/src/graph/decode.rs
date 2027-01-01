//! One to four Qwen3 CP rows. Each work unit owns one KV head, both of its query
//! heads, one eighth of each projection and one eighth of the MLP. Only
//! use this layout if the KV heads partition evenly over the available lanes.
#![allow(unsafe_op_in_unsafe_fn)]
use super::*;
use crate::mat::{Isa, decode::Q};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn normalize(row: &mut [f32], w: &[f32], eps: f32) {
    assert!(row.len() == w.len() && row.len() % 8 == 0);
    // graph::dot uses eight independent, unfused multiply/add chains.
    let mut acc = _mm256_setzero_ps();
    for r in row.chunks_exact(8) {
        let x = _mm256_loadu_ps(r.as_ptr());
        acc = _mm256_add_ps(acc, _mm256_mul_ps(x, x));
    }
    let mut a = [0.; 8];
    _mm256_storeu_ps(a.as_mut_ptr(), acc);
    let scale = _mm256_set1_ps(
        (eps + a.iter().sum::<f32>() / row.len() as f32)
            .sqrt()
            .recip(),
    );
    for (r, w) in row.chunks_exact_mut(8).zip(w.chunks_exact(8)) {
        let x = _mm256_mul_ps(_mm256_loadu_ps(r.as_ptr()), scale);
        _mm256_storeu_ps(
            r.as_mut_ptr(),
            _mm256_mul_ps(x, _mm256_loadu_ps(w.as_ptr())),
        );
    }
}

impl Layer {
    fn standard(&self) -> bool {
        self.qkv.for_decode(1024, 4096)
            && self.o.for_decode(2048, 1024)
            && self.up_gate.for_decode(1024, 6144)
            && self.down.for_decode(3072, 1024)
            && self.attn_scale.is_empty()
            && self.mlp_scale.is_empty()
            && self.pre_bias.is_empty()
            && self.post_bias.is_empty()
            && self.q.len() == 128
            && self.k.len() == 128
            && self.pre.len() == 1024
            && self.post.len() == 1024
    }
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn head<const R: usize>(
        &self,
        id: usize,
        eps: f32,
        x: &[[Q; R]],
        cache: &mut [Option<&mut Head>; R],
        rope: &[f32],
        stride: usize,
        out: &mut [[Q; R]; 4],
    ) {
        let mut q = [[0.; 256]; R];
        let mut k = [[0.; 128]; R];
        let mut v = [[0.; 128]; R];
        self.qkv.part(x, id * 256, &mut q);
        self.qkv.part(x, 2048 + id * 128, &mut k);
        self.qkv.part(x, 3072 + id * 128, &mut v);
        for i in 0..R {
            let mut result = [0.; 256];
            self.pair(
                eps,
                &mut q[i],
                &mut k[i],
                &v[i],
                cache[i / stride].as_mut().unwrap(),
                &rope[i * 128..][..128],
                &mut result,
            );
            let mut packed = [Q::ZERO; 4];
            Q::pack(&result, &mut packed);
            for (dst, q) in out.iter_mut().zip(packed) {
                dst[i] = q;
            }
        }
    }
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn pair(
        &self,
        eps: f32,
        q: &mut [f32],
        k: &mut [f32],
        v: &[f32],
        cache: &mut Head,
        rope: &[f32],
        result: &mut [f32],
    ) {
        normalize(k, &self.k, eps);
        rotate(k, rope);
        cache.k.extend_from_slice(k);
        cache.v.extend_from_slice(v);

        let mut scores = [0.; 16];
        for (q, row) in q.chunks_exact_mut(128).zip(result.chunks_exact_mut(128)) {
            normalize(q, &self.q, eps);
            rotate(q, rope);
            crate::simd::attention(
                q,
                &cache.k,
                &cache.v,
                &mut scores[..cache.k.len() / 128],
                row,
            );
        }
    }
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn feed<const R: usize>(&self, id: usize, x: &[[Q; R]], out: &mut [[Q; R]; 6]) {
        let mut up = [[0.; 384]; R];
        let mut gate = [[0.; 384]; R];
        self.up_gate.part(x, id * 384, &mut up);
        self.up_gate.part(x, 3072 + id * 384, &mut gate);
        for j in 0..R {
            for (i, dst) in out.iter_mut().enumerate() {
                let mut row = [0.; 64];
                crate::simd::gated64(&up[j][i * 64..][..64], &gate[j][i * 64..][..64], &mut row);
                Q::pack(&row, std::slice::from_mut(&mut dst[j]));
            }
        }
    }
}
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn prepare<const R: usize>(x: &[f32], w: &[f32], eps: f32) -> [[Q; R]; 16] {
    let mut result = [[Q::ZERO; R]; 16];
    for (j, a) in x.chunks_exact(1024).enumerate() {
        let mut tmp = [0.; 1024];
        tmp.copy_from_slice(a);
        normalize(&mut tmp, w, eps);
        let mut row = [Q::ZERO; 16];
        Q::pack(&tmp, &mut row);
        for (dst, q) in result.iter_mut().zip(row) {
            dst[j] = q;
        }
    }
    result
}
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn residual<const R: usize>(p: &Pool, m: &Mat, row: &[[Q; R]], x: &mut [f32]) {
    let mut iter = x.chunks_exact_mut(1024);
    let mut ranges = [(); R].map(|_| iter.next().unwrap().chunks_exact_mut(128));
    let mut blocks: [_; 8] = std::array::from_fn(|_| ranges.each_mut().map(|r| r.next().unwrap()));
    p.chunks(&mut blocks, 1, |start, rows| {
        for (i, ys) in rows.iter_mut().enumerate() {
            let mut buf = [[0.; 128]; R];
            m.part(row, (start + i) * 128, &mut buf);
            for (y, r) in ys.iter_mut().zip(buf) {
                for (x, v) in y.iter_mut().zip(r) {
                    *x += v;
                }
            }
        }
    });
}
impl Stack {
    pub(super) fn cp_fast(
        &self,
        p: &Pool,
        items: &mut [(&mut Cache, usize)],
        x: &mut [f32],
    ) -> bool {
        if self.dim != 1024
            || self.d != 128
            || self.kv != 8
            || self.heads != 16
            || self.kv % p.n() != 0
            || Isa::detect() != Isa::Vnni
            || self.window < 16
            || self.norm.len() != 1024
            || !self.layers.iter().all(Layer::standard)
        {
            return false;
        }
        let rows = x.len() / 1024;
        if !(1..=4).contains(&rows) || x.len() != rows * 1024 || items.is_empty() {
            return false;
        }
        let stride = items[0].1;
        if !(1..=2).contains(&stride)
            || items.len() * stride != rows
            || !items
                .iter()
                .all(|(c, n)| *n == stride && c.pos <= 16 - stride)
        {
            return false;
        }
        // Each stream has either its two input tokens or one continuation.
        // In the former case two successive rows update the same KV entries
        // in causal order; different streams still have independent positions.
        let mut rope = Vec::with_capacity(rows * 128);
        for (c, n) in items.iter_mut() {
            if c.layers.is_empty() {
                c.layers = vec![vec![Head::default(); 8]; self.layers.len()];
            }
            if c.layers.len() != self.layers.len() || !c.layers.iter().all(|l| l.len() == 8) {
                return false;
            }
            rope.extend(self.rotary(c.pos, *n));
        }
        // The checks above cover the ISA, Q4 matrix extents, KV layout,
        // score capacity (16) and row count for every inner projection.
        unsafe {
            match rows {
                1 => self.parallel::<1>(p, items, stride, &rope, x),
                2 => self.parallel::<2>(p, items, stride, &rope, x),
                3 => self.parallel::<3>(p, items, stride, &rope, x),
                4 => self.parallel::<4>(p, items, stride, &rope, x),
                _ => unreachable!(),
            }
            for row in x.chunks_exact_mut(1024) {
                normalize(row, &self.norm, self.eps);
            }
        }
        for (c, n) in items.iter_mut() {
            c.pos += *n;
        }
        true
    }
    #[target_feature(enable = "avx2,fma,avxvnni")]
    unsafe fn parallel<const R: usize>(
        &self,
        p: &Pool,
        items: &mut [(&mut Cache, usize)],
        stride: usize,
        rope: &[f32],
        x: &mut [f32],
    ) {
        for (k, l) in self.layers.iter().enumerate() {
            let mut work: [_; 8] =
                std::array::from_fn(|_| ([(); R].map(|_| None), [[Q::ZERO; R]; 4]));
            for (j, (c, _)) in items.iter_mut().enumerate() {
                for (head, (heads, _)) in c.layers[k].iter_mut().zip(&mut work) {
                    heads[j] = Some(head);
                }
            }
            let z = prepare::<R>(x, &l.pre, self.eps);
            p.chunks(&mut work, 1, |start, rows| {
                for (i, (heads, out)) in rows.iter_mut().enumerate() {
                    l.head(start + i, self.eps, &z, heads, rope, stride, out);
                }
            });
            let a = work.map(|(_, out)| out);
            residual(p, &l.o, a.as_flattened(), x);
            let z = prepare::<R>(x, &l.post, self.eps);
            let mut b = [[[Q::ZERO; R]; 6]; 8];
            p.chunks(&mut b, 1, |start, rows| {
                for (i, out) in rows.iter_mut().enumerate() {
                    l.feed(start + i, &z, out);
                }
            });
            residual(p, &l.down, b.as_flattened(), x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_rows_preserve_each_stream_and_position() {
        if Isa::detect() != Isa::Vnni {
            return;
        }
        let pool = Pool::for_engine(&[0, 2]).unwrap();
        let data = |n: usize| {
            (0..n)
                .map(|i| {
                    let x = (i as u32).wrapping_mul(2654435761);
                    ((x ^ (x >> 13)) as i32 as f32) * 1e-11
                })
                .collect::<Vec<_>>()
        };
        let q4 = |k, n| Mat::pack(&pool, k, &data(k * n), vec![], Prec::Q4);
        let stack = Stack {
            layers: vec![Layer {
                pre: vec![1.; 1024],
                post: vec![1.; 1024],
                pre_bias: vec![],
                post_bias: vec![],
                q: vec![1.; 128],
                k: vec![1.; 128],
                attn_scale: vec![],
                mlp_scale: vec![],
                qkv: q4(1024, 4096),
                o: q4(2048, 1024),
                up_gate: q4(1024, 6144),
                down: q4(3072, 1024),
            }],
            norm: vec![1.; 1024],
            eps: 1e-6,
            rope: data(64),
            window: 16,
            dim: 1024,
            heads: 16,
            kv: 8,
            d: 128,
        };
        let mut caches = [(); 4].map(|_| Cache::default());
        // Two pairs of input rows, then add a job each time. This gives
        // different RoPE positions in the same projection at widths 2–4.
        for (jobs, stride) in [(2, 2), (1, 1), (2, 1), (3, 1), (4, 1)] {
            let mut reference = caches.clone();
            let mut x = data(jobs * stride * 1024);
            let expected = stack.run_many(
                &pool,
                &mut reference[..jobs]
                    .iter_mut()
                    .map(|c| (c, stride))
                    .collect::<Vec<_>>(),
                x.clone(),
                false,
                &|| false,
            );
            assert!(
                stack.cp_fast(
                    &pool,
                    &mut caches[..jobs]
                        .iter_mut()
                        .map(|c| (c, stride))
                        .collect::<Vec<_>>(),
                    &mut x
                )
            );
            assert!(
                x.iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{jobs} x {stride}"
            );
            for (got, want) in caches.iter().zip(reference) {
                let mut a = vec![];
                let mut b = vec![];
                got.write(&mut a).unwrap();
                want.write(&mut b).unwrap();
                assert!(a == b, "KV differs for {jobs} x {stride}");
            }
        }
    }
}
