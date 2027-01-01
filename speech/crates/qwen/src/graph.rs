//! Qwen's three transformers share a causal pre-norm GQA/SwiGLU decoder.
use crate::{
    mat::{Mat, Prec},
    pool::Pool,
    weights::Weights,
};
#[cfg(target_arch = "x86_64")]
mod decode;
use serde_json::Value;
use std::io::{self, Read, Write};

pub(crate) fn linear(p: &Pool, w: &Weights, key: &str, prec: Prec) -> Mat {
    Mat::from_weights(
        p,
        w,
        &[format!("{key}.weight")],
        Some(&format!("{key}.bias")),
        prec,
    )
}
fn fuse(p: &Pool, w: &Weights, root: &str, keys: &[&str], prec: Prec) -> Mat {
    let keys = keys
        .iter()
        .map(|suffix| format!("{root}.{suffix}.weight"))
        .collect::<Vec<_>>();
    Mat::from_weights(p, w, &keys, None, prec)
}

pub fn num(v: &Value, key: &str) -> usize {
    v[key].as_u64().unwrap_or_else(|| panic!("missing {key}")) as usize
}
struct Layer {
    pre: Vec<f32>,
    post: Vec<f32>,
    pre_bias: Vec<f32>,
    post_bias: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    attn_scale: Vec<f32>,
    mlp_scale: Vec<f32>,
    qkv: Mat,
    o: Mat,
    up_gate: Mat,
    down: Mat,
}
pub struct Stack {
    layers: Vec<Layer>,
    norm: Vec<f32>,
    eps: f32,
    rope: Vec<f32>,
    window: usize,
    pub dim: usize,
    heads: usize,
    kv: usize,
    d: usize,
}
#[derive(Default, Clone)]
struct Head {
    k: Vec<f32>,
    v: Vec<f32>,
}
#[derive(Default, Clone)]
pub struct Cache {
    layers: Vec<Vec<Head>>,
    pub pos: usize,
}
impl Cache {
    /// Only call after a successful forward starting at this exact prefix.
    /// Retain the voice rows and capacity, never any generated token's state.
    pub(crate) fn rewind(&mut self, prefix: &Cache) {
        debug_assert_eq!(self.layers.len(), prefix.layers.len());
        for (h, orig) in self
            .layers
            .iter_mut()
            .flatten()
            .zip(prefix.layers.iter().flatten())
        {
            debug_assert!(h.k.len() >= orig.k.len() && h.v.len() >= orig.v.len());
            h.k.truncate(orig.k.len());
            h.v.truncate(orig.v.len());
        }
        self.pos = prefix.pos;
    }
    pub fn clear(&mut self) {
        for l in self.layers.iter_mut().flatten() {
            l.k.clear();
            l.v.clear()
        }
        self.pos = 0;
    }
    pub fn write(&self, mut file: impl Write) -> io::Result<()> {
        file.write_all(&(self.pos as u64).to_le_bytes())?;
        for l in self.layers.iter().flatten() {
            for kv in [&l.k, &l.v] {
                let bytes = unsafe { std::slice::from_raw_parts(kv.as_ptr().cast(), kv.len() * 4) };
                file.write_all(bytes)?
            }
        }
        Ok(())
    }
}
pub(crate) fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut a = [0f32; 8];
    for (x, y) in x.chunks_exact(8).zip(y.chunks_exact(8)) {
        for i in 0..8 {
            a[i] += x[i] * y[i]
        }
    }
    a.iter().sum()
}
pub(crate) fn rms(x: &mut [f32], w: &[f32], eps: f32) {
    let scale = (eps + dot(x, x) / x.len() as f32).sqrt().recip();
    for (a, b) in x.iter_mut().zip(w) {
        *a = (*a * scale) * b
    }
}
fn norm(p: &Pool, x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    let f = |_: usize, buf: &mut [f32]| {
        for row in buf.chunks_exact_mut(w.len()) {
            rms(row, w, eps)
        }
    };
    if x.len() > 10000 {
        p.chunks(&mut out, w.len(), f)
    } else {
        f(0, &mut out)
    }
    out
}
fn add(p: &Pool, y: &mut [f32], x: &[f32], scale: &[f32]) {
    let f = |off: usize, buf: &mut [f32]| {
        if scale.is_empty() {
            for (a, b) in buf.iter_mut().zip(&x[off * 64..]) {
                *a += b
            }
        } else {
            for (i, row) in buf.chunks_exact_mut(scale.len()).enumerate() {
                for ((a, b), c) in row.iter_mut().zip(&x[(off + i) * scale.len()..]).zip(scale) {
                    *a += b * c
                }
            }
        }
    };
    if x.len() > 20000 {
        p.chunks(y, if scale.is_empty() { 64 } else { scale.len() }, f)
    } else {
        f(0, y)
    }
}
fn rotate(x: &mut [f32], rope: &[f32]) {
    let n = x.len() / 2;
    let (a, b) = x.split_at_mut(n);
    let (c, s) = rope.split_at(n);
    for i in 0..n {
        let u = a[i];
        let v = b[i];
        a[i] = u * c[i] - v * s[i];
        b[i] = v * c[i] + u * s[i];
    }
}
pub(crate) fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
impl Stack {
    pub(crate) fn depth(&self) -> usize {
        self.layers.len()
    }
    pub(crate) fn drop_last_for_bench(&mut self) {
        self.layers.pop();
    }
    pub fn load(p: &Pool, w: &Weights, prefix: &str, cfg: &Value, prec: Prec) -> Self {
        let d = num(cfg, "head_dim");
        let heads = num(cfg, "num_attention_heads");
        let kv = num(cfg, "num_key_value_heads");
        let dim = num(cfg, "hidden_size");
        assert!(d % 8 == 0 && heads % kv == 0);
        let mimi = cfg["rms_norm_eps"].is_null();
        let eps = cfg[if mimi { "norm_eps" } else { "rms_norm_eps" }]
            .as_f64()
            .unwrap() as f32;
        let base = cfg["rope_theta"].as_f64().unwrap() as f32;
        let window = cfg["sliding_window"].as_u64().unwrap_or(usize::MAX as u64) as usize;
        let mut layers = vec![];
        for i in 0..num(cfg, "num_hidden_layers") {
            let root = format!("{prefix}.layers.{i}");
            let tensor = |key: &str| w.f(&format!("{root}.{key}"));
            let optional = |key: &str| {
                if w.has(&format!("{root}.{key}")) {
                    tensor(key)
                } else {
                    vec![]
                }
            };
            layers.push(Layer {
                pre_bias: optional("input_layernorm.bias"),
                post_bias: optional("post_attention_layernorm.bias"),
                pre: tensor("input_layernorm.weight"),
                post: tensor("post_attention_layernorm.weight"),
                q: optional("self_attn.q_norm.weight"),
                k: optional("self_attn.k_norm.weight"),
                attn_scale: optional("self_attn_layer_scale.scale"),
                mlp_scale: optional("mlp_layer_scale.scale"),
                qkv: fuse(
                    p,
                    w,
                    &root,
                    &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                    prec,
                ),
                o: linear(p, w, &format!("{root}.self_attn.o_proj"), prec),
                up_gate: if mimi {
                    linear(p, w, &format!("{root}.mlp.fc1"), prec)
                } else {
                    fuse(p, w, &root, &["mlp.up_proj", "mlp.gate_proj"], prec)
                },
                down: if mimi {
                    linear(p, w, &format!("{root}.mlp.fc2"), prec)
                } else {
                    linear(p, w, &format!("{root}.mlp.down_proj"), prec)
                },
            });
        }
        let norm = if mimi {
            vec![]
        } else {
            w.f(&format!("{prefix}.norm.weight"))
        };
        let rope = (0..d / 2)
            .map(|i| base.powf(-(2. * i as f32) / d as f32))
            .collect();
        Self {
            layers,
            norm,
            eps,
            rope,
            window,
            dim,
            heads,
            kv,
            d,
        }
    }
    pub fn read_cache(&self, mut file: impl Read) -> io::Result<Cache> {
        let mut num = [0; 8];
        file.read_exact(&mut num)?;
        let pos = u64::from_le_bytes(num) as usize;
        if pos > 4096 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let mut layers = vec![vec![Head::default(); self.kv]; self.layers.len()];
        for l in layers.iter_mut().flatten() {
            for kv in [&mut l.k, &mut l.v] {
                kv.resize(pos * self.d, 0.);
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(kv.as_mut_ptr().cast(), kv.len() * 4) };
                file.read_exact(bytes)?
            }
        }
        Ok(Cache { layers, pos })
    }
    fn rotary(&self, start: usize, count: usize) -> Vec<f32> {
        let mut out = vec![0.; count * self.d];
        for (i, cs) in out.chunks_exact_mut(self.d).enumerate() {
            for (j, freq) in self.rope.iter().enumerate() {
                let (s, c) = (freq * ((start + i) as f32)).sin_cos();
                cs[j] = c;
                cs[j + self.d / 2] = s
            }
        }
        out
    }
    fn attend(
        &self,
        p: &Pool,
        l: &Layer,
        cache: &mut [Head],
        pos: usize,
        rope: &[f32],
        qkv: &mut [f32],
        last: bool,
    ) -> Vec<f32> {
        let d = self.d;
        let kv = self.kv * d;
        let q = self.heads * d;
        let pitch = q + 2 * kv;
        let count = qkv.len() / pitch;
        assert_eq!(cache.len(), self.kv);
        let prepare = |start: usize, rows: &mut [f32]| {
            for (i, row) in rows.chunks_exact_mut(pitch).enumerate() {
                let cs = &rope[(start + i) * d..][..d];
                for (h, head) in row[..q + kv].chunks_exact_mut(d).enumerate() {
                    let w = if h < self.heads { &l.q } else { &l.k };
                    if !w.is_empty() {
                        rms(head, w, self.eps)
                    }
                    rotate(head, cs);
                }
            }
        };
        if count >= 8 {
            p.chunks(qkv, pitch, prepare)
        } else {
            prepare(0, qkv)
        }
        let start_query = if last { count - 1 } else { 0 };
        let mut output = vec![0f32; (count - start_query) * q];
        let output_ptr = output.as_mut_ptr() as usize;
        let group = self.heads / self.kv;
        // Split long prefill by query ranges instead of capping parallelism
        // at the eight KV heads. Decode keeps the original one-fork path.
        #[cfg(target_arch = "aarch64")]
        if count >= 64 && !last {
            p.chunks(cache, 1, |start, heads| {
                for (offset, cache) in heads.iter_mut().enumerate() {
                    let j = q + (start + offset) * d;
                    assert_eq!(cache.k.len(), pos * d);
                    cache.k.reserve((count + 128) * d);
                    cache.v.reserve((count + 128) * d);
                    for row in qkv.chunks_exact(pitch) {
                        cache.k.extend_from_slice(&row[j..][..d]);
                        cache.v.extend_from_slice(&row[j + kv..][..d]);
                    }
                }
            });
            let next = std::sync::atomic::AtomicUsize::new(0);
            let chunks = count.div_ceil(16);
            p.run(|_| {
                let mut scores = vec![0.; (pos + count).min(self.window)];
                loop {
                    let job = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if job >= chunks * self.heads {
                        break;
                    }
                    let h = job / chunks;
                    let head = &cache[h / group];
                    let end = count - 16 * (job % chunks);
                    for r in end.saturating_sub(16)..end {
                        let stop = pos + r + 1;
                        let begin = stop.saturating_sub(self.window);
                        // Each (query head, 16-row chunk) belongs to one worker.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                (output_ptr as *mut f32).add(r * q + h * d),
                                d,
                            )
                        };
                        crate::simd::attention(
                            &qkv[r * pitch + h * d..][..d],
                            &head.k[begin * d..stop * d],
                            &head.v[begin * d..stop * d],
                            &mut scores[..stop - begin],
                            out,
                        );
                    }
                }
            });
            return output;
        }
        #[cfg(target_arch = "x86_64")]
        let paired = d == 128
            && count >= 20
            && self.window >= pos + count
            && crate::simd::fast()
            && (p.library || std::env::var_os("PAIRED").is_some());
        let eval = |start: usize, heads: &mut [Head]| {
            #[cfg(target_arch = "x86_64")]
            let mut second = if paired {
                vec![0.; pos + count]
            } else {
                vec![]
            };
            let mut scores = vec![0f32; (pos + count).min(self.window)];
            for (offset, cache) in heads.iter_mut().enumerate() {
                let head = start + offset;
                assert_eq!(cache.k.len(), pos * d);
                let grow = if count >= 32 { count + 128 } else { count };
                cache.k.reserve(grow * d);
                cache.v.reserve(grow * d);
                for row in qkv.chunks_exact(pitch) {
                    let j = q + head * d;
                    cache.k.extend_from_slice(&row[j..][..d]);
                    cache.v.extend_from_slice(&row[j + kv..][..d]);
                }
                #[allow(unused_mut)]
                let mut row = start_query;
                #[cfg(target_arch = "x86_64")]
                if paired {
                    while row + 1 < count {
                        let end = pos + row + 1;
                        for h in head * group..(head + 1) * group {
                            let (a, b) = (
                                &qkv[row * pitch + h * d..][..d],
                                &qkv[(row + 1) * pitch + h * d..][..d],
                            );
                            let out = output_ptr as *mut f32;
                            // Both rows are exclusive to this KV-head lane; the
                            // ranges cover distinct rows and cannot overlap.
                            unsafe {
                                crate::simd::pair(
                                    a,
                                    b,
                                    &cache.k[..(end + 1) * d],
                                    &cache.v[..(end + 1) * d],
                                    &mut scores[..end],
                                    &mut second[..end + 1],
                                    std::slice::from_raw_parts_mut(out.add(row * q + h * d), d),
                                    std::slice::from_raw_parts_mut(
                                        out.add((row + 1) * q + h * d),
                                        d,
                                    ),
                                )
                            }
                        }
                        row += 2;
                    }
                }
                for row in row..count {
                    let end = pos + row + 1;
                    let begin = end.saturating_sub(self.window);
                    for h in head * group..(head + 1) * group {
                        let x = &qkv[row * pitch + h * d..][..d];
                        // The pool shards by KV head, so each worker writes an exclusive set of query columns.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                (output_ptr as *mut f32).add((row - start_query) * q + h * d),
                                d,
                            )
                        };
                        crate::simd::attention(
                            x,
                            &cache.k[begin * d..end * d],
                            &cache.v[begin * d..end * d],
                            &mut scores[..end - begin],
                            out,
                        );
                    }
                }
            }
        };
        if (pos + count) * count >= 16 {
            p.chunks(cache, 1, eval)
        } else {
            eval(0, cache)
        }
        output
    }
    pub fn forward(&self, p: &Pool, c: &mut Cache, x: Vec<f32>) -> Vec<f32> {
        let count = x.len() / self.dim;
        self.many(p, &mut [(c, count)], x)
    }
    /// A ragged batch: projections share rows, but RoPE, attention and KV never
    /// cross sequence boundaries. `items` and `x` are in the same order.
    pub(crate) fn many(
        &self,
        p: &Pool,
        items: &mut [(&mut Cache, usize)],
        x: Vec<f32>,
    ) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        let mut x = x;
        #[cfg(target_arch = "x86_64")]
        if self.cp_fast(p, items, &mut x) {
            return x;
        }
        self.run_many(p, items, x, false, &|| false)
    }
    pub(crate) fn run_many(
        &self,
        p: &Pool,
        items: &mut [(&mut Cache, usize)],
        mut x: Vec<f32>,
        last_only: bool,
        stop: &dyn Fn() -> bool,
    ) -> Vec<f32> {
        let m: usize = items.iter().map(|(_, n)| *n).sum();
        assert_eq!(m * self.dim, x.len());
        assert!(m > 0);
        let mut rope = Vec::with_capacity(m * self.d);
        for (c, n) in items.iter_mut() {
            rope.extend(self.rotary(c.pos, *n));
            if c.layers.is_empty() {
                c.layers = vec![vec![Head::default(); self.kv]; self.layers.len()]
            }
        }

        let trace = !p.library && m >= 8 && std::env::var_os("PROFILE").is_some();
        let mut times = [0f64; 9];
        let mut timer = std::time::Instant::now();
        let mut mark = |idx: usize| {
            if trace {
                times[idx] += timer.elapsed().as_secs_f64() * 1000.;
                timer = std::time::Instant::now();
            }
        };
        for (i, l) in self.layers.iter().enumerate() {
            if stop() {
                return Vec::new();
            }
            let trial = if m >= 64 && i + 1 < self.layers.len() {
                p.trial_layer(m, i)
            } else {
                None
            };
            let a = prenorm(p, &x, &l.pre, &l.pre_bias, self.eps);
            mark(0);
            let mut qkv = l.qkv.mul(p, &a);
            mark(1);
            let pitch = (self.heads + 2 * self.kv) * self.d;
            // The final layer needs K and V for every position but only
            // the last query contributes to the next frame's logits. No
            // earlier output of this layer is used in the KV cache.
            let last = last_only && items.len() == 1 && i + 1 == self.layers.len();
            let att = if items.len() == 1 {
                let cache = &mut items[0].0;
                self.attend(p, l, &mut cache.layers[i], cache.pos, &rope, &mut qkv, last)
            } else {
                let mut y = Vec::with_capacity(m * self.heads * self.d);
                let mut pos = 0;
                for (c, n) in items.iter_mut() {
                    let end = pos + *n;
                    y.extend(self.attend(
                        p,
                        l,
                        &mut c.layers[i],
                        c.pos,
                        &rope[pos * self.d..end * self.d],
                        &mut qkv[pos * pitch..end * pitch],
                        false,
                    ));
                    pos = end;
                }
                y
            };
            if last {
                x.copy_within((m - 1) * self.dim.., 0);
                x.truncate(self.dim)
            }
            mark(2);
            let y = l.o.mul(p, &att);
            mark(3);
            add(p, &mut x, &y, &l.attn_scale);
            mark(4);
            if stop() {
                return Vec::new();
            }
            let a = prenorm(p, &x, &l.post, &l.post_bias, self.eps);
            mark(5);
            #[cfg(target_arch = "x86_64")]
            if l.post_bias.is_empty()
                && let Some(y) = l.up_gate.feedforward(p, &a, &l.down)
            {
                mark(6);
                add(p, &mut x, &y, &l.mlp_scale);
                if let Some(trial) = trial {
                    trial.finish();
                }
                continue;
            }
            let u = l.up_gate.mul(p, &a);
            let ff = u.len() / (x.len() / self.dim) / 2;
            mark(6);
            let gated = if l.post_bias.is_empty() {
                crate::simd::swiglu(p, &u, ff)
            } else {
                gelu(p, u)
            };
            mark(7);
            let y = l.down.mul(p, &gated);
            mark(8);
            add(p, &mut x, &y, &l.mlp_scale);
            if let Some(trial) = trial {
                trial.finish();
            }
        }
        if trace {
            eprintln!(
                "{m} tokens 2x norm, qkv, att, o, add, up, gate, down (ms) {:.2?}",
                times
            )
        }
        for (c, n) in items {
            c.pos += *n;
        }
        if self.norm.is_empty() {
            x
        } else {
            norm(p, &x, &self.norm, self.eps)
        }
    }
}

fn prenorm(p: &Pool, x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    if b.is_empty() {
        return norm(p, x, w, eps);
    }
    let d = w.len();
    let mut y = vec![0.; x.len()];
    p.chunks(&mut y, d, |start, buf| {
        for (i, row) in buf.chunks_exact_mut(d).enumerate() {
            let src = &x[(start + i) * d..][..d];
            let avg = src.iter().sum::<f32>() / (d as f32);
            let var = src.iter().map(|&v| (v - avg) * (v - avg)).sum::<f32>() / (d as f32);
            let scale = (var + eps).sqrt().recip();
            for j in 0..d {
                row[j] = (src[j] - avg) * scale * w[j] + b[j]
            }
        }
    });
    y
}
fn gelu(p: &Pool, mut x: Vec<f32>) -> Vec<f32> {
    p.chunks(&mut x, 64, |_, buf| {
        for a in buf {
            *a *= 0.5 * (1. + libm::erff(*a * std::f32::consts::FRAC_1_SQRT_2))
        }
    });
    x
}
