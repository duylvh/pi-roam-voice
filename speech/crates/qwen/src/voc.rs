//! Qwen3-TTS 12 Hz speech decoder, causal at every stage. All activations are
//! time-major. No left-context overlap or chunk seams: save each FIR delay line.
use crate::{
    graph::{Cache, Stack, linear},
    mat::{Mat, Prec},
    model::Frame,
    pool::Pool,
    weights::Weights,
};
use serde_json::Value;
use std::{
    fs,
    io::{Read, Write},
    path::Path,
    time::{Duration, Instant},
};

#[derive(Default, Clone)]
pub struct State {
    kv: Cache,
    lines: Vec<Vec<f32>>,
    idx: usize,
}
impl State {
    fn delay(&mut self, len: usize) -> &mut [f32] {
        let i = self.idx;
        self.idx += 1;
        if self.lines.len() == i {
            self.lines.push(vec![0.; len]);
        }
        assert_eq!(self.lines[i].len(), len);
        &mut self.lines[i]
    }
    fn history(&mut self, x: &[f32], len: usize) -> Vec<f32> {
        let old = self.delay(len);
        let mut data = Vec::with_capacity(len + x.len());
        data.extend_from_slice(old);
        data.extend_from_slice(x);
        old.copy_from_slice(&data[x.len()..]);
        data
    }
    pub fn save(&self, mut file: impl Write) {
        self.kv.write(&mut file).unwrap();
        file.write_all(&(self.lines.len() as u64).to_le_bytes())
            .unwrap();
        for v in &self.lines {
            file.write_all(&(v.len() as u64).to_le_bytes()).unwrap();
            file.write_all(unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) })
                .unwrap()
        }
    }
}
struct Conv {
    mat: Mat,
    ic: usize,
    taps: usize,
    dil: usize,
}
impl Conv {
    fn load(p: &Pool, w: &Weights, key: &str, dil: usize, prec: Prec) -> Self {
        let name = format!("{key}.conv.weight");
        let shape = w.shape(&name);
        let (oc, ic, taps) = (shape[0], shape[1], shape[2]);
        if w.archive {
            return Self {
                mat: Mat::archived(w, &name, w.f(&format!("{key}.conv.bias"))),
                ic,
                taps,
                dil,
            };
        }
        let mut data = w.f(&name);
        if taps > 1 {
            for row in data.chunks_exact_mut(ic * taps) {
                let tmp = row.to_vec();
                for t in 0..taps {
                    for i in 0..ic {
                        row[t * ic + i] = tmp[i * taps + t];
                    }
                }
            }
        }
        let bias = w.f(&format!("{key}.conv.bias"));
        assert_eq!(oc, bias.len());
        let mat = Mat::pack(p, ic * taps, &data, bias, prec);
        Self { mat, ic, taps, dil }
    }
    fn run(&self, p: &Pool, state: &mut State, x: &[f32]) -> Vec<f32> {
        if self.taps == 1 {
            return self.mat.mul(p, x);
        }
        let k = self.ic * self.taps;
        let past = (self.taps - 1) * self.ic * self.dil;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.mat.prec == Prec::Q8
            && k % 32 == 0
            && crate::mat::Isa::direct()
            && (cfg!(target_arch = "aarch64") || p.library || std::env::var_os("DIRECT").is_some())
        {
            return self
                .mat
                .causal_q8(p, state.delay(past), x, self.ic, self.dil);
        }
        let history = state.history(x, past);
        let mut col = vec![0f32; x.len() * self.taps];
        let fill = |start: usize, out: &mut [f32]| {
            for (i, row) in out.chunks_exact_mut(k).enumerate() {
                let off = (start + i) * self.ic;
                if self.dil == 1 {
                    row.copy_from_slice(&history[off..][..k])
                } else {
                    for (t, z) in row.chunks_exact_mut(self.ic).enumerate() {
                        z.copy_from_slice(&history[off + t * self.dil * self.ic..][..self.ic])
                    }
                }
            }
        };
        if col.len() >= 65536 {
            p.chunks(&mut col, k, fill)
        } else {
            fill(0, &mut col)
        }
        self.mat.mul(p, &col)
    }
}
struct Up {
    mat: Mat,
    ic: usize,
    taps: usize,
}
impl Up {
    fn load(p: &Pool, w: &Weights, key: &str, rate: usize, prec: Prec) -> Self {
        let name = format!("{key}.conv.weight");
        let shape = w.shape(&name);
        let (ic, oc, k) = (shape[0], shape[1], shape[2]);
        let taps = k / rate;
        if w.archive {
            return Self {
                mat: Mat::archived(w, &name, w.f(&format!("{key}.conv.bias")).repeat(rate)),
                ic,
                taps,
            };
        }
        let src = w.f(&name);
        assert_eq!(k, taps * rate);
        let mut data = vec![0.; src.len()];
        let bias = w.f(&format!("{key}.conv.bias")).repeat(rate);
        // Polyphase decomposition. For each phase, output[n] sums kernel[r+t*stride] * x[n-t].
        for i in 0..ic {
            for o in 0..oc {
                for u in 0..k {
                    let row = (u % rate) * oc + o;
                    let col = (taps - 1 - u / rate) * ic + i;
                    data[row * taps * ic + col] = src[(i * oc + o) * k + u];
                }
            }
        }
        let mat = Mat::pack(p, ic * taps, &data, bias, prec);
        Self { mat, ic, taps }
    }
    fn run(&self, p: &Pool, state: &mut State, x: &[f32]) -> Vec<f32> {
        if self.taps == 1 {
            return self.mat.mul(p, x);
        }
        assert_eq!(self.taps, 2);
        let prev = state.delay(self.ic);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.mat.prec == Prec::Q8
            && self.mat.k % 32 == 0
            && crate::mat::Isa::direct()
            && (cfg!(target_arch = "aarch64") || p.library || std::env::var_os("DIRECT").is_some())
        {
            // Polyphase transpose convolution has the same two-row window as
            // a direct FIR. Quantize on the lanes instead of copying on lane 0.
            return self.mat.causal_q8(p, prev, x, self.ic, 1);
        }
        let mut data = Vec::with_capacity(x.len() * 2);
        for row in x.chunks_exact(self.ic) {
            data.extend_from_slice(prev);
            data.extend_from_slice(row);
            prev.copy_from_slice(row)
        }
        self.mat.mul(p, &data)
    }
}
fn gelu(x: f32) -> f32 {
    // A&S 7.1.26 (absolute error below 2e-7).
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * z.abs());
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = 1. - poly * (-z * z).exp();
    0.5 * x * (1. + erf.copysign(x))
}
struct Next {
    up: Up,
    dw: Vec<f32>,
    bias: Vec<f32>,
    nw: Vec<f32>,
    nb: Vec<f32>,
    first: Mat,
    second: Mat,
    gamma: Vec<f32>,
}
impl Next {
    fn load(p: &Pool, w: &Weights, key: &str, prec: Prec) -> Self {
        let up = Up::load(p, w, &format!("{key}.0"), 2, prec);
        let root = format!("{key}.1");
        let f = |k: &str| w.f(&format!("{root}.{k}"));
        Self {
            up,
            dw: f("dwconv.conv.weight"),
            bias: f("dwconv.conv.bias"),
            nw: f("norm.weight"),
            nb: f("norm.bias"),
            first: linear(p, w, &format!("{root}.pwconv1"), prec),
            second: linear(p, w, &format!("{root}.pwconv2"), prec),
            gamma: f("gamma"),
        }
    }
    fn run(&self, p: &Pool, state: &mut State, x: &[f32]) -> Vec<f32> {
        let mut y = self.up.run(p, state, x);
        let n = self.bias.len();
        let buffer = state.history(&y, 6 * n);
        let mut z = vec![0.; y.len()];
        for (i, row) in z.chunks_exact_mut(n).enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.bias[j];
                for t in 0..7 {
                    *v += self.dw[7 * j + t] * buffer[(i + t) * n + j];
                }
            }
            let mean = row.iter().sum::<f32>() / (n as f32);
            let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
            let scale = (var + 1e-6).sqrt().recip();
            for (j, v) in row.iter_mut().enumerate() {
                *v = (*v - mean) * scale * self.nw[j] + self.nb[j];
            }
        }
        let mut a = self.first.mul(p, &z);
        p.chunks(&mut a, 64, |_, out| {
            for v in out {
                *v = gelu(*v)
            }
        });
        let b = self.second.mul(p, &a);
        for (i, v) in y.iter_mut().enumerate() {
            *v += self.gamma[i % n] * b[i]
        }
        y
    }
}
struct Front {
    tables: Vec<Vec<f32>>,
    first: Mat,
    rest: Mat,
    pre: Conv,
    input: Mat,
    stack: Stack,
    output: Mat,
    ups: [Next; 2],
}
impl Front {
    fn load(p: &Pool, w: &Weights, cfg: &Value, prec: Prec) -> Self {
        let tables = (0..16)
            .map(|i| {
                let group = if i == 0 { "first" } else { "rest" };
                let layer = if i == 0 { 0 } else { i - 1 };
                let key = format!("decoder.quantizer.rvq_{group}.vq.layers.{layer}._codebook");
                let usage = w.f(&format!("{key}.cluster_usage"));
                let mut t = w.f(&format!("{key}.embedding_sum"));
                for (row, v) in t.chunks_exact_mut(256).zip(usage) {
                    for a in row {
                        *a /= v.max(1e-5)
                    }
                }
                t
            })
            .collect();
        let proj = |key: &str| {
            Mat::pack(
                p,
                256,
                &w.f(&format!("decoder.quantizer.rvq_{key}.output_proj.weight")),
                vec![],
                Prec::F32,
            )
        };
        Self {
            tables,
            first: proj("first"),
            rest: proj("rest"),
            pre: Conv::load(p, w, "decoder.pre_conv", 1, prec),
            input: linear(p, w, "decoder.pre_transformer.input_proj", prec),
            stack: Stack::load(p, w, "decoder.pre_transformer", cfg, prec),
            output: linear(p, w, "decoder.pre_transformer.output_proj", prec),
            ups: std::array::from_fn(|i| Next::load(p, w, &format!("decoder.upsample.{i}"), prec)),
        }
    }
    fn run(&self, p: &Pool, state: &mut State, codes: &[Frame]) -> Vec<f32> {
        let mut sem = vec![];
        let mut rest = vec![0.; codes.len() * 256];
        for (i, frame) in codes.iter().enumerate() {
            sem.extend_from_slice(&self.tables[0][frame[0] * 256..][..256]);
            for (j, &id) in frame.iter().enumerate().skip(1) {
                for (a, b) in rest[i * 256..][..256]
                    .iter_mut()
                    .zip(&self.tables[j][id * 256..])
                {
                    *a += b;
                }
            }
        }
        let mut x = self.first.mul(p, &sem);
        for (a, b) in x.iter_mut().zip(self.rest.mul(p, &rest)) {
            *a += b
        }
        let x = self.pre.run(p, state, &x);
        let x = self.input.mul(p, &x);
        let h = self.stack.forward(p, &mut state.kv, x);
        let mut y = self.output.mul(p, &h);
        for up in &self.ups {
            y = up.run(p, state, &y)
        }
        y
    }
}
struct Snake {
    alpha: Vec<f32>,
    inv: Vec<f32>,
}
impl Snake {
    fn load(w: &Weights, key: &str) -> Self {
        Self {
            alpha: w
                .f(&format!("{key}.alpha"))
                .into_iter()
                .map(f32::exp)
                .collect(),
            inv: w
                .f(&format!("{key}.beta"))
                .into_iter()
                .map(|b| (b.exp() + 1e-9).recip())
                .collect(),
        }
    }
    fn run(&self, p: &Pool, x: &mut [f32]) {
        let n = self.alpha.len();
        p.chunks(x, n, |_, buf| {
            for row in buf.chunks_exact_mut(n) {
                crate::simd::snake(row, &self.alpha, &self.inv);
            }
        })
    }
}
struct Res {
    a: Snake,
    b: Snake,
    f: Conv,
    g: Conv,
}
impl Res {
    fn load(p: &Pool, w: &Weights, key: &str, dil: usize, prec: Prec) -> Self {
        Self {
            a: Snake::load(w, &format!("{key}.act1")),
            b: Snake::load(w, &format!("{key}.act2")),
            f: Conv::load(p, w, &format!("{key}.conv1"), dil, prec),
            g: Conv::load(p, w, &format!("{key}.conv2"), 1, prec),
        }
    }
    fn run(&self, p: &Pool, state: &mut State, x: &mut [f32]) {
        let mut buf = Vec::<f32>::with_capacity(x.len());
        let n = self.a.alpha.len();
        p.chunks(&mut buf.spare_capacity_mut()[..x.len()], n, |start, dst| {
            // Each lane owns its piece of uninitialized storage. Copy all
            // values before taking a float slice and applying the activation.
            let dst = dst.write_copy_of_slice(&x[start * n..][..dst.len()]);
            for row in dst.chunks_exact_mut(n) {
                crate::simd::snake(row, &self.a.alpha, &self.a.inv)
            }
        });
        // Every lane initialized its own slice above.
        unsafe {
            buf.set_len(x.len());
        }
        let mut y = self.f.run(p, state, &buf);
        self.b.run(p, &mut y);
        let a = self.g.run(p, state, &y);
        p.chunks(x, n, |start, dst| {
            for (u, v) in dst.iter_mut().zip(&a[start * n..]) {
                *u += v
            }
        });
    }
}
struct Block {
    snake: Snake,
    up: Up,
    res: [Res; 3],
}
impl Block {
    fn load(p: &Pool, w: &Weights, i: usize, prec: Prec) -> Self {
        let key = format!("decoder.decoder.{}.block", i + 1);
        Self {
            snake: Snake::load(w, &format!("{key}.0")),
            up: Up::load(p, w, &format!("{key}.1"), [8, 5, 4, 3][i], prec),
            res: std::array::from_fn(|j| {
                Res::load(p, w, &format!("{key}.{}", j + 2), [1, 3, 9][j], prec)
            }),
        }
    }
    fn run(&self, p: &Pool, state: &mut State, mut x: Vec<f32>) -> Vec<f32> {
        self.snake.run(p, &mut x);
        let mut y = self.up.run(p, state, &x);
        for layer in &self.res {
            layer.run(p, state, &mut y)
        }
        y
    }
}
struct Tail {
    pre: Conv,
    blocks: [Block; 4],
    snake: Snake,
    post: Vec<f32>,
    bias: f32,
}
impl Tail {
    fn load(p: &Pool, w: &Weights, prec: Prec) -> Self {
        let src = w.f("decoder.decoder.6.conv.weight");
        let post = (0..7 * 96).map(|i| src[i % 96 * 7 + i / 96]).collect();
        let bias = w.f("decoder.decoder.6.conv.bias")[0];
        Self {
            pre: Conv::load(p, w, "decoder.decoder.0", 1, prec),
            blocks: std::array::from_fn(|i| Block::load(p, w, i, prec)),
            snake: Snake::load(w, "decoder.decoder.5"),
            post,
            bias,
        }
    }
    fn run(&self, p: &Pool, state: &mut State, x: &[f32]) -> Vec<f32> {
        let mut y = self.pre.run(p, state, x);
        for layer in &self.blocks {
            y = layer.run(p, state, y)
        }
        self.snake.run(p, &mut y);
        // Only the first six output rows straddle the delay line. Don't
        // copy the entire 1920 × 96 activation matrix on the caller thread.
        let past = state.delay(6 * 96);
        let mut history = [0.; 12 * 96];
        let keep = y.len().min(past.len());
        history[..6 * 96].copy_from_slice(past);
        history[6 * 96..][..keep].copy_from_slice(&y[..keep]);
        past.copy_within(keep.., 0);
        past[6 * 96 - keep..].copy_from_slice(&y[y.len() - keep..]);
        let mut out = vec![0.; y.len() / 96];
        p.chunks(&mut out, 1, |start, dst| {
            for (i, s) in dst.iter_mut().enumerate() {
                let pos = (start + i) * 96;
                let row = if pos < 6 * 96 {
                    &history[pos..][..7 * 96]
                } else {
                    &y[pos - 6 * 96..][..7 * 96]
                };
                let mut sum = [0.; 8];
                for (u, v) in row.chunks_exact(8).zip(self.post.chunks_exact(8)) {
                    for j in 0..8 {
                        sum[j] += u[j] * v[j]
                    }
                }
                *s = (self.bias + sum.iter().sum::<f32>()).clamp(-1., 1.)
            }
        });
        out
    }
}
pub struct Voc {
    front: Front,
    tail: Box<Tail>,
}
impl Voc {
    pub(crate) fn archived(p: &Pool, w: &Weights, cfg: &Value) -> Self {
        Self {
            front: Front::load(p, w, &cfg["decoder_config"], Prec::Q8),
            tail: Box::new(Tail::load(p, w, Prec::Q8)),
        }
    }
    pub fn load(p: &Pool, dir: &Path, prec: Prec) -> Self {
        let cfg: Value =
            serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
        let w = Weights::open(dir.join("model.safetensors"));
        Self {
            front: Front::load(p, &w, &cfg["decoder_config"], prec),
            tail: Box::new(Tail::load(p, &w, prec)),
        }
    }
    pub(crate) fn checked_state(&self, mut f: impl Read, count: usize) -> std::io::Result<State> {
        use std::io::{ErrorKind::InvalidData, Result};
        let kv = self.front.stack.read_cache(&mut f)?;
        if kv.pos != count {
            return Err(InvalidData.into());
        }
        fn size(f: &mut impl Read) -> Result<usize> {
            let mut b = [0; 8];
            f.read_exact(&mut b)?;
            usize::try_from(u64::from_le_bytes(b)).map_err(|_| InvalidData.into())
        }
        let n = size(&mut f)?;
        let mut expected = vec![];
        if count > 0 {
            let conv = |c: &Conv| (c.taps - 1) * c.ic * c.dil;
            expected.push(conv(&self.front.pre));
            for up in &self.front.ups {
                if up.up.taps == 2 {
                    expected.push(up.up.ic)
                }
                expected.push(6 * up.bias.len());
            }
            expected.push(conv(&self.tail.pre));
            for block in &self.tail.blocks {
                if block.up.taps == 2 {
                    expected.push(block.up.ic)
                }
                for r in &block.res {
                    if r.f.taps > 1 {
                        expected.push(conv(&r.f))
                    }
                    if r.g.taps > 1 {
                        expected.push(conv(&r.g))
                    }
                }
            }
            expected.push(6 * 96);
        }
        if n != expected.len() {
            return Err(InvalidData.into());
        }
        let mut lines = vec![];
        for len in expected {
            if size(&mut f)? != len {
                return Err(InvalidData.into());
            }
            let mut line = vec![0f32; len];
            f.read_exact(unsafe {
                std::slice::from_raw_parts_mut(line.as_mut_ptr().cast(), len * 4)
            })?;
            lines.push(line)
        }
        Ok(State { kv, lines, idx: 0 })
    }
    pub fn read(&self, mut f: impl Read) -> State {
        let kv = self.front.stack.read_cache(&mut f).unwrap();
        let read = |f: &mut dyn Read| {
            let mut b = [0; 8];
            f.read_exact(&mut b).unwrap();
            u64::from_le_bytes(b) as usize
        };
        let n = read(&mut f);
        assert!(n < 128);
        let mut lines = vec![];
        for _ in 0..n {
            let len = read(&mut f);
            assert!(len < 1 << 20);
            let mut line = vec![0f32; len];
            f.read_exact(unsafe {
                std::slice::from_raw_parts_mut(line.as_mut_ptr().cast(), len * 4)
            })
            .unwrap();
            lines.push(line)
        }
        State { kv, lines, idx: 0 }
    }
    pub fn prepare(&self, p: &Pool, codes: &[Frame], file: &Path) -> State {
        if file.is_file() {
            return self.read(fs::File::open(file).unwrap());
        }
        let mut s = State::default();
        for frames in codes.chunks(4) {
            self.decode(p, &mut s, frames);
        }
        let tmp = file.with_extension(format!("tmp{}", std::process::id()));
        s.save(fs::File::create(&tmp).unwrap());
        fs::rename(tmp, file).unwrap();
        s
    }
    pub fn finish(&self, _state: &mut State) -> Vec<f32> {
        vec![]
    }
    pub fn front(&self, p: &Pool, state: &mut State, codes: &[Frame]) -> Vec<f32> {
        state.idx = 0;
        self.front.run(p, state, codes)
    }
    pub fn decode(&self, p: &Pool, state: &mut State, codes: &[Frame]) -> (Vec<f32>, Duration) {
        let t = Instant::now();
        let x = self.front(p, state, codes);
        let front = t.elapsed();
        let y = self.tail.run(p, state, &x);
        (y, front)
    }
}

/// Apply the same time-major or polyphase permutation as the normal loader.
pub(crate) fn pack_conv(p: &Pool, w: &Weights, key: &str, rate: usize) -> Mat {
    let key = key.trim_end_matches(".conv.weight");
    if rate == 0 {
        Conv::load(p, w, key, 1, Prec::Q8).mat
    } else {
        Up::load(p, w, key, rate, Prec::Q8).mat
    }
}
