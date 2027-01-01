//! 12.5 Hz Mimi reference path, 1 semantic codebook + 15 acoustic RVQ stages.
use super::*;
use crate::{
    graph::{Cache, Stack},
    model::Frame,
};
fn elu(p: &Pool, x: &mut [f32]) {
    p.chunks(x, 32, |_, row| {
        for a in row {
            if *a < 0. {
                *a = a.exp_m1()
            }
        }
    })
}
fn encoder(p: &Pool, w: &Weights, x: &[f32]) -> Vec<f32> {
    let layer = |key: &str, x: &[f32], stride: usize| {
        conv(
            p,
            w,
            &format!("encoder.encoder.layers.{key}.conv"),
            x,
            stride,
            1,
            Pad::Causal,
        )
    };
    let mut x = layer("0", x, 1);
    for (i, stride) in [4, 5, 6, 8].into_iter().enumerate() {
        let id = i * 3 + 1;
        let mut h = x.clone();
        elu(p, &mut h);
        h = layer(&format!("{id}.block.1"), &h, 1);
        elu(p, &mut h);
        h = layer(&format!("{id}.block.3"), &h, 1);
        for (a, b) in x.iter_mut().zip(h) {
            *a += b
        }
        elu(p, &mut x);
        x = layer(&(id + 2).to_string(), &x, stride);
    }
    elu(p, &mut x);
    layer("14", &x, 1)
}
fn encode_rvq(p: &Pool, w: &Weights, x: &[f32], out: &mut [Frame], start: usize, len: usize) {
    let name = if start == 0 { "semantic" } else { "acoustic" };
    let root = format!("encoder.quantizer.{name}_residual_vector_quantizer");
    let mut residual = conv(p, w, &format!("{root}.input_proj"), x, 1, 1, Pad::Causal);
    for i in 0..len {
        let key = format!("{root}.layers.{i}.codebook");
        let counts = w.f(&format!("{key}.cluster_usage"));
        let mut embed = w.f(&format!("{key}.embed_sum"));
        let d = embed.len() / counts.len();
        let mut bias = Vec::with_capacity(counts.len());
        for (row, n) in embed.chunks_exact_mut(d).zip(counts) {
            for a in row.iter_mut() {
                *a /= n.max(1e-5)
            }
            bias.push(-0.5 * row.iter().map(|a| a * a).sum::<f32>());
        }
        let mat = Mat::pack(p, d, &embed, bias, Prec::F32);
        let dist = mat.mul(p, &residual);
        for ((record, row), scores) in out
            .iter_mut()
            .zip(residual.chunks_exact_mut(d))
            .zip(dist.chunks_exact(mat.n))
        {
            let id = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            record[start + i] = id;
            for (a, b) in row.iter_mut().zip(&embed[id * d..]) {
                *a -= b
            }
        }
    }
}
pub fn codes(p: &Pool, dir: &Path, audio: &[f32]) -> Vec<Frame> {
    let w = Weights::open(dir.join("model.safetensors"));
    let cfg: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    codes_with(p, &w, cfg, audio)
}
pub(crate) fn codes_with(
    p: &Pool,
    w: &Weights,
    mut cfg: serde_json::Value,
    audio: &[f32],
) -> Vec<Frame> {
    let cfg = &mut cfg["encoder_config"]; // HF SDPA uses create_causal_mask (no sliding window for offline Mimi).
    cfg["sliding_window"] = serde_json::Value::Null;
    let h = encoder(p, &w, audio);
    let stack = Stack::load(p, &w, "encoder.encoder_transformer", cfg, Prec::F32);
    let h = stack.forward(p, &mut Cache::default(), h);
    let down = conv(p, &w, "encoder.downsample.conv", &h, 2, 1, Pad::Replicate);
    let mut out = vec![[0; 16]; down.len() / 512];
    encode_rvq(p, &w, &down, &mut out, 0, 1);
    encode_rvq(p, &w, &down, &mut out, 1, 15);
    out
}
