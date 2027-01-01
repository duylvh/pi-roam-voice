//! ECAPA-TDNN, including the 24kHz Slaney-normalized mel front end.
use super::*;
use rustfft::{FftPlanner, num_complex::Complex32};
fn mel(x: &[f32]) -> Vec<f32> {
    const N: usize = 1024;
    const H: usize = 256;
    const M: usize = 128;
    let mut fft = FftPlanner::<f32>::new();
    let plan = fft.plan_fft_forward(N);
    let hann = (0..N)
        .map(|i| 0.5 - 0.5 * (i as f32 * std::f32::consts::TAU / N as f32).cos())
        .collect::<Vec<_>>();
    let slope = 6.4f64.ln() / 27.;
    let hi = 15. + 12f64.ln() / slope;
    let hz = (0..M + 2)
        .map(|i| {
            let v = hi * i as f64 / (M + 1) as f64;
            if v < 15. {
                v * (1000. / 15.)
            } else {
                1000. * ((v - 15.) * slope).exp()
            }
        })
        .collect::<Vec<_>>();
    let filters = hz
        .windows(3)
        .map(|h| {
            let (a, b, c) = (h[0], h[1], h[2]);
            (0..=N / 2)
                .filter_map(|i| {
                    let f = i as f64 * 24000. / N as f64;
                    let d = ((f - a) / (b - a)).min((c - f) / (c - b));
                    (d > 0.).then_some((i, (2. * d / (c - a)) as f32))
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut spec = vec![Complex32::default(); N];
    let mut mag = [0f32; N / 2 + 1];
    let mut out = Vec::with_capacity(x.len() / H * M);
    for t in 0..x.len() / H {
        for (i, v) in spec.iter_mut().enumerate() {
            *v = Complex32::new(
                hann[i] * x[reflect((t * H + i) as isize - 384, x.len())],
                0.,
            )
        }
        plan.process(&mut spec);
        for (v, z) in mag.iter_mut().zip(&spec) {
            *v = (z.norm_sqr() + 1e-9).sqrt()
        }
        for h in &filters {
            let m = h.iter().map(|&(i, w)| mag[i] * w).sum::<f32>();
            out.push(m.max(1e-5).ln())
        }
    }
    out
}
fn stats(x: &[f32], c: usize, weight: Option<&[f32]>) -> Vec<f32> {
    let n = x.len() / c;
    let mut s = vec![0f64; 2 * c];
    let (mean, var) = s.split_at_mut(c);
    for i in 0..x.len() {
        mean[i % c] += x[i] as f64 * weight.map_or(1. / n as f64, |w| w[i] as f64)
    }
    for i in 0..x.len() {
        let a = x[i] as f64 - mean[i % c];
        var[i % c] += a * a * weight.map_or(1. / n as f64, |w| w[i] as f64)
    }
    for v in var {
        *v = v.max(1e-12).sqrt()
    }
    s.into_iter().map(|v| v as f32).collect()
}
pub fn speaker(p: &Pool, w: &Weights, audio: &[f32]) -> Vec<f32> {
    let apply = |key: &str, x: &[f32], dil: usize, relu: bool| {
        let key = format!("speaker_encoder.{key}");
        let mut out = conv(p, w, &key, x, 1, dil, Pad::Reflect);
        if relu {
            for a in &mut out {
                *a = a.max(0.)
            }
        }
        out
    };
    let mut x = apply("blocks.0.conv", &mel(audio), 1, true);
    let frames = x.len() / 512;
    let mut concat = vec![0f32; frames * 1536];
    for layer in 1..=3 {
        let block = |name: &str, input: &[f32], d: usize, r: bool| {
            apply(&format!("blocks.{layer}.{name}"), input, d, r)
        };
        let mut h = block("tdnn1.conv", &x, 1, true);
        let mut part = vec![0.; frames * 64];
        for i in 1..8 {
            for (row, v) in h.chunks_exact(512).zip(part.chunks_exact_mut(64)) {
                for j in 0..64 {
                    v[j] += row[i * 64 + j]
                }
            }
            part = block(
                &format!("res2net_block.blocks.{}.conv", i - 1),
                &part,
                layer + 1,
                true,
            );
            for (row, v) in h.chunks_exact_mut(512).zip(part.chunks_exact(64)) {
                row[i * 64..][..64].copy_from_slice(v)
            }
        }
        let h = block("tdnn2.conv", &h, 1, true);
        let avg = stats(&h, 512, None);
        let se = block("se_block.conv1", &avg[..512], 1, true);
        let se = block("se_block.conv2", &se, 1, false);
        let se = se
            .iter()
            .map(|a| 1. / (1. + (-a).exp()))
            .collect::<Vec<_>>();
        for (i, v) in x.iter_mut().enumerate() {
            *v += h[i] * se[i % 512]
        }
        for (dst, src) in concat.chunks_exact_mut(1536).zip(x.chunks_exact(512)) {
            dst[(layer - 1) * 512..][..512].copy_from_slice(src)
        }
    }
    let h = apply("mfa.conv", &concat, 1, true);
    let pooled = stats(&h, 1536, None);
    let mut combined = Vec::with_capacity(frames * 4608);
    for a in h.chunks_exact(1536) {
        combined.extend_from_slice(a);
        combined.extend_from_slice(&pooled)
    }
    let mut z = apply("asp.tdnn.conv", &combined, 1, true);
    for v in &mut z {
        *v = v.tanh()
    }
    let mut att = apply("asp.conv", &z, 1, false);
    let mut hi = [f32::NEG_INFINITY; 1536];
    let mut sum = [0.; 1536];
    for row in att.chunks_exact(1536) {
        for i in 0..1536 {
            hi[i] = hi[i].max(row[i])
        }
    }
    for row in att.chunks_exact_mut(1536) {
        for i in 0..1536 {
            row[i] = (row[i] - hi[i]).exp();
            sum[i] += row[i]
        }
    }
    for row in att.chunks_exact_mut(1536) {
        for i in 0..1536 {
            row[i] /= sum[i]
        }
    }
    apply("fc", &stats(&h, 1536, Some(&att)), 1, false)
}
