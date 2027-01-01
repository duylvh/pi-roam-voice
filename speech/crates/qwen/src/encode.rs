//! One-time, fp32 reference conditioning from an ordinary PCM WAV.
//! Independent of the synthesis precision. Buffers are time-major.
use crate::{
    mat::{Mat, Prec},
    pool::Pool,
    weights::Weights,
};
use std::path::Path;
mod mimi;
mod speaker;
pub use mimi::codes;
pub(crate) use mimi::codes_with;
pub use speaker::speaker;
pub fn wav(path: &Path) -> Vec<f32> {
    let mut file = hound::WavReader::open(path).unwrap();
    let spec = file.spec();
    let ch = spec.channels as usize;
    let sr = spec.sample_rate as usize;
    assert!(ch > 0 && sr > 0);
    let pcm = match spec.sample_format {
        hound::SampleFormat::Float => file
            .samples::<f32>()
            .map(Result::unwrap)
            .collect::<Vec<_>>(),
        hound::SampleFormat::Int => {
            let scale = (1u64 << (spec.bits_per_sample - 1)) as f32;
            file.samples::<i32>()
                .map(|v| v.unwrap() as f32 / scale)
                .collect()
        }
    };
    let x = pcm
        .chunks_exact(ch)
        .map(|row| row.iter().sum::<f32>() / (ch as f32))
        .collect::<Vec<_>>();
    assert!(x.len() >= sr / 4, "need at least 250ms of audio");
    resample(x, sr)
}
pub(crate) fn resample(mut x: Vec<f32>, sr: usize) -> Vec<f32> {
    if sr != 24000 {
        // Bandlimited, zero-phase Hann-windowed sinc. Keep the original amplitude.
        let cutoff = 0.96 * (24000. / sr as f64).min(1.);
        let taps = (32. / cutoff).ceil() as isize;
        x = (0..(x.len() * 24000).div_ceil(sr))
            .map(|i| {
                let t = i as f64 * sr as f64 / 24000.;
                let center = t.floor() as isize;
                let mut y = 0.;
                let mut weight = 0.;
                for j in center - taps + 1..=center + taps {
                    let delta = (j as f64 - t) * std::f64::consts::PI;
                    let arg = delta * cutoff;
                    let a = if arg.abs() < 1e-10 {
                        1.
                    } else {
                        arg.sin() / arg
                    };
                    let w = a * (1. + (delta / (taps as f64)).cos());
                    weight += w;
                    if let Some(&v) = x.get(j as usize) {
                        y += w * v as f64
                    }
                }
                (y / weight) as f32
            })
            .collect();
    }
    x
}
fn reflect(i: isize, n: usize) -> usize {
    let a = i.rem_euclid((n * 2 - 2) as isize) as usize;
    a.min(2 * n - 2 - a)
}
enum Pad {
    Reflect,
    Causal,
    Replicate,
}
fn conv(
    p: &Pool,
    w: &Weights,
    key: &str,
    x: &[f32],
    stride: usize,
    dil: usize,
    pad: Pad,
) -> Vec<f32> {
    let name = format!("{key}.weight");
    let shape = w.shape(&name);
    let (ic, taps) = (shape[1], shape[2]);
    let k = ic * taps;
    let bias = format!("{key}.bias");
    let bias = if w.has(&bias) { w.f(&bias) } else { vec![] };
    let mat = Mat::pack(p, k, &w.f(&name), bias, Prec::F32);
    if taps == 1 && stride == 1 {
        return mat.mul(p, x);
    }
    assert_eq!(x.len() % ic, 0);
    let n = x.len() / ic;
    let width = 1 + (taps - 1) * dil;
    let left = match pad {
        Pad::Reflect => width / 2,
        _ => width - stride,
    };
    let mut col = vec![0.; n.div_ceil(stride) * k];
    p.chunks(&mut col, k, |start, buf| {
        for (i, row) in buf.chunks_exact_mut(k).enumerate() {
            for t in 0..taps {
                let at = ((start + i) * stride + t * dil) as isize - left as isize;
                let j = match pad {
                    Pad::Reflect => reflect(at, n),
                    Pad::Replicate => at.clamp(0, n as isize - 1) as usize,
                    Pad::Causal => {
                        if (at as usize) >= n {
                            continue;
                        } else {
                            at as usize
                        }
                    }
                };
                for (c, &v) in x[j * ic..][..ic].iter().enumerate() {
                    row[c * taps + t] = v
                }
            }
        }
    });
    mat.mul(p, &col)
}
