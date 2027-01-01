//! DuplexTurn Nano (v2.1): whether somebody who has fallen silent has finished. An encoder of Whisper's kind over 40 ms
//! at a time: four layers that look back 6 s, then two over the last 6 s as a whole, and a head that says: finished,
//! goes on, hesitates.
//!
//! The first four need every 40 ms once, the other two only where somebody asks: `finished` does both when it is called,
//! so that nothing is computed while a person speaks.

use crate::matrix::{After, Aligned, Blocks, Bytes, Linear};
use crate::nn::{gelu, no_extra, softmax, LayerNorm, Memory};
use crate::onnx::{with_file, Model};
use crate::pool::pool;
use anyhow::{ensure, Result};
use std::path::Path;
use std::sync::Mutex;

/// Below the model folder.
const FILE: &str = "duplexturn/duplexturn_nano_v21_eou_int8.onnx";
const MELS: usize = 80;
const HOP: usize = 160;
const WINDOW: usize = 400;
const BINS: usize = WINDOW / 2 + 1;
const WIDTH: usize = 512;
const HEADS: usize = 8;
/// What it takes at a time: 40 ms, 4 frames of features, 2 tokens, 1 slot.
const STEP: usize = 4 * HOP;
/// Frames whose loudest is what a frame's features are measured against.
const LOUDEST: usize = 600;
/// Tokens before a step that its layers look back on.
const BACK: usize = 300;
/// Slots, two in a pair, that the last two layers see.
const SLOTS: usize = 150;
/// Steps computed in one go.
const MOST: usize = 128;

struct Layer { norm: LayerNorm, query: Blocks, key: Blocks, value: Blocks, out: Blocks, slopes: Vec<f32>, wide_norm: LayerNorm, widen: Blocks, narrow: Blocks }

pub struct Nano {
    /// The spectrum's real and imaginary parts, the window in them.
    spectrum: Linear,
    filters: Vec<(usize, Vec<f32>)>,
    first: Linear,
    second: Linear,
    causal: Vec<Layer>,
    tokens: Vec<f32>,
    slot_norm: LayerNorm,
    slot: [Blocks; 2],
    pair: Vec<f32>,
    places: Vec<f32>,
    whole: Vec<Layer>,
    norm: LayerNorm,
    pool: [Blocks; 2],
    head: Blocks,
    head_norm: LayerNorm,
    classes: Blocks,
    one: Mutex<()>,
}

/// What `Nano` keeps of an utterance it has heard a part of.
#[derive(Default)]
pub struct Heard {
    /// Samples taken so far, whole steps.
    taken: usize,
    /// The loudest of each of the last frames.
    loudest: Vec<f32>,
    /// The features of the last two frames, and what the first convolution made of the last.
    features: Vec<f32>,
    before: Vec<f32>,
    /// Each causal layer's keys and values of the last tokens.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// The last slots.
    slots: Vec<f32>,
}

impl Heard {
    /// Drops from `samples` what is not needed any more; how much that was. The next call takes the rest, with more.
    pub fn trim(&mut self, samples: &mut Vec<f32>) -> usize {
        let old = self.taken.saturating_sub(WINDOW);
        samples.drain(..old);
        self.taken -= old;
        old
    }
}

fn blocks(model: &Model, node: &str, inputs: usize, bias: Option<Vec<f32>>) -> Result<Blocks> {
    let weights = model.dequantized(node)?;
    let outputs = weights.len() / inputs;
    ensure!(weights.len() == inputs * outputs && bias.as_ref().is_none_or(|b| b.len() == outputs), "{node}: another shape");
    Ok(Blocks::round(inputs, outputs, &|i, o| weights[i * outputs + o], bias.as_deref()))
}

fn norm(model: &Model, name: &str) -> Result<LayerNorm> {
    Ok(LayerNorm { weight: model.floats(&format!("{name}.weight"))?, bias: model.floats(&format!("{name}.bias"))?, epsilon: 1e-5 })
}

/// A convolution over 3 rows, as a product of the three side by side.
fn convolution(model: &Model, name: &str, inputs: usize) -> Result<Linear> {
    let weights = model.dequantized(&format!("/{name}/Conv_quant"))?;
    ensure!(weights.len() == WIDTH * inputs * 3, "{name}: another shape");
    Ok(Linear::new(3 * inputs, WIDTH, |i, o| weights[(o * inputs + i % inputs) * 3 + i / inputs], Some(&model.floats(&format!("m.{name}.bias"))?)))
}

fn apply(product: &Blocks, rows: usize, x: &[f32], after: After) -> Aligned<f32> {
    let mut y = Aligned::any(rows * product.outputs);
    product.apply(rows, &Bytes::new(rows, product.inputs, x), &mut y, after);
    y
}

/// Whisper's mel filters: Slaney's, to 8 kHz.
fn filters() -> Vec<(usize, Vec<f32>)> {
    let mel = |hz: f64| if hz < 1000.0 { hz * 3.0 / 200.0 } else { 15.0 + 27.0 * (hz / 1000.0).ln() / 6.4f64.ln() };
    let hz = |mel: f64| if mel < 15.0 { 200.0 / 3.0 * mel } else { 1000.0 * ((mel - 15.0) * 6.4f64.ln() / 27.0).exp() };
    let step = mel(8000.0) / (MELS + 1) as f64;
    (0..MELS).map(|m| {
        let (left, middle, right) = (hz(m as f64 * step), hz((m + 1) as f64 * step), hz((m + 2) as f64 * step));
        let bins: Vec<(usize, f32)> = (0..BINS).map(|i| (i, 40.0 * i as f64)).filter(|(_, f)| *f > left && *f < right)
            .map(|(i, f)| (i, (((f - left) / (middle - left)).min((right - f) / (right - middle)) * 2.0 / (right - left)) as f32)).collect();
        (bins.first().map_or(0, |b| b.0), bins.iter().map(|b| b.1).collect())
    }).collect()
}

impl Layer {
    fn load(model: &Model, name: &str, causal: bool) -> Result<Layer> {
        let part = |part: &str, inputs: usize, bias: bool| {
            let bias = bias.then(|| model.floats(&format!("m.{name}.{part}.bias"))).transpose()?;
            blocks(model, &format!("/{name}/{part}/MatMul_quant"), inputs, bias)
        };
        let slopes = if causal { model.floats(&format!("m.{name}.log_slopes"))?.iter().map(|x| x.exp().ln_1p()).collect() } else { vec![0.0; HEADS] };
        ensure!(slopes.len() == HEADS, "{name}: other heads");
        Ok(Layer {
            norm: norm(model, &format!("m.{name}.self_attn_layer_norm"))?,
            query: part("q_proj", WIDTH, true)?, key: part("k_proj", WIDTH, false)?, value: part("v_proj", WIDTH, true)?, out: part("out_proj", WIDTH, true)?,
            slopes,
            wide_norm: norm(model, &format!("m.{name}.final_layer_norm"))?,
            widen: part("fc1", WIDTH, true)?, narrow: part("fc2", 4 * WIDTH, true)?,
        })
    }

    fn normed(norm: &LayerNorm, x: &[f32]) -> Aligned<f32> {
        let mut out = Aligned::of(x);
        out.chunks_exact_mut(WIDTH).for_each(|row| norm.row(row));
        out
    }

    /// `x`: rows of WIDTH, in place. With `past`, the keys and values before them, rows see those and, two by two, not
    /// what comes after; without, each sees all.
    fn apply(&self, x: &mut [f32], past: Option<(&mut Vec<f32>, &mut Vec<f32>)>) {
        let rows = x.len() / WIDTH;
        let scale = 1.0 / ((WIDTH / HEADS) as f32).sqrt();
        let normed = Bytes::new(rows, WIDTH, &Self::normed(&self.norm, x));
        let make = |product: &Blocks| { let mut y = Aligned::any(rows * WIDTH); product.apply(rows, &normed, &mut y, After::Store); y };
        let (queries, keys, values) = (make(&self.query), make(&self.key), make(&self.value));
        let mut seen = Aligned::any(rows * WIDTH);
        if let Some((all_keys, all_values)) = past {
            all_keys.extend_from_slice(&keys);
            all_values.extend_from_slice(&values);
            let length = all_keys.len() / WIDTH;
            let before = length - rows;
            Memory::new(length, HEADS, all_keys, all_values).attend(rows, &queries, scale, &|head, row, scores: &mut [f32]| {
                let (at, step) = (before + row, (before + row) / 2 * 2);
                let slope = self.slopes[head] / scale;
                let near = step.saturating_sub(BACK)..step + 2;
                for (key, score) in near.clone().zip(&mut scores[near.clone()]) { *score -= slope * at.abs_diff(key) as f32; }
                // Out of sight, but no further: weights too small for a normal number make every product with them slow.
                let hidden = scores[near.clone()].iter().fold(f32::MIN, |a, b| a.max(*b)) - 60.0 / scale;
                scores[..near.start].fill(hidden);
                scores[near.end..].fill(hidden);
            }, &no_extra, &mut seen);
            for all in [all_keys, all_values] { all.drain(..(length.saturating_sub(BACK)) * WIDTH); }
        } else {
            Memory::new(rows, HEADS, &keys, &values).attend(rows, &queries, scale, &crate::nn::no_bias, &no_extra, &mut seen);
        }
        self.out.apply(rows, &Bytes::new(rows, WIDTH, &seen), x, After::Onto(1.0));
        let wide = apply(&self.widen, rows, &Self::normed(&self.wide_norm, x), After::Map(&gelu));
        self.narrow.apply(rows, &Bytes::new(rows, 4 * WIDTH, &wide), x, After::Onto(1.0));
    }
}

impl Nano {
    pub fn load(dir: &Path) -> Result<Nano> {
        let _session = pool().session();
        with_file(&dir.join(FILE), |model| {
            let layers = |name: &str, count: usize, causal: bool| (0..count).map(|i| Layer::load(model, &format!("{name}.{i}"), causal)).collect::<Result<Vec<_>>>();
            let bias = |name: &str| model.floats(name).map(Some);
            let turn = std::f64::consts::TAU / WINDOW as f64;
            let nano = Nano {
                spectrum: Linear::new(WINDOW, 2 * BINS, |i, o| {
                    let hann = 0.5 - 0.5 * (turn * i as f64).cos();
                    let (sin, cos) = (turn * (i * (o % BINS) % WINDOW) as f64).sin_cos();
                    (hann * if o < BINS { cos } else { sin }) as f32
                }, None),
                filters: filters(),
                first: convolution(model, "conv1", MELS)?,
                second: convolution(model, "conv2", WIDTH)?,
                causal: layers("causal_blocks", 4, true)?,
                tokens: model.read_by("/Mul_9", 1)?.floats()?,
                slot_norm: norm(model, "m.slot_norm")?,
                slot: [blocks(model, "/slot_mlp/slot_mlp.0/MatMul_quant", WIDTH, bias("m.slot_mlp.0.bias")?)?,
                       blocks(model, "/slot_mlp/slot_mlp.2/MatMul_quant", WIDTH, bias("m.slot_mlp.2.bias")?)?],
                pair: model.read_by("/Mul_10", 1)?.floats()?,
                places: model.floats("m.bidi_pos")?,
                whole: layers("bidi_blocks", 2, false)?,
                norm: norm(model, "m.layer_norm")?,
                pool: [blocks(model, "/eou_pool/net/net.0/MatMul_quant", WIDTH, bias("m.eou_pool.net.0.bias")?)?,
                       blocks(model, "/eou_pool/net/net.2/MatMul_quant", WIDTH / 2, bias("m.eou_pool.net.2.bias")?)?],
                head: blocks(model, "/eou_head/eou_head.0/Gemm_MatMul_quant", WIDTH, bias("m.eou_head.0.bias")?)?,
                head_norm: norm(model, "m.eou_head.1")?,
                classes: blocks(model, "/eou_head/eou_head.4/Gemm_MatMul_quant", WIDTH / 2, bias("m.eou_head.4.bias")?)?,
                one: Mutex::new(()),
            };
            ensure!(nano.tokens.len() == 2 && nano.pair.len() == 2 && nano.places.len() == SLOTS / 2 * WIDTH && nano.classes.outputs == 3, "another model");
            Ok(nano)
        })
    }

    /// The features of the frames of `steps` more steps, each measured against the loudest of the 6 s before it.
    fn features(&self, heard: &mut Heard, samples: &[f32], steps: usize) -> Vec<f32> {
        let frames = 4 * steps;
        let mut windows = Aligned::zeroed(frames * WINDOW);
        for (frame, window) in windows.chunks_exact_mut(WINDOW).enumerate() {
            let end = heard.taken + (frame + 1) * HOP;
            let start = end.saturating_sub(WINDOW);
            window[WINDOW - (end - start)..].copy_from_slice(&samples[start..end]);
        }
        let mut parts = Aligned::any(frames * 2 * BINS);
        self.spectrum.apply(frames, &windows, &mut parts, After::Store);
        let mut out = vec![0f32; frames * MELS];
        for (parts, line) in parts.chunks_exact(2 * BINS).zip(out.chunks_exact_mut(MELS)) {
            let (real, imaginary) = parts.split_at(BINS);
            for (y, (first, weights)) in line.iter_mut().zip(&self.filters) {
                let power: f32 = weights.iter().enumerate().map(|(i, w)| w * (real[first + i].powi(2) + imaginary[first + i].powi(2))).sum();
                *y = power.max(1e-10).log10();
            }
            if heard.loudest.len() == LOUDEST { heard.loudest.remove(0); }
            heard.loudest.push(line.iter().fold(f32::MIN, |a, b| a.max(*b)));
            let floor = heard.loudest.iter().fold(-2f32, |a, b| a.max(*b)) - 8.0;
            line.iter_mut().for_each(|y| *y = (y.max(floor) + 4.0) / 4.0);
        }
        out
    }

    /// Rows of three rows side by side: `rows` of them, every `stride`.
    fn threes(x: &[f32], width: usize, rows: usize, stride: usize) -> Aligned<f32> {
        let mut out = Aligned::any(rows * 3 * width);
        for (row, line) in out.chunks_exact_mut(3 * width).enumerate() { line.copy_from_slice(&x[row * stride * width..][..3 * width]); }
        out
    }

    /// Takes `steps` more steps through the layers that look back.
    fn hear(&self, heard: &mut Heard, samples: &[f32], steps: usize) {
        if heard.keys.is_empty() {
            (heard.features, heard.before) = (vec![0.0; 2 * MELS], vec![0.0; WIDTH]);
            (heard.keys, heard.values) = (vec![vec![]; self.causal.len()], vec![vec![]; self.causal.len()]);
        }
        let mut features = std::mem::take(&mut heard.features);
        features.extend(self.features(heard, samples, steps));
        let (frames, tokens) = (4 * steps, 2 * steps);
        let mut narrow = Aligned::any((1 + frames) * WIDTH);
        narrow[..WIDTH].copy_from_slice(&heard.before);
        self.first.apply(frames, &Self::threes(&features, MELS, frames, 1), &mut narrow[WIDTH..], After::Map(&gelu));
        heard.features = features[frames * MELS..].to_vec();
        heard.before = narrow[frames * WIDTH..].to_vec();
        let mut x = Aligned::any(tokens * WIDTH);
        self.second.apply(tokens, &Self::threes(&narrow, WIDTH, tokens, 2), &mut x, After::Map(&gelu));
        for (layer, past) in self.causal.iter().zip(heard.keys.iter_mut().zip(&mut heard.values)) { layer.apply(&mut x, Some(past)); }
        let mut slots = Aligned::any(steps * WIDTH);
        for (slot, two) in slots.chunks_exact_mut(WIDTH).zip(x.chunks_exact(2 * WIDTH)) { self.mix(&self.tokens, two, slot); }
        let mut normed = Aligned::of(&slots);
        normed.chunks_exact_mut(WIDTH).for_each(|row| self.slot_norm.row(row));
        let wide = apply(&self.slot[0], steps, &normed, After::Map(&gelu));
        self.slot[1].apply(steps, &Bytes::new(steps, WIDTH, &wide), &mut slots, After::Onto(1.0));
        heard.slots.extend_from_slice(&slots);
        let over = heard.slots.len().saturating_sub(SLOTS * WIDTH);
        heard.slots.drain(..over);
        heard.taken += steps * STEP;
    }

    fn mix(&self, by: &[f32], two: &[f32], out: &mut [f32]) {
        for (i, y) in out.iter_mut().enumerate() { *y = by[0] * two[i] + by[1] * two[WIDTH + i]; }
    }

    /// Finished, goes on, hesitates: how likely each is after the slots heard.
    fn judge(&self, heard: &Heard) -> [f32; 3] {
        let slots = heard.slots.len() / WIDTH;
        let rows = slots.div_ceil(2);
        let mut x = Aligned::any(rows * WIDTH);
        let first = SLOTS / 2 - rows; // the pairs before are of nobody's speech
        for (row, line) in x.chunks_exact_mut(WIDTH).enumerate() {
            let mut two = vec![0f32; 2 * WIDTH];
            for (k, slot) in two.chunks_exact_mut(WIDTH).enumerate() {
                if let Some(at) = (2 * row + k + slots).checked_sub(2 * rows) { slot.copy_from_slice(&heard.slots[at * WIDTH..][..WIDTH]); }
            }
            self.mix(&self.pair, &two, line);
            line.iter_mut().zip(&self.places[(first + row) * WIDTH..]).for_each(|(y, p)| *y += p);
        }
        for layer in &self.whole { layer.apply(&mut x, None); }
        x.chunks_exact_mut(WIDTH).for_each(|row| self.norm.row(row));
        let looks = apply(&self.pool[0], rows, &x, After::Map(&|x| x.iter_mut().for_each(|x| *x = x.tanh())));
        let mut weights = apply(&self.pool[1], rows, &looks, After::Store).to_vec();
        softmax(&mut weights);
        let mut all = vec![0f32; WIDTH];
        for (row, by) in x.chunks_exact(WIDTH).zip(&weights) { all.iter_mut().zip(row).for_each(|(y, x)| *y += by * x); }
        let mut made = apply(&self.head, 1, &all, After::Store);
        self.head_norm.row(&mut made);
        gelu(&mut made);
        let mut classes = apply(&self.classes, 1, &made, After::Store).to_vec();
        softmax(&mut classes);
        [classes[0], classes[1], classes[2]]
    }

    /// `judge` with all whole steps of `samples` heard.
    pub fn after(&self, heard: &mut Heard, samples: &[f32]) -> [f32; 3] {
        let _one = self.one.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _session = pool().session();
        loop {
            match samples.len().saturating_sub(heard.taken) / STEP {
                0 => break,
                steps => self.hear(heard, samples, steps.min(MOST)),
            }
        }
        if heard.slots.is_empty() { return [0.0, 1.0, 0.0]; }
        self.judge(heard)
    }
}

impl crate::Ends for Nano {
    fn finished(&self, heard: &mut Heard, samples: &[f32]) -> f32 { self.after(heard, samples)[0] }
}

#[cfg(test)]
mod reference {
    use super::*;

    /// A voice-like sound that rises and falls, then silence: the same in `tests/turn.py`.
    fn sound() -> Vec<f32> {
        (0..5 * 16_000).map(|n| {
            let t = n as f64 / 16_000.0;
            let voiced = if t < 3.6 { (std::f64::consts::TAU * 1.7 * t).sin().max(0.0) } else { 0.0 };
            let pitch = std::f64::consts::TAU * (130.0 * t + 6.0 * (std::f64::consts::TAU * 0.8 * t).sin());
            ((1..12).map(|k| (k as f64 * pitch).sin() / k as f64).sum::<f64>() * 0.1 * voiced) as f32
        }).collect()
    }

    /// Against the maker's file in ONNX Runtime (`tests/turn.py`), after 2, 3, 4 and 5 s; however the sound arrives.
    #[test]
    #[ignore = "needs PI_SPEECH_MODELS"]
    fn hears_what_onnx_runtime_hears() {
        needs!("PI_SPEECH_MODELS");
        let nano = Nano::load(Path::new(&std::env::var("PI_SPEECH_MODELS").unwrap())).unwrap();
        let (sound, mut heard) = (sound(), Heard::default());
        for (seconds, expected) in EXPECTED {
            let samples = &sound[..seconds * 16_000];
            let bit_by_bit = nano.after(&mut heard, samples);
            let at_once = nano.after(&mut Heard::default(), samples);
            println!("{seconds} s: {bit_by_bit:.3?}, {at_once:.3?}, expected {expected:.3?}");
            for i in 0..3 {
                assert!((bit_by_bit[i] - expected[i]).abs() < 0.04 && (at_once[i] - expected[i]).abs() < 0.04);
            }
        }
    }

    const EXPECTED: [(usize, [f32; 3]); 4] = [(2, [0.0503, 0.8875, 0.0622]), (3, [0.0425, 0.8076, 0.1499]), (4, [0.1457, 0.7389, 0.1154]), (5, [0.2462, 0.6132, 0.1406]),];
}
