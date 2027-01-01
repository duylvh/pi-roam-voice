//! Parakeet TDT 0.6B v3: 16 kHz speech to text. NVIDIA's model in the 8-bit GGUF of transcribe.cpp, and what NeMo does
//! with it: log-mel features, a FastConformer encoder of 24 layers, greedy search with a transducer that also predicts
//! how many frames to skip.

use crate::features::{Features, MELS};
use crate::gguf::{with_file, Kind, Model, BLOCK};
use crate::matrix::{After, Aligned, Blocks, Bytes, Linear};
use crate::nn::{glu, largest, lstm, no_extra, silu, softmax, Depthwise, LayerNorm, Memory, Packed};
use crate::pool::{pool, Out};
use anyhow::{ensure, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Mutex;

/// Below the model folder.
const FILE: &str = "parakeet/parakeet-tdt-0.6b-v3-Q8_0.gguf";
const WIDTH: usize = 1024;
const HEADS: usize = 8;
const HEAD: usize = WIDTH / HEADS;
const LAYERS: usize = 24;
const STATE: usize = 640;
/// More tokens than this at one frame are a loop.
const TOKENS_PER_FRAME: usize = 10;

/// A product: weights named `name`.weight, by output. Those of 8 bits stay as they are, others are rounded the same way.
fn product(model: &Model, name: &str, bias: bool) -> Result<Blocks> { product_ordered(model, name, bias.then(|| model.floats(&format!("{name}.bias"))).transpose()?, &|o| o) }

/// `from(output)`: which of the file's outputs that is.
fn product_ordered(model: &Model, name: &str, bias: Option<Vec<f32>>, from: &(dyn Fn(usize) -> usize + Sync)) -> Result<Blocks> {
    let weight = model.tensor(&if name.contains(".W") { name.to_string() } else { format!("{name}.weight") })?;
    // [inputs, outputs], or a convolution of width 1.
    let shape: Vec<usize> = weight.shape.iter().copied().filter(|n| *n > 1).collect();
    ensure!(shape.len() == 2, "{name}: another shape");
    let (inputs, outputs) = (shape[0], shape[1]);
    if weight.kind == Kind::Q8 {
        let blocks = inputs / BLOCK;
        let made = Blocks::new(inputs, outputs, &|o, b, bytes| {
            let (scale, values) = weight.block(from(o) * blocks + b);
            bytes.iter_mut().zip(values).for_each(|(y, x)| *y = *x as i8);
            scale
        }, bias.as_deref());
        weight.done();
        return Ok(made);
    }
    let values = weight.floats();
    Ok(Blocks::round(inputs, outputs, &|i, o| values[from(o) * inputs + i], bias.as_deref()))
}

/// A convolution of the front end as a float product: `inputs` numbers under the kernel to each channel.
fn convolution(model: &Model, name: &str) -> Result<Linear> {
    let (weight, bias) = (model.floats(&format!("{name}.weight"))?, model.floats(&format!("{name}.bias"))?);
    let inputs = weight.len() / bias.len();
    Ok(Linear::new(inputs, bias.len(), |i, o| weight[o * inputs + i], Some(&bias)))
}

fn depthwise(model: &Model, name: &str) -> Result<Depthwise> {
    let (weight, bias) = (model.floats(&format!("{name}.weight"))?, model.floats(&format!("{name}.bias"))?);
    Ok(Depthwise::new(bias.len(), weight.len() / bias.len(), 1, &weight, &bias))
}

/// A layer's depthwise convolution with its batch norm: another convolution.
fn normalised_depthwise(model: &Model, name: &str) -> Result<Depthwise> {
    let read = |part: &str| model.floats(&format!("{name}.{part}"));
    let (mut weight, scale, shift, mean, variance) = (read("depthwise.weight")?, read("bn.weight")?, read("bn.bias")?, read("bn.running_mean")?, read("bn.running_var")?);
    let kernel = weight.len() / WIDTH;
    let by: Vec<f32> = scale.iter().zip(&variance).map(|(s, v)| s / (v + 1e-5).sqrt()).collect();
    for (row, by) in weight.chunks_exact_mut(kernel).zip(&by) { row.iter_mut().for_each(|w| *w *= by); }
    let bias: Vec<f32> = shift.iter().zip(&mean).zip(&by).map(|((b, m), by)| b - m * by).collect();
    Ok(Depthwise::new(WIDTH, kernel, 1, &weight, &bias))
}

fn norm(model: &Model, name: &str) -> Result<LayerNorm> {
    Ok(LayerNorm { weight: model.floats(&format!("{name}.weight"))?, bias: model.floats(&format!("{name}.bias"))?, epsilon: 1e-5 })
}

struct FeedForward { norm: LayerNorm, widen: Blocks, narrow: Blocks }
struct Layer {
    first: FeedForward,
    attention_norm: LayerNorm, query: Blocks, key: Blocks, value: Blocks, positions: Blocks, out: Blocks, to_keys: Vec<f32>, to_positions: Vec<f32>,
    mix_norm: LayerNorm, gates: Blocks, along: Depthwise, mix: Blocks,
    second: FeedForward,
    norm: LayerNorm,
}

/// Convolutions that make one row of 1024 from 8 feature rows.
struct Reduce { first: Linear, blocks: Vec<(Depthwise, Linear)>, out: Blocks }
const CHANNELS: usize = 256;

struct Encoder { reduce: Reduce, layers: Vec<Layer> }

fn each_row(x: &mut [f32], width: usize, change: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let (rows, out) = (x.len() / width, Out::new(x));
    pool().run(rows.div_ceil(8), &|task| {
        for row in task * 8..((task + 1) * 8).min(rows) { change(row, unsafe { out.slice(row * width, width) }); }
    });
}

fn apply(linear: &Blocks, rows: usize, x: &Bytes) -> Aligned<f32> {
    let mut y = Aligned::any(rows * linear.outputs);
    linear.apply(rows, x, &mut y, After::Store);
    y
}

fn relu(x: &mut [f32]) { x.iter_mut().for_each(|x| *x = x.max(0.0)); }

impl Reduce {
    fn load(model: &Model) -> Result<Reduce> {
        let name = |i: usize| format!("enc.pre_encode.conv.{i}");
        Ok(Reduce {
            first: convolution(model, &name(0))?,
            blocks: [2, 5].iter().map(|i| Ok((depthwise(model, &name(*i))?, convolution(model, &name(i + 1))?))).collect::<Result<_>>()?,
            out: product(model, "enc.pre_encode.out", true)?,
        })
    }

    /// 3 by 3 convolutions, 1 of padding, every other row and column.
    fn apply(&self, features: &[f32]) -> Aligned<f32> {
        let (mut rows, mut columns) = (features.len() / MELS, MELS);
        let half = |n: usize| (n - 1) / 2 + 1;
        let (r, c) = (half(rows), half(columns));
        let mut windows = Aligned::zeroed(r * c * 9);
        each_row(&mut windows, c * 9, &|row, line| {
            for (column, window) in line.chunks_exact_mut(9).enumerate() {
                for (k, x) in window.iter_mut().enumerate() {
                    let (y, z) = ((2 * row + k / 3).wrapping_sub(1), (2 * column + k % 3).wrapping_sub(1));
                    if y < rows && z < columns { *x = features[y * columns + z]; }
                }
            }
        });
        let mut x = Aligned::any(r * c * CHANNELS);
        self.first.apply(r * c, &windows, &mut x, After::Map(&relu));
        (rows, columns) = (r, c);
        let nothing = vec![0f32; CHANNELS];
        for (along, mix) in &self.blocks {
            let (r, c) = (half(rows), half(columns));
            let mut y = Aligned::any(r * c * CHANNELS);
            each_row(&mut y, c * CHANNELS, &|row, line| {
                for (column, out) in line.chunks_exact_mut(CHANNELS).enumerate() {
                    along.row(|k| {
                        let (y, z) = ((2 * row + k / 3).wrapping_sub(1), (2 * column + k % 3).wrapping_sub(1));
                        if y < rows && z < columns { &x[(y * columns + z) * CHANNELS..][..CHANNELS] } else { &nothing }
                    }, out);
                }
            });
            (rows, columns) = (r, c);
            x = Aligned::any(r * c * CHANNELS);
            mix.apply(r * c, &y, &mut x, After::Map(&relu));
        }
        // Channel by channel, not column by column.
        let mut turned = Aligned::any(rows * columns * CHANNELS);
        each_row(&mut turned, columns * CHANNELS, &|row, line| {
            for (i, y) in line.iter_mut().enumerate() { *y = x[(row * columns + i % columns) * CHANNELS + i / columns]; }
        });
        apply(&self.out, rows, &Bytes::new(rows, columns * CHANNELS, &turned))
    }
}

impl FeedForward {
    fn load(model: &Model, layer: usize, name: &str) -> Result<FeedForward> {
        let part = |i: usize| product(model, &format!("enc.blocks.{layer}.{name}.linear{i}"), false);
        Ok(FeedForward { norm: norm(model, &format!("enc.blocks.{layer}.norm_{name}"))?, widen: part(1)?, narrow: part(2)? })
    }
    /// x += half of what it makes of x.
    fn apply(&self, rows: usize, x: &mut [f32], work: &mut Work) {
        let Work { narrow, wide } = work;
        narrow[..rows * WIDTH].copy_from_slice(x);
        each_row(&mut narrow[..rows * WIDTH], WIDTH, &|_, line| self.norm.row(line));
        wide.grow(rows * self.widen.outputs);
        self.widen.apply(rows, &Bytes::new(rows, WIDTH, narrow), wide, After::Map(&silu));
        self.narrow.apply(rows, &Bytes::new(rows, self.widen.outputs, wide), x, After::Onto(0.5));
    }
}

#[derive(Default)]
struct Work { narrow: Aligned<f32>, wide: Aligned<f32> }

impl Layer {
    fn load(model: &Model, i: usize) -> Result<Layer> {
        let name = |part: &str| format!("enc.blocks.{i}.{part}");
        let part = |part: &str| product(model, &name(part), false);
        Ok(Layer {
            first: FeedForward::load(model, i, "ff1")?,
            attention_norm: norm(model, &name("norm_attn"))?,
            query: part("attn.linear_q")?, key: part("attn.linear_k")?, value: part("attn.linear_v")?,
            positions: part("attn.linear_pos")?, out: part("attn.linear_out")?,
            to_keys: model.floats(&name("attn.pos_bias_u"))?, to_positions: model.floats(&name("attn.pos_bias_v"))?,
            mix_norm: norm(model, &name("norm_conv"))?,
            gates: part("conv.pointwise1")?, along: normalised_depthwise(model, &name("conv"))?, mix: part("conv.pointwise2")?,
            second: FeedForward::load(model, i, "ff2")?,
            norm: norm(model, &name("norm_out"))?,
        })
    }

    fn attend(&self, rows: usize, x: &mut [f32], positions: &Bytes) {
        let mut normed = Aligned::of(x);
        each_row(&mut normed, WIDTH, &|_, line| self.attention_norm.row(line));
        let normed = Bytes::new(rows, WIDTH, &normed);
        let queries = apply(&self.query, rows, &normed);
        let memory = Memory::new(rows, HEADS, &apply(&self.key, rows, &normed), &apply(&self.value, rows, &normed));
        // Distances from rows - 1 (the last row looking at the first) down to -(rows - 1).
        let distances = 2 * rows - 1;
        let made = apply(&self.positions, distances, positions);
        let places = Packed::heads(distances, HEADS, &made[..distances * WIDTH], true);
        let (mut to_keys, mut to_positions) = (Aligned::of(&queries), queries);
        for (queries, bias) in [(&mut to_keys, &self.to_keys), (&mut to_positions, &self.to_positions)] {
            each_row(queries, WIDTH, &|_, line| line.iter_mut().zip(bias).for_each(|(q, b)| *q += b));
        }
        let mut seen = Aligned::any(rows * WIDTH);
        memory.attend_near(rows, &to_keys, 1.0 / (HEAD as f32).sqrt(), Some((&to_positions, &places)), &no_extra, &mut seen);
        self.out.apply(rows, &Bytes::new(rows, WIDTH, &seen), x, After::Onto(1.0));
    }

    fn convolve(&self, rows: usize, x: &mut [f32], work: &mut Work) {
        let Work { narrow, wide } = work;
        narrow[..rows * WIDTH].copy_from_slice(x);
        each_row(&mut narrow[..rows * WIDTH], WIDTH, &|_, line| self.mix_norm.row(line));
        wide.grow(rows * 2 * WIDTH);
        self.gates.apply(rows, &Bytes::new(rows, WIDTH, narrow), wide, After::Store);
        each_row(&mut narrow[..rows * WIDTH], WIDTH, &|row, line| {
            let (values, gates) = wide[row * 2 * WIDTH..][..2 * WIDTH].split_at(WIDTH);
            line.copy_from_slice(values);
            glu(line, gates);
        });
        let (nothing, side) = ([0f32; WIDTH], self.along.kernel / 2);
        each_row(&mut wide[..rows * WIDTH], WIDTH, &|row, line| {
            self.along.row(|k| match (row + k).checked_sub(side) {
                Some(at) if at < rows => &narrow[at * WIDTH..][..WIDTH],
                _ => &nothing,
            }, line);
            silu(line);
        });
        self.mix.apply(rows, &Bytes::new(rows, WIDTH, wide), x, After::Onto(1.0));
    }
}

/// Sines and cosines of the distances rows - 1 down to 1 - rows.
fn distances(rows: usize) -> Bytes {
    let mut x = Aligned::any((2 * rows - 1) * WIDTH);
    each_row(&mut x, WIDTH, &|row, line| {
        let distance = rows as f32 - 1.0 - row as f32;
        for (k, pair) in line.chunks_exact_mut(2).enumerate() {
            (pair[0], pair[1]) = (distance * ((2 * k) as f32 * (-10000f32.ln() / WIDTH as f32)).exp()).sin_cos();
        }
    });
    Bytes::new(2 * rows - 1, WIDTH, &x)
}

impl Encoder {
    fn load(model: &Model) -> Result<Encoder> {
        Ok(Encoder {
            reduce: Reduce::load(model)?,
            layers: (0..LAYERS).map(|i| Layer::load(model, i)).collect::<Result<_>>()?,
        })
    }

    /// Rows of 1024, one per 80 ms; None once stopped.
    fn encode(&self, features: &[f32], stop: &AtomicBool) -> Option<Aligned<f32>> {
        let mut x = self.reduce.apply(features);
        let rows = x.len() / WIDTH;
        let positions = distances(rows);
        let mut work = Work::default();
        work.narrow.grow(rows * WIDTH);
        for layer in &self.layers {
            if stop.load(Relaxed) { return None; }
            layer.first.apply(rows, &mut x, &mut work);
            layer.attend(rows, &mut x, &positions);
            layer.convolve(rows, &mut x, &mut work);
            layer.second.apply(rows, &mut x, &mut work);
            each_row(&mut x, WIDTH, &|_, line| layer.norm.row(line));
        }
        Some(x)
    }
}

/// The part that knows the text so far: an embedding and two LSTM layers.
struct Predictor { embedding: Vec<f32>, layers: Vec<Lstm> }
struct Lstm { input: Blocks, state: Blocks }
#[derive(Clone, Default)]
struct State { hidden: [Vec<f32>; 2], cell: [Vec<f32>; 2] }

impl Predictor {
    fn load(model: &Model) -> Result<Predictor> {
        Ok(Predictor {
            embedding: model.floats("pred.embed.weight")?,
            layers: (0..2).map(|i| {
                // Gates in the file: input, forget, cell, output; `lstm` takes input, output, forget, cell.
                let from = |o: usize| [0, 3, 1, 2][o / STATE] * STATE + o % STATE;
                let bias = model.floats(&format!("pred.lstm.{i}.bias"))?;
                ensure!(bias.len() == 4 * STATE, "an LSTM of another kind");
                let bias = (0..4 * STATE).map(|o| bias[from(o)]).collect();
                Ok(Lstm { input: product_ordered(model, &format!("pred.lstm.{i}.Wx"), Some(bias), &from)?, state: product_ordered(model, &format!("pred.lstm.{i}.Wh"), None, &from)? })
            }).collect::<Result<_>>()?,
        })
    }

/// What it says after `token`; `state` moves on.
    fn next(&self, token: usize, state: &mut State) -> Vec<f32> {
        let mut x: Vec<f32> = self.embedding[token * STATE..(token + 1) * STATE].to_vec();
        for (i, layer) in self.layers.iter().enumerate() {
            let mut gates = apply(&layer.input, 1, &Bytes::new(1, STATE, &x));
            layer.state.apply(1, &Bytes::new(1, STATE, &state.hidden[i]), &mut gates, After::Onto(1.0));
            lstm(&gates, &mut state.cell[i], &mut x);
            state.hidden[i].copy_from_slice(&x);
        }
        x
    }
}

struct Joiner { encoded: Blocks, predicted: Blocks, out: Blocks }

impl Joiner {
    fn load(model: &Model) -> Result<Joiner> {
        let part = |name: &str| product(model, &format!("joint.{name}"), true);
        Ok(Joiner { encoded: part("enc")?, predicted: part("pred")?, out: part("out")? })
    }
}

pub struct Parakeet { features: Features, encoder: Encoder, predictor: Predictor, joiner: Joiner, symbols: Vec<String>, start: (Vec<f32>, State), one: Mutex<()> }

impl Drop for Parakeet {
    fn drop(&mut self) { crate::matrix::drop_spares(); }
}

impl Parakeet {
    pub fn load(dir: &Path) -> Result<Parakeet> {
        let _session = pool().session();
        with_file(&dir.join(FILE), |model| {
            let symbols: Vec<String> = model.texts("tokenizer.ggml.tokens")?.iter().map(|symbol| symbol.replace('\u{2581}', " ")).collect();
            ensure!(model.number("tokenizer.ggml.blank_token_id")? as usize == symbols.len() - 1 && model.number("stt.frontend.num_mels")? as usize == MELS
                && model.number("stt.parakeet.encoder.n_layers")? as usize == LAYERS, "another model");
            let (encoder, predictor, joiner) = (Encoder::load(model)?, Predictor::load(model)?, Joiner::load(model)?);
            let zeros = || [vec![0f32; STATE], vec![0f32; STATE]];
            let mut state = State { hidden: zeros(), cell: zeros() };
            let said = predictor.next(symbols.len() - 1, &mut state);
            Ok(Parakeet { features: Features::new(), encoder, predictor, joiner, symbols, start: (said, state), one: Mutex::new(()) })
        })
    }

    /// The tokens, each with how likely it was (0 to 1).
    fn search(&self, encoded: &[f32], stop: &AtomicBool) -> Option<Vec<(usize, f32)>> {
        let blank = self.symbols.len() - 1;
        let predicted = |said: &[f32]| apply(&self.joiner.predicted, 1, &Bytes::new(1, STATE, said));
        let (mut said, mut state) = (predicted(&self.start.0), self.start.1.clone());
        let (mut tokens, mut here, mut frame) = (vec![], 0, 0);
        let frames = encoded.len() / WIDTH;
        let heard = apply(&self.joiner.encoded, frames, &Bytes::new(frames, WIDTH, encoded));
        while frame < frames {
            if stop.load(Relaxed) { return None; }
            let both: Vec<f32> = heard[frame * STATE..].iter().zip(said.iter()).map(|(a, b)| (a + b).max(0.0)).collect();
            let scores = apply(&self.joiner.out, 1, &Bytes::new(1, STATE, &both));
            let token = largest(&scores[..=blank]);
            let mut skip = largest(&scores[blank + 1..]);
            if token != blank {
                let mut likely = scores[..=blank].to_vec();
                softmax(&mut likely);
                tokens.push((token, likely[token]));
                said = predicted(&self.predictor.next(token, &mut state));
                here += 1;
            }
            if skip > 0 { here = 0; }
            if here >= TOKENS_PER_FRAME || (token == blank && skip == 0) { (here, skip) = (0, 1); }
            frame += skip;
        }
        Some(tokens)
    }

    /// None once stopped.
    pub fn transcribe(&self, samples: &[f32], stop: &AtomicBool) -> Option<String> { self.hear(samples, stop).map(|said| said.text) }

    /// None once stopped.
    pub fn hear(&self, samples: &[f32], stop: &AtomicBool) -> Option<crate::Said> {
        if samples.len() < 160 { return Some(crate::Said::default()); }
        let _one = self.one.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if stop.load(Relaxed) { return None; }
        let _session = pool().session();
        let encoded = self.encoder.encode(&self.features.compute(samples), stop)?;
        let tokens = self.search(&encoded, stop)?;
        let text: String = tokens.iter().map(|(token, _)| self.symbols[*token].as_str()).collect();
        // Marks at a sentence's end say nothing about whether there were words.
        let words = tokens.iter().filter(|(token, _)| self.symbols[*token].chars().any(char::is_alphanumeric));
        let (count, sum, least) = words.fold((0, 0.0, 1f32), |(count, sum, least), (_, likely)| (count + 1, sum + likely, least.min(*likely)));
        Some(crate::Said { text: text.trim().to_string(), sure: if count == 0 { 0.0 } else { sum / count as f32 }, least: if count == 0 { 0.0 } else { least } })
    }
}

impl crate::Stt for Parakeet {
    fn hear(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<crate::Said>> { Ok(Parakeet::hear(self, samples, stop)) }
    fn transcribe(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<String>> { Ok(Parakeet::transcribe(self, samples, stop)) }
}

/// Against transcribe.cpp on the same file: PI_SPEECH_DUMPS holds, for each case, NAME.audio (16 kHz floats) and the
/// folder NAME that it wrote with TRANSCRIBE_DUMP_DIR, TRANSCRIBE_DUMP_ALL_BLOCKS=1 and TRANSCRIBE_DUMP_SUB_BLOCKS=0.
#[cfg(test)]
mod reference {
    use super::*;
    use crate::supertonic::reference::snr;

    #[test]
    #[ignore = "needs PI_SPEECH_MODELS, PI_SPEECH_DUMPS"]
    fn matches_transcribe_cpp() {
        needs!("PI_SPEECH_MODELS", "PI_SPEECH_DUMPS");
        let dumps = std::env::var("PI_SPEECH_DUMPS").unwrap();
        let read = |name: String| -> Vec<f32> { std::fs::read(format!("{dumps}/{name}")).unwrap_or_else(|e| panic!("{name}: {e}")).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() };
        let stt = Parakeet::load(Path::new(&std::env::var("PI_SPEECH_MODELS").unwrap())).unwrap();
        let _session = pool().session();
        for case in ["short", "medium", "long"] {
            let of = |part: &str| read(format!("{case}/enc.{part}.f32"));
            // Its features are [filter][time] and end with a frame it then drops.
            let theirs = of("mel.in");
            let frames = theirs.len() / MELS;
            let given: Vec<f32> = (0..(frames - 1) * MELS).map(|i| theirs[i % MELS * frames + i / MELS]).collect();
            let features = stt.features.compute(&read(format!("{case}.audio")));
            assert_eq!(features.len(), given.len());
            print!("{case}: features {:.0} dB", snr(&given, &features));
            let mut x = stt.encoder.reduce.apply(&given);
            let rows = x.len() / WIDTH;
            // Both compute in 8 bits but round differently: the further in, the less they agree.
            let mut quality = vec![snr(&of("pre_encode.out"), &x)];
            print!(", reduced {:.0}", quality[0]);
            let positions = distances(rows);
            let mut work = Work::default();
            work.narrow.grow(rows * WIDTH);
            for (i, layer) in stt.encoder.layers.iter().enumerate() {
                layer.first.apply(rows, &mut x, &mut work);
                if i == 0 { print!(", feed-forward {:.0}", snr(&of("block.0.ff1"), &x)); }
                layer.attend(rows, &mut x, &positions);
                if i == 0 { print!(", attention {:.0}", snr(&of("block.0.attn"), &x)); }
                layer.convolve(rows, &mut x, &mut work);
                if i == 0 { print!(", convolution {:.0}", snr(&of("block.0.conv"), &x)); }
                layer.second.apply(rows, &mut x, &mut work);
                each_row(&mut x, WIDTH, &|_, line| layer.norm.row(line));
                if [0, 12, 23].contains(&i) { let q = snr(&of(&format!("block.{i}.out")), &x); quality.push(q); print!(", layer {i} {q:.0}"); }
            }
            println!(" dB\n  {}", stt.transcribe(&read(format!("{case}.audio")), &AtomicBool::new(false)).unwrap());
            assert!(snr(&given, &features) > 60.0 && quality.iter().all(|q| *q > 10.0), "{quality:?}");
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;
    use crate::supertonic::reference::read;
    use std::time::{Duration, Instant};

    /// Times for the reference cases' audio, with a pause before each.
    #[test]
    #[ignore = "needs PI_SPEECH_MODELS, PI_SPEECH_REFERENCE, PI_SPEECH_MEASURE"]
    fn speed() {
        needs!("PI_SPEECH_MODELS", "PI_SPEECH_REFERENCE", "PI_SPEECH_MEASURE");
        let stt = Parakeet::load(Path::new(&std::env::var("PI_SPEECH_MODELS").unwrap())).unwrap();
        let runs: usize = std::env::var("RUNS").ok().and_then(|x| x.parse().ok()).unwrap_or(9);
        for case in ["short", "medium", "long"] {
            let audio = read(&format!("{case}.audio"));
            let mut times: Vec<[f64; 4]> = (0..runs).map(|_| {
                std::thread::sleep(Duration::from_millis(400));
                let _session = pool().session();
                let start = Instant::now();
                let ms = || start.elapsed().as_secs_f64() * 1e3;
                let features = stt.features.compute(&audio);
                let a = ms();
                let encoded = stt.encoder.encode(&features, &AtomicBool::new(false)).unwrap();
                let b = ms();
                stt.search(&encoded, &AtomicBool::new(false)).unwrap();
                [ms(), a, b - a, ms() - b]
            }).collect();
            times.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let m = times[runs / 2];
            if std::env::var("PARTS").is_ok() {
                std::thread::sleep(Duration::from_millis(400));
                let _session = pool().session();
                let mut at = [0f64; 6];
                let mut timed = |i: usize, f: &mut dyn FnMut()| { let start = Instant::now(); f(); at[i] += start.elapsed().as_secs_f64() * 1e3; };
                let features = stt.features.compute(&audio);
                let mut x = Aligned::default();
                timed(0, &mut || x = stt.encoder.reduce.apply(&features));
                let rows = x.len() / WIDTH;
                let positions = distances(rows);
                let mut work = Work::default();
                work.narrow.grow(rows * WIDTH);
                for layer in &stt.encoder.layers {
                    timed(1, &mut || layer.first.apply(rows, &mut x, &mut work));
                    timed(2, &mut || layer.attend(rows, &mut x, &positions));
                    timed(3, &mut || layer.convolve(rows, &mut x, &mut work));
                    timed(4, &mut || layer.second.apply(rows, &mut x, &mut work));
                    timed(5, &mut || each_row(&mut x, WIDTH, &|_, line| layer.norm.row(line)));
                }
                println!("  reduce {:.1}, feed-forward {:.1}, attention {:.1}, convolution {:.1}, feed-forward {:.1}, norm {:.1}", at[0], at[1], at[2], at[3], at[4], at[5]);
            }
            println!("{case:7} {:5.1} ms (best {:.1}): features {:.1}, encoder {:.1}, search {:.1}", m[0], times[0][0], m[1], m[2], m[3]);
        }
    }
}

#[cfg(test)]
mod corpus {
    use super::*;

    /// Writes the text of every PI_SPEECH_CLIPS/*.f32 (16 kHz floats), a line each, to PI_SPEECH_TEXTS.
    #[test]
    #[ignore = "needs PI_SPEECH_MODELS, PI_SPEECH_CLIPS, PI_SPEECH_TEXTS"]
    fn corpus() {
        needs!("PI_SPEECH_MODELS", "PI_SPEECH_CLIPS", "PI_SPEECH_TEXTS");
        let stt = Parakeet::load(Path::new(&std::env::var("PI_SPEECH_MODELS").unwrap())).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(std::env::var("PI_SPEECH_CLIPS").unwrap()).unwrap().map(|f| f.unwrap().path()).collect();
        files.sort();
        let texts: Vec<String> = files.iter().map(|file| {
            let samples: Vec<f32> = std::fs::read(file).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            stt.transcribe(&samples, &AtomicBool::new(false)).unwrap()
        }).collect();
        std::fs::write(std::env::var("PI_SPEECH_TEXTS").unwrap(), texts.join("\n") + "\n").unwrap();
    }
}
