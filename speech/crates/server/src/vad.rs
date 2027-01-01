//! Voice activity detection: Silero VAD 6.3 at 16 kHz and the rules sherpa-onnx makes utterances with, without either's
//! library: the same probabilities (to rounding) and, from the same probabilities, to the sample the same utterances.
//!
//! The network is silero-vad v6.3 (MIT, Copyright (c) 2020-present Silero Team); `assets/silero.bin` holds the weights
//! of its `silero_vad_16k.safetensors` in the order `Net::new` takes them (`tests/fixtures/vad.py`).

pub const RATE: usize = 16_000;
pub const WINDOW: usize = 512;

/// Samples before the window that the network sees again.
const CONTEXT: usize = 64;
const PAD: usize = 64;
const TAP: usize = 256;
const HOP: usize = 128;
const BINS: usize = 129;
const HIDDEN: usize = 128;

/// A convolution over time with a kernel of 3, each side padded with 1: `weights[output][input][time]`.
struct Layer {
    inputs: usize,
    stride: usize,
    weights: &'static [f32],
    bias: &'static [f32],
}

struct Net {
    basis: &'static [f32],
    layers: [Layer; 4],
    input: &'static [f32],
    state: &'static [f32],
    bias: [&'static [f32]; 2],
    out: &'static [f32],
    out_bias: f32,
}

static WEIGHTS: std::sync::LazyLock<Vec<f32>> = std::sync::LazyLock::new(|| {
    let bytes = include_bytes!("../assets/silero.bin");
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
});

static NET: std::sync::LazyLock<Net> = std::sync::LazyLock::new(Net::new);

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (a8, b8) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = a8.remainder().iter().zip(b8.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in a8.zip(b8) {
        for lane in 0..8 {
            lanes[lane] += x[lane] * y[lane];
        }
    }
    lanes.iter().sum::<f32>() + rest
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Layer {
    /// `frames[channel][time]` (`times` of them) to its outputs in the same order, never negative.
    fn run(&self, frames: &[f32], times: usize) -> (Vec<f32>, usize) {
        // Each time with its neighbours, in the weights' order.
        let around: Vec<Vec<f32>> = (0..times).step_by(self.stride).map(|time| {
            (0..self.inputs).flat_map(|channel| (0..3).map(move |tap| (channel, tap)))
                .map(|(channel, tap)| (time + tap).checked_sub(1).filter(|t| *t < times).map_or(0.0, |t| frames[channel * times + t])).collect()
        }).collect();
        let out = self.weights.chunks_exact(self.inputs * 3).zip(self.bias)
            .flat_map(|(weights, bias)| around.iter().map(move |frame| (dot(weights, frame) + bias).max(0.0))).collect();
        (out, around.len())
    }
}

impl Net {
    fn new() -> Self {
        let mut rest: &'static [f32] = &WEIGHTS;
        let mut take = |count: usize| {
            let (first, others) = rest.split_at(count);
            rest = others;
            first
        };
        let basis = take(2 * BINS * TAP);
        let layers = [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, HIDDEN, 1)]
            .map(|(inputs, outputs, stride)| Layer { inputs, stride, weights: take(outputs * inputs * 3), bias: take(outputs) });
        let (input, state) = (take(4 * HIDDEN * HIDDEN), take(4 * HIDDEN * HIDDEN));
        let bias = [take(4 * HIDDEN), take(4 * HIDDEN)];
        let (out, out_bias) = (take(HIDDEN), take(1)[0]);
        assert!(rest.is_empty(), "the weights fit the network");
        Net { basis, layers, input, state, bias, out, out_bias }
    }
}

/// The network's state for one stream.
struct State {
    h: [f32; HIDDEN],
    c: [f32; HIDDEN],
    context: [f32; CONTEXT],
}

impl State {
    fn new() -> Self {
        State { h: [0.0; HIDDEN], c: [0.0; HIDDEN], context: [0.0; CONTEXT] }
    }

    /// How likely `window` holds speech, 0 to 1.
    fn probability(&mut self, window: &[f32]) -> f32 {
        let net = &*NET;
        // What came before, the window, and its end mirrored.
        let samples: Vec<f32> = self.context.iter().chain(window).chain((2..PAD + 2).map(|n| &window[WINDOW - n])).copied().collect();
        self.context.copy_from_slice(&window[WINDOW - CONTEXT..]);
        let pieces: Vec<&[f32]> = samples.windows(TAP).step_by(HOP).collect();
        let mut times = pieces.len();
        let mut frames: Vec<f32> = (0..BINS).flat_map(|bin| pieces.iter().map(move |piece| {
            let [real, imaginary] = [bin, BINS + bin].map(|row| dot(&net.basis[row * TAP..][..TAP], piece));
            (real * real + imaginary * imaginary).sqrt()
        })).collect();
        for layer in &net.layers {
            (frames, times) = layer.run(&frames, times);
        }
        let h = self.h;
        let gate = |gate: usize, unit: usize| {
            let row = gate * HIDDEN + unit;
            dot(&net.input[row * HIDDEN..][..HIDDEN], &frames) + dot(&net.state[row * HIDDEN..][..HIDDEN], &h) + net.bias[0][row] + net.bias[1][row]
        };
        for unit in 0..HIDDEN {
            // PyTorch's order: input, forget, cell, output.
            let [input, forget, cell, output] = [0, 1, 2, 3].map(|g| gate(g, unit));
            self.c[unit] = sigmoid(forget) * self.c[unit] + sigmoid(input) * cell.tanh();
            self.h[unit] = sigmoid(output) * self.c[unit].tanh();
        }
        sigmoid(self.h.iter().zip(net.out).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + net.out_bias)
    }
}

/// An utterance cut from the stream: the index of its first sample since the detector began, and its samples.
pub type Segment = (usize, Vec<f32>);

/// Finds utterances in a stream of windows, as sherpa-onnx's `VoiceActivityDetector` over `SileroVadModel`.
pub struct Detector {
    threshold: f32,
    silence: usize,
    min_speech: usize,
    state: State,
    /// Samples seen, and where the speech and the silence now going on began (0: neither).
    seen: usize,
    speech_from: usize,
    silent_from: usize,
    triggered: bool,
    /// How likely the last window held speech.
    pub last: f32,
    /// The recent samples, from index `head` on.
    buffer: Vec<f32>,
    head: usize,
    /// The utterance in progress starts here.
    start: Option<usize>,
    /// Probabilities to take instead of the network's, the next one last: the rules alone.
    #[cfg(test)]
    pub script: Vec<f32>,
}

/// Samples of `seconds`, rounded as sherpa does.
pub fn samples(seconds: f32) -> usize {
    (RATE as f32 * seconds) as usize
}

impl Detector {
    pub fn new(threshold: f32, silence: f32, min_speech: f32) -> Self {
        Detector {
            threshold,
            silence: samples(silence),
            min_speech: samples(min_speech),
            state: State::new(),
            seen: 0,
            speech_from: 0,
            silent_from: 0,
            triggered: false,
            last: 0.0,
            buffer: vec![],
            head: 0,
            start: None,
            #[cfg(test)]
            script: vec![],
        }
    }

    /// The pause that ends an utterance, from now on, also the one in progress.
    pub fn set_silence(&mut self, seconds: f32) {
        self.silence = samples(seconds);
    }

    pub fn reset(&mut self) {
        self.state = State::new();
        (self.seen, self.speech_from, self.silent_from, self.triggered) = (0, 0, 0, false);
        self.buffer.clear();
        self.head = 0;
        self.start = None;
    }

    /// Where the utterance in progress starts.
    pub fn speaking(&self) -> Option<usize> {
        self.start
    }

    /// In an utterance: how long it has been silent, and where the utterance ends if it stays so.
    pub fn pause(&self) -> Option<(usize, usize)> {
        let silence = self.silence;
        (self.start.is_some() && self.silent_from > 0).then(|| {
            // It ends with the first window that completes the pause, which is cut off to the sample.
            (self.seen - self.silent_from, self.silent_from + silence.div_ceil(WINDOW) * WINDOW - silence)
        })
    }

    /// Ends the utterance in progress where `pause` says, as if it had been silent long enough. `None`: none, or
    /// somebody speaks.
    pub fn end(&mut self) -> Option<Segment> {
        let (_, end) = self.pause()?;
        let start = self.start.take()?;
        let audio = self.buffer[start - self.head..end - self.head].to_vec();
        self.drop_until(end);
        (self.speech_from, self.silent_from, self.triggered) = (0, 0, false);
        Some((start, audio))
    }

    /// Drops what was said before sample `at` of the utterance in progress, which goes on from there.
    pub fn split(&mut self, at: usize) {
        self.drop_until(at);
        self.start = Some(at);
    }

    /// Takes the next window; the utterance it ends.
    pub fn accept(&mut self, window: &[f32]) -> Option<Segment> {
        let silence = self.silence;
        self.buffer.extend_from_slice(window);
        let tail = self.head + self.buffer.len();
        let look_back = 2 * WINDOW + self.min_speech;
        if self.speech(window) {
            if self.start.is_none() {
                self.start = Some(tail.saturating_sub(look_back).max(self.head));
            }
            return None;
        }
        let ended = self.start.take().map(|start| {
            let end = tail - silence;
            let audio = self.buffer[start - self.head..end - self.head].to_vec();
            self.drop_until(end);
            (start, audio)
        });
        if ended.is_none() {
            self.drop_until(tail.saturating_sub(look_back));
        }
        ended
    }

    fn drop_until(&mut self, index: usize) {
        if index > self.head {
            self.buffer.drain(..index - self.head);
            self.head = index;
        }
    }

    fn speech(&mut self, window: &[f32]) -> bool {
        let threshold = self.threshold;
        let probability = self.state.probability(window);
        #[cfg(test)]
        let probability = self.script.pop().unwrap_or(probability);
        self.last = probability;
        self.seen += WINDOW;
        if probability > threshold {
            self.silent_from = 0;
            if self.speech_from == 0 {
                self.speech_from = self.seen;
                return false;
            }
            self.triggered |= self.seen - self.speech_from >= self.min_speech;
            return self.triggered;
        }
        if !self.triggered {
            if probability < threshold {
                (self.speech_from, self.silent_from) = (0, 0);
            }
            return false;
        }
        if probability > (threshold - 0.15).max(0.01) {
            return true; // not sure of the end yet
        }
        if self.silent_from == 0 {
            self.silent_from = self.seen;
        }
        if self.seen - self.silent_from < self.silence {
            return true;
        }
        (self.speech_from, self.silent_from, self.triggered) = (0, 0, false);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hears_what_onnx_runtime_hears() {
        for (pcm, expected) in super::super::segmenter_tests::recordings() {
            let mut state = State::new();
            let mut worst = 0.0f32;
            for (window, probability) in pcm.chunks_exact(WINDOW).zip(expected["probabilities"].as_array().unwrap()) {
                worst = worst.max((state.probability(window) - probability.as_f64().unwrap() as f32).abs());
            }
            println!("{:.0} s: at most {worst:e} apart", pcm.len() as f32 / RATE as f32);
            assert!(worst < 1e-3, "{worst}");
        }
    }
}
