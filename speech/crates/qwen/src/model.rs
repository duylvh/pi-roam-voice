//! Multilingual Base, CustomVoice and VoiceDesign conditioning, cached prefix, and the two nested sampling loops.
use crate::{
    graph::{Cache, Stack, linear, silu},
    mat::{Mat, Prec},
    pool::Pool,
    tokenizer::Tokenizer,
    weights::Weights,
};
use serde_json::Value;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

pub type Frame = [usize; 16];
pub struct Style {
    pub language: String,
    pub speaker: String,
    pub instructions: String,
}
impl Default for Style {
    fn default() -> Self {
        Self {
            language: "de".into(),
            speaker: String::new(),
            instructions: String::new(),
        }
    }
}
#[derive(Default)]
pub struct Voice {
    pub codes: Vec<Frame>,
    pub(crate) speaker: Vec<f32>,
    pub(crate) text: String,
    pub(crate) tokens: Vec<usize>,
}
impl Voice {
    pub fn load(path: &Path) -> Self {
        let v = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let j: Value = serde_json::from_slice(&v).unwrap();
        Self {
            codes: serde_json::from_value(j["codes"].clone()).unwrap(),
            speaker: serde_json::from_value(j["speaker"].clone()).unwrap(),
            text: j["text"].as_str().unwrap().into(),
            tokens: serde_json::from_value(j["tokens"].clone()).unwrap_or_default(),
        }
    }
}

pub struct Model {
    config: Value,
    reusable: std::cell::Cell<Option<(u64, Cache)>>,
    base: Weights,
    pub(crate) tok: Tokenizer,
    fc1: Mat,
    fc2: Mat,
    pub(crate) talk: Stack,
    head: Mat,
    cp: Stack,
    project: Option<Mat>,
    heads: Vec<Mat>,
    codec: [String; 16],
}
struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let v = z ^ (z >> 31);
        (v >> 40) as f32 * (1. / 16777216.)
    }
    fn sample(&mut self, logits: &[f32], eos: bool) -> usize {
        let mut candidates = Vec::with_capacity(2049);
        for (i, &v) in logits.iter().take(2048).enumerate() {
            candidates.push((i, v))
        }
        if eos {
            candidates.push((2150, logits[2150]));
        }
        let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        candidates.select_nth_unstable_by(50, cmp);
        candidates.truncate(50);
        candidates.sort_unstable_by(cmp);
        let max = candidates[0].1;
        let mut total = 0.;
        for (_, v) in &mut candidates {
            *v = ((*v - max) / 0.9).exp();
            total += *v;
        }
        let mut r = self.uniform() * total;
        for &(id, p) in &candidates {
            r -= p;
            if r <= 0. {
                return id;
            }
        }
        candidates[0].0
    }
}
#[derive(Default, Debug)]
pub struct Timings {
    pub frames: usize,
    pub prefill: Duration,
    pub talk: Duration,
    pub cp: Duration,
    pub stopped: bool,
}
/// Full and Stream are Qwen layouts. Cacheable is an experiment with a
/// separately trained adapter, not interchangeable with normal Qwen weights.
#[derive(Copy, Clone, Debug)]
pub enum Layout {
    Full,
    Stream,
    Cacheable,
}
impl Layout {
    pub fn parse(name: &str) -> Self {
        match name {
            "full" => Self::Full,
            "stream" => Self::Stream,
            "cacheable" => Self::Cacheable,
            _ => panic!("ICL must be full, stream or cacheable"),
        }
    }
}
pub struct Prompt {
    id: u64,
    pending_text: Vec<f32>,
    streaming: bool,
    pub(crate) prefix: Cache,
    remaining: Vec<f32>,
    pad: Vec<f32>,
}
fn plus(a: &mut [f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter_mut().zip(b) {
        *x += *y
    }
}
impl Model {
    pub fn load(p: &Pool, path: &Path, prec: Prec, cp_prec: Prec, student: Option<&Path>) -> Self {
        let cfg: Value =
            serde_json::from_slice(&fs::read(path.join("config.json")).unwrap()).unwrap();
        let base = Weights::cached(&path.join("model.safetensors"));
        let tok = Tokenizer::load(path);
        Self::from_parts(p, cfg, base, tok, prec, cp_prec, student)
    }
    pub(crate) fn from_parts(
        p: &Pool,
        config: Value,
        base: Weights,
        tok: Tokenizer,
        prec: Prec,
        cp_prec: Prec,
        student: Option<&Path>,
    ) -> Self {
        let cfg = &config["talker_config"];
        let head_prec = if prec == Prec::F32 {
            Prec::F32
        } else {
            Prec::Q8
        };
        let fc1 = linear(p, &base, "talker.text_projection.linear_fc1", Prec::F32);
        let fc2 = linear(p, &base, "talker.text_projection.linear_fc2", Prec::F32);
        let talk = Stack::load(p, &base, "talker.model", cfg, prec);
        let head = linear(p, &base, "talker.codec_head", head_prec);
        let cp_root = "talker.code_predictor";
        let mut cp_cfg = cfg["code_predictor_config"].clone();
        let extra = student.map(|dir| {
            let file = if dir.is_dir() {
                dir.join("model.safetensors")
            } else {
                dir.to_path_buf()
            };
            let w = Weights::open(&file);
            let mut layers = 0;
            while w.has(&format!(
                "talker.code_predictor.model.layers.{layers}.input_layernorm.weight"
            )) {
                layers += 1
            }
            assert!(layers > 0, "no student layers in {}", file.display());
            if dir.is_dir() && dir.join("config.json").exists() {
                let v: Value =
                    serde_json::from_slice(&fs::read(dir.join("config.json")).unwrap()).unwrap();
                assert_eq!(v["num_hidden_layers"], layers);
            }
            cp_cfg["num_hidden_layers"] = Value::from(layers);
            eprintln!("using {layers}-layer CP from {}", file.display());
            w
        });
        let cw = extra.as_ref().unwrap_or(&base);
        let cp = Stack::load(p, cw, &format!("{cp_root}.model"), &cp_cfg, cp_prec);
        let cp_head = if cp_prec == Prec::F32 {
            Prec::F32
        } else {
            Prec::Q8
        };
        let project = if cp.dim != talk.dim {
            Some(linear(
                p,
                if cw.has("talker.code_predictor.small_to_mtp_projection.weight") {
                    cw
                } else {
                    &base
                },
                "talker.code_predictor.small_to_mtp_projection",
                cp_head,
            ))
        } else {
            None
        };
        let heads = (0..15)
            .map(|i| {
                let k = format!("{cp_root}.lm_head.{i}");
                linear(
                    p,
                    if cw.has(&format!("{k}.weight")) {
                        cw
                    } else {
                        &base
                    },
                    &k,
                    cp_head,
                )
            })
            .collect();
        let codec = std::array::from_fn(|i| {
            if i == 0 {
                "talker.model.codec_embedding.weight".into()
            } else {
                format!("{cp_root}.model.codec_embedding.{}.weight", i - 1)
            }
        });
        Self {
            config,
            reusable: std::cell::Cell::new(None),
            base,
            tok,
            fc1,
            fc2,
            talk,
            head,
            cp,
            project,
            heads,
            codec,
        }
    }
    fn text(&self, p: &Pool, ids: &[usize]) -> Vec<f32> {
        let mut x = Vec::with_capacity(ids.len() * 2048);
        for &id in ids {
            x.extend(
                self.base
                    .range("talker.model.text_embedding.weight", id * 2048, 2048),
            );
        }
        let mut z = self.fc1.mul(p, &x);
        for v in &mut z {
            *v = silu(*v)
        }
        self.fc2.mul(p, &z)
    }
    fn code(&self, i: usize, id: usize) -> Vec<f32> {
        let d = self.talk.dim;
        self.base.range(&self.codec[i], id * d, d)
    }
    fn embed(&self, frame: &Frame) -> Vec<f32> {
        let mut a = self.code(0, frame[0]);
        for (i, &id) in frame.iter().enumerate().skip(1) {
            plus(&mut a, &self.code(i, id));
        }
        a
    }
    fn prefix(&self, p: &Pool, v: &Voice, streaming: bool, style: &Style) -> (Vec<f32>, Vec<f32>) {
        let d = self.talk.dim;
        let cfg = &self.config;
        let talk = &cfg["talker_config"];
        let id = |name: &str| crate::graph::num(talk, name);
        let special = |name: &str| crate::graph::num(cfg, name);
        let mut ids = vec![];
        if !style.instructions.is_empty() {
            ids.push(special("im_start_token_id"));
            ids.extend(self.tok.encode(&format!("user\n{}", style.instructions)));
            ids.push(special("im_end_token_id"));
            ids.extend(self.tok.encode("\n"));
        }
        ids.push(special("im_start_token_id"));
        ids.extend(self.tok.encode("assistant\n"));
        let header = ids.len();
        let name = style.speaker.to_lowercase();
        let lang = style.language.to_lowercase();
        let mut lang = match lang.as_str() {
            "de" => "german",
            "en" => "english",
            "zh" => "chinese",
            "ja" => "japanese",
            "ko" => "korean",
            "fr" => "french",
            "es" => "spanish",
            "pt" => "portuguese",
            "ru" => "russian",
            "it" => "italian",
            s => s,
        };
        if matches!(lang, "chinese" | "auto")
            && let Some(dialect) = talk["spk_is_dialect"][&name].as_str()
        {
            lang = dialect
        }
        let speaker = match cfg["tts_model_type"].as_str().unwrap() {
            "base" => {
                assert_eq!(
                    v.speaker.len(),
                    d,
                    "voice embedding size must match checkpoint"
                );
                Some(v.speaker.clone())
            }
            "custom_voice" => {
                let spk = talk["spk_id"][&name].as_u64().unwrap_or_else(|| {
                    panic!(
                        "unknown SPEAKER {name}; available speaker IDs: {}",
                        talk["spk_id"]
                    )
                });
                Some(self.code(0, spk as usize))
            }
            "voice_design" => {
                assert!(
                    !style.instructions.is_empty(),
                    "VoiceDesign requires INSTRUCT"
                );
                None
            }
            other => panic!("unsupported checkpoint {other}"),
        };
        let tags = if lang == "auto" {
            vec![
                id("codec_nothink_id"),
                id("codec_think_bos_id"),
                id("codec_think_eos_id"),
            ]
        } else {
            let lid = talk["codec_language_id"][lang].as_u64().unwrap_or_else(|| {
                panic!(
                    "unknown LANGUAGE {lang}; supported: {}",
                    talk["codec_language_id"]
                )
            });
            vec![
                id("codec_think_id"),
                id("codec_think_bos_id"),
                lid as usize,
                id("codec_think_eos_id"),
            ]
        };
        ids.extend(std::iter::repeat_n(
            special("tts_pad_token_id"),
            tags.len() + usize::from(speaker.is_some()),
        ));
        ids.push(special("tts_bos_token_id"));
        let role = ids.len();
        let tokens = self.tok.encode(&v.text);
        if !v.tokens.is_empty() {
            assert_eq!(tokens, v.tokens, "reference tokenizer mismatch")
        }
        ids.extend(tokens);
        let mut x = self.text(p, &ids);
        let pad = x[header * d..][..d].to_vec();
        for (i, &tag) in tags.iter().enumerate() {
            plus(&mut x[(header + i) * d..][..d], &self.code(0, tag));
        }
        if let Some(spk) = speaker {
            plus(&mut x[(header + tags.len()) * d..][..d], &spk);
        }
        let cp = self.code(0, id("codec_pad_id"));
        let end = if streaming { role * d } else { x.len() };
        for row in x[(role - 1) * d..end].chunks_exact_mut(d) {
            plus(row, &cp);
        }
        (x, pad)
    }
    fn reference(&self, v: &Voice, pad: &[f32]) -> Vec<f32> {
        let mut x = self.code(
            0,
            crate::graph::num(&self.config["talker_config"], "codec_bos_id"),
        );
        plus(&mut x, pad);
        for frame in &v.codes {
            let mut a = self.embed(frame);
            plus(&mut a, pad);
            x.extend(a);
        }
        x
    }
    fn input(&self, p: &Pool, text: &str, streaming: bool) -> Vec<f32> {
        let mut ids = self.tok.encode(text);
        assert!(ids.len() < 1024);
        ids.push(crate::graph::num(&self.config, "tts_eos_token_id"));
        let mut x = self.text(p, &ids);
        if streaming {
            return x;
        }
        let cp = self.code(
            0,
            crate::graph::num(&self.config["talker_config"], "codec_pad_id"),
        );
        for row in x.chunks_exact_mut(self.talk.dim) {
            plus(row, &cp)
        }
        x
    }
    pub fn prompt(
        &self,
        p: &Pool,
        v: &Voice,
        file: Option<&Path>,
        layout: Layout,
        style: &Style,
    ) -> Prompt {
        self.make_prompt(p, v, file, layout, style, None)
    }
    pub(crate) fn make_prompt(
        &self,
        p: &Pool,
        v: &Voice,
        file: Option<&Path>,
        layout: Layout,
        style: &Style,
        cached: Option<Cache>,
    ) -> Prompt {
        let streaming = matches!(layout, Layout::Stream);
        let d = self.talk.dim;
        let (mut x, pad) = self.prefix(p, v, streaming, style);
        let mut pending_text = vec![];
        let remaining = if streaming {
            let mut codes = self.reference(v, &vec![0.; d]);
            let start = x.len() - self.tok.encode(&v.text).len() * d;
            // If the transcript is unusually long it can exceed the reference
            // codec sequence. Preserve leftover text for frame-by-frame decode,
            // always leaving one row for the request's initial logits.
            let len = (x.len() - start).min(codes.len() - d);
            pending_text = x.split_off(start + len);
            plus(&mut x[start..], &codes[..len]);
            codes.split_off(len)
        } else if matches!(layout, Layout::Cacheable) {
            // CACHE_LAYOUT.md: cache the initial BOS and the entire reference,
            // including its text-pad track. Restart with another BOS only after
            // the request and its text EOS. RoPE counts across the boundary.
            let reference = self.reference(v, &pad);
            let bos = reference[..d].to_vec();
            x.extend(reference);
            bos
        } else {
            self.reference(v, &pad)
        };
        let mut prefix = Cache::default();
        if let Some(c) = cached
            && c.pos == x.len() / d
        {
            prefix = c
        } else if let Some(path) = file
            && path.is_file()
        {
            prefix = self.talk.read_cache(fs::File::open(path).unwrap()).unwrap();
            assert_eq!(prefix.pos, x.len() / self.talk.dim)
        } else {
            self.talk.forward(p, &mut prefix, x);
            if let Some(path) = file {
                let tmp = path.with_extension(format!("tmp{}", std::process::id()));
                prefix.write(fs::File::create(&tmp).unwrap()).unwrap();
                fs::rename(tmp, path).unwrap();
            }
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Prompt {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            pending_text,
            streaming,
            prefix,
            remaining,
            pad,
        }
    }
    /// Research CLI check: two independent executions of the adapter layout,
    /// with and without serialization/splitting at the end of the audio prompt.
    pub fn check_cacheable(&self, p: &Pool, v: &Voice, style: &Style, prompt: &Prompt, text: &str) {
        let d = self.talk.dim;
        let (mut joined, pad) = self.prefix(p, v, false, style);
        let header = joined.len() / d - self.tok.encode(&v.text).len();
        joined.extend(self.reference(v, &pad));
        let boundary = joined.len() / d;
        assert_eq!(prompt.prefix.pos, boundary);
        joined.extend(self.input(p, text, false));
        let mut bos = self.code(
            0,
            crate::graph::num(&self.config["talker_config"], "codec_bos_id"),
        );
        plus(&mut bos, &pad);
        joined.extend(bos);
        let mut cache = prompt.prefix.clone();
        let (x, trailing) = self.prepare_text(p, prompt, text, &mut cache);
        assert!(trailing.is_empty());
        assert_eq!(x, joined[d * boundary..]);
        let rows = x.len() / d;
        let cached = self.talk.forward(p, &mut cache, x);
        let complete = self.talk.forward(p, &mut Cache::default(), joined);
        let err = cached
            .iter()
            .zip(&complete[d * boundary..])
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        let a = self.head.mul(p, &cached[cached.len() - d..]);
        let b = self.head.mul(p, &complete[complete.len() - d..]);
        let delta = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        eprintln!(
            "header {header}, cached {boundary}, request {rows}, hidden max error {err}, logit max error {delta}"
        );
        assert!(delta < 0.0001);
    }
    fn predict(
        &self,
        p: &Pool,
        cache: &mut Cache,
        h: &[f32],
        first: usize,
        mut select: impl FnMut(usize, &[f32]) -> usize,
    ) -> Frame {
        let mut frame = [0; 16];
        frame[0] = first;
        let d = self.cp.dim;
        cache.clear();
        for i in 0..15 {
            let mut x = if i == 0 { h.to_vec() } else { vec![] };
            x.extend(self.code(i, frame[i]));
            if let Some(m) = &self.project {
                x = m.mul(p, &x)
            }
            let y = self.cp.forward(p, cache, x);
            let logits = self.heads[i].mul(p, &y[y.len() - d..]);
            frame[i + 1] = select(i + 1, &logits);
        }
        frame
    }
    /// Isolate the predictor from speech synthesis. Pollute the LLC before each
    /// frame, then time each of its 15 steps, including projection and output
    /// head. Truncating the stack is a footprint experiment, NOT an audio mode.
    pub fn bench_predictor(mut self, p: &Pool, v: &Voice, h: &[f32]) {
        let mut trash = vec![0u8; 96 << 20];
        let mut rng = Rng(1);
        let repeats = 20;
        let mut c = Cache::default();
        loop {
            let depth = self.cp.depth();
            let mut times = vec![vec![]; 15];
            let mut totals = vec![];
            for i in 0..repeats {
                p.chunks(&mut trash, 4096, |_, block| {
                    for a in block.iter_mut().step_by(64) {
                        *a = a.wrapping_add(1);
                    }
                });
                std::hint::black_box(&trash);
                let hidden = &h[(i % 8) * self.talk.dim..][..self.talk.dim];
                let first = v.codes[(i * 7) % v.codes.len()][0];
                let t = Instant::now();
                let mut prev = t;
                let frame = self.predict(p, &mut c, hidden, first, |step, logits| {
                    let code = rng.sample(logits, false);
                    let now = Instant::now();
                    let elapsed = now.duration_since(prev);
                    prev = now;
                    if i > 1 {
                        times[step - 1].push(elapsed.as_secs_f64() * 1000.)
                    }
                    code
                });
                std::hint::black_box(frame);
                if i > 1 {
                    totals.push(t.elapsed().as_secs_f64() * 1000.)
                }
            }
            let median = |v: &mut [f64]| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let mut recurring: Vec<f64> = times[1..].iter().flatten().copied().collect();
            eprintln!(
                "{}",
                serde_json::json!({"threads":p.n(),"depth":depth,"frame_ms":median(&mut totals),"first_ms":median(&mut times[0]),"step_ms":median(&mut recurring),"last_ms":median(&mut times[14])})
            );
            if depth <= 1 {
                break;
            }
            self.cp.drop_last_for_bench();
            c = Cache::default();
        }
    }
    fn prepare_text(
        &self,
        p: &Pool,
        prompt: &Prompt,
        text: &str,
        _cache: &mut Cache,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut x = self.input(p, text, prompt.streaming);
        if !prompt.pending_text.is_empty() {
            let mut y = prompt.pending_text.clone();
            y.extend(x);
            x = y;
        }
        let mut trailing = vec![];
        if prompt.streaming {
            let n = prompt.remaining.len();
            if x.len() > n {
                trailing = x.split_off(n)
            }
            while x.len() < n {
                x.extend_from_slice(&prompt.pad)
            }
            plus(&mut x, &prompt.remaining);
        } else {
            x.extend_from_slice(&prompt.remaining)
        }
        (x, trailing)
    }
    pub fn generate(
        &self,
        p: &Pool,
        prompt: &Prompt,
        text: &str,
        seed: u64,
        max: usize,
        emit: impl FnMut(Frame),
    ) -> Timings {
        self.interruptible(p, prompt, text, seed, max, &|| false, emit)
    }
    pub(crate) fn interruptible(
        &self,
        p: &Pool,
        prompt: &Prompt,
        text: &str,
        seed: u64,
        max: usize,
        stop: &dyn Fn() -> bool,
        mut emit: impl FnMut(Frame),
    ) -> Timings {
        self.cooperative(p, prompt, text, seed, max, stop, |frame, next| {
            emit(frame);
            next()
        })
    }
    pub(crate) fn cooperative(
        &self,
        p: &Pool,
        prompt: &Prompt,
        text: &str,
        seed: u64,
        max: usize,
        stop: &dyn Fn() -> bool,
        mut finish: impl FnMut(Frame, &mut dyn FnMut()),
    ) -> Timings {
        let t = Instant::now();
        let mut stats = Timings::default();
        let mut rng = Rng(seed);
        let reuse = !p.library && std::env::var_os("REWIND").is_some();
        let mut cache = if reuse
            && let Some((id, c)) = self.reusable.take()
            && id == prompt.id
        {
            c
        } else {
            prompt.prefix.clone()
        };
        let mut pred = Cache::default();
        let d = self.talk.dim;
        let (x, trailing) = self.prepare_text(p, prompt, text, &mut cache);
        let count = x.len() / d;
        let prefill = || {
            self.talk.run_many(
                p,
                &mut [(&mut cache, count)],
                x,
                (cfg!(target_arch = "x86_64") && (p.library || std::env::var_os("LAST").is_some()))
                    || (cfg!(all(target_os = "macos", target_arch = "aarch64")) && p.library),
                stop,
            )
        };
        let pre = p.during_prefill(prefill);
        if pre.is_empty() {
            stats.prefill = t.elapsed();
            return stats;
        }
        let mut h = pre[pre.len() - d..].to_vec();
        stats.prefill = t.elapsed();
        let mut used = vec![];
        for step in 0..max {
            if stop() {
                break;
            }
            let t = Instant::now();
            let mut logits = self.head.mul(p, &h);
            for &id in &used {
                let v: &mut f32 = &mut logits[id];
                *v = if *v < 0. { *v * 1.05 } else { *v / 1.05 };
            }
            let id = rng.sample(&logits, step >= 2);
            stats.talk += t.elapsed();
            if id == 2150 {
                stats.stopped = true;
                break;
            }
            if !used.contains(&id) {
                used.push(id)
            }
            let t = Instant::now();
            let frame = self.predict(p, &mut pred, &h, id, |_, y| rng.sample(y, false));
            stats.cp += t.elapsed();
            if stop() {
                break;
            }
            stats.frames += 1;
            finish(frame, &mut || {
                if stop() || stats.frames == max {
                    return;
                }
                let t = Instant::now();
                let mut x = self.embed(&frame);
                plus(
                    &mut x,
                    trailing.get(step * d..step * d + d).unwrap_or(&prompt.pad),
                );
                h = self.talk.forward(p, &mut cache, x);
                stats.talk += t.elapsed();
            });
        }
        if reuse && cache.pos <= 1024 {
            cache.rewind(&prompt.prefix);
            self.reusable.set(Some((prompt.id, cache)));
        }
        stats
    }
    pub fn check_cp(&self, p: &Pool, w: &Weights) {
        let hidden = w.f("h");
        let codes = w.indices("codes");
        let mut logits = vec![];
        for (h, f) in hidden
            .chunks_exact(self.talk.dim)
            .zip(codes.chunks_exact(16))
        {
            self.predict(p, &mut Cache::default(), h, f[0], |j, z| {
                logits.extend_from_slice(z);
                f[j]
            });
        }
        compare("CP vectors", &logits, &w.f("logits"), 2048);
    }
    pub fn check(&self, p: &Pool, v: &Voice, w: &Weights) {
        let (mut x, pad) = self.prefix(p, v, false, &Style::default());
        x.extend(self.input(p, "Heute ist ein schöner Tag für einen Spaziergang!", false));
        x.extend(self.reference(v, &pad));
        compare("ICL", &x, &w.f("inp"), 0);
        let gold = w.f("hidden");
        let h = self.talk.forward(p, &mut Cache::default(), x);
        let h = &h[h.len() - gold.len()..];
        compare("talk hidden", h, &gold, 0);
        let logits = self.head.mul(p, h);
        compare("talk logits", &logits, &w.f("talker"), 3072);
        let mut actual = vec![];
        for (i, h) in gold.chunks_exact(self.talk.dim).enumerate() {
            let f = &v.codes[50 + i];
            self.predict(p, &mut Cache::default(), h, f[0], |j, z| {
                actual.extend_from_slice(z);
                f[j]
            });
        }
        compare("CP logits", &actual, &w.f("predictor"), 2048);
    }
}
pub fn compare(name: &str, a: &[f32], b: &[f32], n: usize) {
    assert_eq!(a.len(), b.len(), "{name}");
    let (mut aa, mut ab, mut bb, mut err, mut peak) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&u, &v) in a.iter().zip(b) {
        let u = u as f64;
        let v = v as f64;
        aa += u * u;
        ab += u * v;
        bb += v * v;
        err += (u - v).powi(2);
        peak = peak.max((u - v).abs());
    }
    eprint!(
        "{name}: cos={:.8} rms={:.7} rel={:.6} max={peak:.6}",
        ab / (aa * bb).sqrt(),
        (err / a.len() as f64).sqrt(),
        (err / bb).sqrt()
    );
    if n > 0 {
        let mut same = 0;
        let mut kl = 0.;
        let lognorm = |x: &[f32]| x.iter().map(|&v| (v as f64).exp()).sum::<f64>().ln();
        for (x, y) in a.chunks_exact(n).zip(b.chunks_exact(n)) {
            let top = |z: &[f32]| {
                z.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            same += usize::from(top(x) == top(y));
            let sx = lognorm(x);
            let sy = lognorm(y);
            for (&u, &v) in x.iter().zip(y) {
                kl += (v as f64 - sy).exp() * (v as f64 - sy - u as f64 + sx);
            }
        }
        eprint!(
            " top1={same}/{} KL={:.7}",
            a.len() / n,
            kl / (a.len() / n) as f64
        );
    }
    eprintln!();
}

mod multi;
pub use multi::MultiStats;
