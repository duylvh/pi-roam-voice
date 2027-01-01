//! Standalone CPU speech API. Only Qwen3-TTS-12Hz-1.7B-Base v1 here;
//! no Python, model server, implicit cache directories or process settings.
mod archive;
pub(crate) mod cores;
/// CLI and benchmark helper: pick fast physical CPUs and disjoint spare
/// physical CPUs, within the calling thread's affinity and visible budget.
#[doc(hidden)]
pub fn worker_ids(width: Option<usize>, extra: usize) -> (Vec<usize>, Vec<usize>) {
    cores::request(width, extra)
}
use crate::mat::Isa;
use std::{
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};
pub type Result<T> = std::result::Result<T, String>;
fn fail<T>(s: impl Into<String>) -> Result<T> {
    Err(s.into())
}
fn io<T>(r: std::io::Result<T>, path: &Path) -> Result<T> {
    r.map_err(|e| format!("{}: {e}", path.display()))
}
fn nonce() -> u64 {
    static ID: AtomicU64 = AtomicU64::new(0);
    ID.fetch_add(1, Ordering::Relaxed)
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Support {
    Fast,
    Slow,
}
pub fn supported() -> Support {
    if Isa::detect() == Isa::Scalar {
        Support::Slow
    } else {
        Support::Fast
    }
}
/// Convert a downloaded official Base checkpoint to a new directory. The
/// resulting model and clone files are immutable while open. The callback
/// receives fractions from 0 to 1; success atomically publishes the folder.
pub fn convert(official: &Path, out: &Path, progress: &dyn Fn(f32)) -> Result<()> {
    archive::convert(official, out, progress)
}
mod batch;
mod overlap;
mod start;
pub use batch::{BatchStats, Mode};
mod cache;
use crate::{
    mat::Prec,
    model::{self, Layout, Model, Prompt, Style},
    pool::Pool,
    voc::{State, Voc},
};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::atomic::AtomicBool, time::Instant};
pub struct Engine {
    split: usize,
    auto: Option<overlap::Plan>,
    groups: Vec<Vec<usize>>,
    mode: Mode,
    pool: Pool,
    parallel_decoder: Option<(Pool, Vec<usize>)>,
    adapt_start: bool,
    narrow_frames: usize,
    lead: Vec<usize>,
    model: Model,
    voc: Voc,
    dir: PathBuf,
    max: usize,
    profile: [f64; 4],
}
pub struct Voice {
    prompt: Prompt,
    state: State,
}
#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub frames: usize,
    /// A sampled EOS (not a cancellation).
    pub stopped: bool,
    pub cancelled: bool,
    pub hit_max: bool,
    pub prefill_ms: f64,
    /// Time to the first sink call. Zero if there was no audio.
    pub first_ms: f64,
    pub elapsed_ms: f64,
}
fn language(s: &str) -> Result<String> {
    let name = s.trim().to_ascii_lowercase();
    let value = match name.as_str() {
        "zh" | "chinese" => "chinese",
        "en" | "english" => "english",
        "de" | "german" => "german",
        "ja" | "japanese" => "japanese",
        "ko" | "korean" => "korean",
        "es" | "spanish" => "spanish",
        "fr" | "french" => "french",
        "it" | "italian" => "italian",
        "ru" | "russian" => "russian",
        "pt" | "portuguese" => "portuguese",
        "auto" => "auto",
        _ => return fail("unknown language; use de, en, zh, ja, ko, fr, es, it, pt, ru or auto"),
    };
    Ok(value.into())
}
impl Engine {
    /// One caller at a time. Core IDs are logical OS CPU IDs, not pairs.
    /// The model archive is shared read-only; never truncate it while open.
    pub fn load(dir: &Path, cores: Option<&[usize]>) -> Result<Self> {
        Self::diagnostic_load(dir, cores, None)
    }
    /// Run the original streaming decoder on a second set of logical CPUs.
    /// Both lists must be nonempty and disjoint. The caller still receives
    /// every sink call synchronously. A producer thread exists only during
    /// `say`; at most one frame of model work may overlap a blocked sink.
    pub fn load_pipelined(
        dir: &Path,
        model_cpus: &[usize],
        decoder_cpus: &[usize],
    ) -> Result<Self> {
        if decoder_cpus.is_empty()
            || decoder_cpus.len() > 128
            || model_cpus.len() > 128 - decoder_cpus.len()
            || decoder_cpus.iter().enumerate().any(|(i, &id)| {
                !cores::valid(id) || model_cpus.contains(&id) || decoder_cpus[..i].contains(&id)
            })
        {
            return fail("empty, duplicate, or unavailable decoder CPU IDs");
        }
        let mut engine = Self::load_inner(dir, Some(model_cpus), None, decoder_cpus, None)?;
        engine.parallel_decoder = Some((Pool::for_engine(decoder_cpus)?, vec![decoder_cpus[0]]));
        Ok(engine)
    }
    /// Per-frame component times (talker, CP, decoder, decoder front), ms.
    #[doc(hidden)]
    pub fn diagnostic_profile(&self) -> [f64; 4] {
        self.profile
    }
    #[doc(hidden)]
    pub fn diagnostic_helpers(&self) -> Option<usize> {
        self.pool.selected_prompt()
    }
    #[doc(hidden)]
    pub fn diagnostic_width(&self) -> usize {
        self.pool.n()
    }
    #[doc(hidden)]
    pub fn diagnostic_load(
        dir: &Path,
        cores: Option<&[usize]>,
        prefill: Option<usize>,
    ) -> Result<Self> {
        if cores.is_none() && prefill.is_none() {
            return Self::diagnostic_start(dir, true);
        }
        Self::load_inner(dir, cores, prefill, &[], None)
    }
    /// Exercise measured overlap even when extra fast cores are available.
    #[doc(hidden)]
    pub fn diagnostic_single_pool(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, None, None, &[], None)
    }
    fn load_inner(
        dir: &Path,
        cores: Option<&[usize]>,
        prefill: Option<usize>,
        decoder_cpus: &[usize],
        auto_groups: Option<&[Vec<usize>]>,
    ) -> Result<Self> {
        if !cfg!(target_endian = "little") {
            return fail("Qwen requires little-endian");
        }
        let ids = if let Some(ids) = cores {
            if ids.is_empty()
                || ids.len() > 128
                || ids
                    .iter()
                    .enumerate()
                    .any(|(i, &cpu)| !cores::valid(cpu) || ids[..i].contains(&cpu))
            {
                return fail("empty, duplicate, or unavailable core IDs");
            }
            ids.to_vec()
        } else {
            cores::discover()
        };
        #[cfg(any(target_os = "linux", windows))]
        let groups = if cores.is_none() {
            cores::sibling_groups(&ids)
        } else {
            ids.iter().map(|&id| vec![id]).collect()
        };
        #[cfg(not(any(target_os = "linux", windows)))]
        let groups: Vec<_> = ids.iter().map(|&id| vec![id]).collect();
        let lead = auto_groups.unwrap_or(&groups)[0].clone();
        let dir = io(dir.canonicalize(), dir)?;
        let weights = archive::open(&dir, false)?;
        let (config, tok) = archive::assets(&dir)?;
        #[cfg(target_os = "macos")]
        let _ = auto_groups;
        #[cfg(target_os = "macos")]
        let pool = if let Some(n) = prefill {
            if n < ids.len() || n > 128 {
                return fail("SPEED_PRE must be >= decode width and <=128");
            }
            Pool::create(&(0..n).collect::<Vec<_>>(), true, ids.len())?
        } else if !decoder_cpus.is_empty() {
            Pool::create(&[ids.as_slice(), decoder_cpus].concat(), true, ids.len())?
        } else if cores.is_none() {
            Pool::default_apple(&ids)?
        } else {
            Pool::for_engine(&ids)?
        };
        #[cfg(not(target_os = "macos"))]
        let helper_width = if cores.is_none() && prefill.is_none() && decoder_cpus.is_empty() {
            cores::helper_width(&ids)
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let pool = if let Some(count) = prefill.or(helper_width) {
            #[cfg(any(target_os = "linux", windows))]
            {
                if cores.is_some() || count < ids.len() || count > 128 {
                    return fail("SPEED_PRE requires auto placement and width in decode..=128");
                }
                let (base, helpers) = cores::request(None, count - ids.len());
                if base != ids || base.len() + helpers.len() != count {
                    return fail("not enough allowed physical cores for SPEED_PRE");
                }
                let cpus = [base, helpers].concat();
                let groups = cores::sibling_groups(&cpus);
                let mut pool = Pool::create_placed(
                    &cpus,
                    true,
                    ids.len(),
                    cores::quota_bound(),
                    Some(&groups),
                )?;
                pool.measure_prompt();
                pool
            }
            #[cfg(not(any(target_os = "linux", windows)))]
            return fail("SPEED_PRE not supported");
        } else if let Some(groups) = auto_groups {
            let all = [ids.as_slice(), decoder_cpus].concat();
            Pool::create_placed(&all, true, ids.len(), cores::quota_bound(), Some(groups))?
        } else if !decoder_cpus.is_empty() {
            Pool::create(&[ids.as_slice(), decoder_cpus].concat(), true, ids.len())?
        } else {
            #[cfg(any(windows, target_os = "linux"))]
            if cores.is_none() {
                Pool::create_placed(&ids, true, ids.len(), cores::quota_bound(), Some(&groups))?
            } else {
                Pool::for_engine(&ids)?
            }
            #[cfg(not(any(windows, target_os = "linux")))]
            Pool::for_engine(&ids)?
        };
        let calibrate = cfg!(any(
            all(target_os = "macos", target_arch = "aarch64"),
            all(any(windows, target_os = "linux"), target_arch = "x86_64")
        )) && cores.is_none()
            && prefill.is_none()
            && decoder_cpus.is_empty()
            && groups.len() >= 2
            && !cores::quota_bound();
        let _guard = cores::bind_group(&lead);
        let voc = Voc::archived(&pool, &weights, &archive::codec()?);
        let model = Model::from_parts(&pool, config, weights, tok, Prec::Q4, Prec::Q4, None);
        Ok(Self {
            pool,
            split: 0,
            auto: calibrate.then(overlap::Plan::default),
            groups,
            mode: Mode::Fast,
            parallel_decoder: None,
            adapt_start: false,
            narrow_frames: 0,
            lead,
            model,
            voc,
            dir,
            max: 500,
            profile: [0.; 4],
        })
    }
    #[doc(hidden)]
    pub fn diagnostic_split(&mut self, decoder: usize) -> Result<()> {
        if self.parallel_decoder.is_some() || decoder > self.groups.len() / 2 {
            return fail("invalid split");
        }
        self.split = decoder;
        self.auto = None;
        Ok(())
    }
    #[doc(hidden)]
    pub fn diagnostic_auto(&mut self) -> Result<()> {
        if self.parallel_decoder.is_some() {
            return fail("explicit decoder cannot also use the model cores");
        }
        self.split = 0;
        self.auto = Some(overlap::Plan::default());
        Ok(())
    }
    #[doc(hidden)]
    pub fn diagnostic_selected(&self) -> Option<usize> {
        if let Some(plan) = &self.auto {
            plan.width()
        } else {
            Some(self.split)
        }
    }
    pub fn set_max_frames(&mut self, n: usize) -> Result<()> {
        if !(1..=4096).contains(&n) {
            return fail("max frames must be 1..=4096");
        }
        self.max = n;
        Ok(())
    }
    fn tokens(&self, s: &str) -> Result<Vec<usize>> {
        if s.trim().is_empty() {
            return fail("text cannot be empty");
        }
        if s.len() > 16384 {
            return fail("text exceeds 16384 bytes");
        }
        let tokens = self.model.tok.try_encode(s)?;
        if tokens.is_empty() || tokens.len() >= 1024 {
            return fail("expected 1 to 1023 text tokens");
        }
        Ok(tokens)
    }
    /// Mono waveform, normalized to approximately [-1,1]. ICL needs the actual
    /// recording's transcript. Encoder archive is only opened for this call.
    pub fn clone_voice(&mut self, samples: &[f32], rate: u32, transcript: &str) -> Result<Vec<u8>> {
        let rate = rate as usize;
        if !(8000..=192000).contains(&rate) || samples.len() < rate / 4 || samples.len() > 60 * rate
        {
            return fail("reference must be 0.25–60 s at 8–192 kHz");
        }
        if samples.iter().any(|x| !x.is_finite() || x.abs() > 4.)
            || !samples.iter().any(|x| x.abs() > 1e-5)
        {
            return fail("reference is silent or contains invalid samples");
        }
        let text = transcript.trim();
        let tokens = self.tokens(text)?;
        let _guard = cores::bind_group(&self.lead);
        let weights = archive::open(&self.dir, true)?;
        let audio = crate::encode::resample(samples.to_vec(), rate);
        let speaker = crate::encode::speaker(&self.pool, &weights, &audio);
        let codes = crate::encode::codes_with(&self.pool, &weights, archive::codec()?, &audio);
        if !speaker.iter().all(|v| v.is_finite()) {
            return fail("invalid speaker embedding");
        }
        serde_json::to_vec(&json!({"text":text,"tokens":tokens,"codes":codes,"speaker":speaker}))
            .map_err(|e| e.to_string())
    }
    /// Load either native or original torch-exported JSON. Cache is optional;
    /// the first request with a new voice warms the complete original decoder.
    pub fn voice(&mut self, json: &[u8], lang: &str, cache: Option<&Path>) -> Result<Voice> {
        let language = language(lang)?;
        if json.len() > 2 << 20 {
            return fail("voice file exceeds 2 MiB");
        }
        let mut data: Value =
            serde_json::from_slice(json).map_err(|e| format!("voice JSON: {e}"))?;
        let text = data
            .get("text")
            .and_then(Value::as_str)
            .ok_or("missing reference text")?
            .to_string();
        let tokens = self.tokens(&text)?;
        if let Some(old) = data.get("tokens")
            && old != &json!(tokens)
        {
            return fail("transcript tokens do not match tokenizer");
        }
        let speaker: Vec<f32> =
            serde_json::from_value(data.get_mut("speaker").ok_or("missing speaker")?.take())
                .map_err(|e| e.to_string())?;
        let codes: Vec<model::Frame> =
            serde_json::from_value(data.get_mut("codes").ok_or("missing codes")?.take())
                .map_err(|e| e.to_string())?;
        if speaker.len() != 2048 || speaker.iter().any(|v| !v.is_finite() || v.abs() > 1000.) {
            return fail("expected 2048 finite speaker values");
        }
        if codes.is_empty() || codes.len() > 750 || codes.iter().flatten().any(|&v| v >= 2048) {
            return fail("invalid reference codes; expected 1–750 frames of 16 indices below 2048");
        }
        let v = model::Voice {
            codes,
            speaker,
            text,
            tokens,
        };
        let _guard = cores::bind_group(&self.lead);
        let path = cache.map(|dir| cache::path(dir, json, &language));
        let saved = path
            .as_deref()
            .and_then(|f| cache::read(self, f, v.codes.len()));
        let (prefix, decoder) = match saved {
            Some((prefix, state)) => (Some(prefix), Some(state)),
            None => (None, None),
        };
        let style = Style {
            language,
            ..Style::default()
        };
        let prompt = self
            .model
            .make_prompt(&self.pool, &v, None, Layout::Full, &style, prefix);
        let warm = decoder.is_some();
        let state = decoder.unwrap_or_else(|| {
            let mut state = State::default();
            for frames in v.codes.chunks(4) {
                self.voc.decode(&self.pool, &mut state, frames);
            }
            state
        });
        let voice = Voice { state, prompt };
        if !warm && let Some(path) = path {
            cache::store(&path, &voice)?
        }
        Ok(voice)
    }
    pub fn say(
        &mut self,
        voice: &Voice,
        text: &str,
        seed: u64,
        stop: &AtomicBool,
        sink: &mut dyn FnMut(&[f32]),
    ) -> Result<Stats> {
        self.render(voice, text, seed, stop, sink, false, self.max)
    }
    /// Only call this for the first piece. No trimming at sentence boundaries.
    pub fn say_trimmed(
        &mut self,
        voice: &Voice,
        text: &str,
        seed: u64,
        stop: &AtomicBool,
        sink: &mut dyn FnMut(&[f32]),
    ) -> Result<Stats> {
        self.render(voice, text, seed, stop, sink, true, self.max)
    }
    fn render(
        &mut self,
        voice: &Voice,
        text: &str,
        seed: u64,
        cancel: &AtomicBool,
        sink: &mut dyn FnMut(&[f32]),
        trim: bool,
        max: usize,
    ) -> Result<Stats> {
        let start = Instant::now();
        self.profile = [0.; 4];
        let stop = || cancel.load(Ordering::Acquire);
        if stop() {
            return Ok(Stats {
                cancelled: true,
                ..Stats::default()
            });
        }
        self.tokens(text)?;
        let _guard = cores::bind_group(&self.lead);
        let mut state = voice.state.clone();
        let mut first = None;
        let end = std::cell::Cell::new(0.);
        let try_split = self.diagnostic_selected() != Some(0);
        let mut gate = batch::Gate::new(trim);
        let compact = AtomicBool::new(false);
        let adaptive = self.adapt_start.then_some(&compact);
        let mut rate = self.adapt_start.then(|| start::Rate::new(trim));
        let mut play = |pcm: &[f32], last: bool| {
            if !stop() {
                gate.pass(pcm, last, |active| {
                    let elapsed = start.elapsed();
                    first.get_or_insert(elapsed);
                    if try_split {
                        end.set(
                            elapsed.as_secs_f64().max(end.get()) + active.len() as f64 / 24000.,
                        );
                    }
                    sink(active);
                    if let Some(rate) = &mut rate {
                        compact.store(rate.accept(start.elapsed(), active), Ordering::Relaxed);
                    }
                });
            }
        };
        let (mut decoder, mut front) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut decode = |pool: &Pool, frame| {
            let t = Instant::now();
            let (pcm, f) = self.voc.decode(pool, &mut state, &[frame]);
            decoder += t.elapsed();
            front += f;
            play(&pcm, false)
        };
        self.narrow_frames = 0;
        let timing = if try_split {
            overlap::run(
                &self.model,
                &self.voc,
                &self.pool,
                &self.groups,
                self.split,
                self.auto.as_mut(),
                state,
                &voice.prompt,
                text,
                seed,
                max,
                &stop,
                &|| end.get() - start.elapsed().as_secs_f64(),
                &mut play,
                &mut decoder,
                &mut front,
            )?
        } else if let Some((pool, lead)) = &self.parallel_decoder {
            let model = &mut self.model;
            let generator = &mut self.pool;
            let model_lead = &self.lead;
            std::thread::scope(|scope| {
                // No queue. The next frame is computed while this one plays.
                // The receiver is local to this closure, so even a panicking
                // sink disconnects it *before* scope joins the producer.
                let (tx, rx) = std::sync::mpsc::sync_channel(0);
                let handle = std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let _guard = cores::bind_group(model_lead);
                        let disconnected = std::cell::Cell::new(false);
                        let generator = &*generator;
                        let mut width = None;
                        model.interruptible(
                            generator,
                            &voice.prompt,
                            text,
                            seed,
                            max,
                            &|| stop() || disconnected.get(),
                            |frame| {
                                if tx.send(frame).is_err() {
                                    disconnected.set(true)
                                } else if let Some(flag) = adaptive {
                                    start::set(generator, &mut width, flag.load(Ordering::Relaxed));
                                }
                            },
                        )
                    })
                    .map_err(|e| e.to_string())?;
                let _guard = cores::bind_group(lead);
                let mut delivered = 0;
                let mut width = None;
                for frame in rx {
                    if stop() {
                        break;
                    }
                    decode(pool, frame);
                    delivered += 1;
                    if let Some(flag) = adaptive {
                        self.narrow_frames += usize::from(width.is_some());
                        start::set(pool, &mut width, flag.load(Ordering::Relaxed));
                    }
                    if stop() {
                        break;
                    }
                }
                let mut timing = handle
                    .join()
                    .map_err(|_| "model producer panicked".to_string())?;
                // A cancellation from the sink can discard a frame whose
                // hand-off was already blocked, or race a speculative EOS.
                timing.frames = delivered;
                timing.stopped &= !stop();
                Ok::<_, String>(timing)
            })?
        } else {
            self.model
                .interruptible(&self.pool, &voice.prompt, text, seed, max, &stop, |frame| {
                    decode(&self.pool, frame)
                })
        };
        play(&[], true);
        self.profile = [timing.talk, timing.cp, decoder, front]
            .map(|d| d.as_secs_f64() * 1000. / timing.frames.max(1) as f64);
        let cancelled = stop();
        Ok(Stats {
            frames: timing.frames,
            stopped: timing.stopped,
            cancelled,
            hit_max: !cancelled && !timing.stopped && timing.frames == max,
            prefill_ms: timing.prefill.as_secs_f64() * 1000.,
            first_ms: first.unwrap_or_default().as_secs_f64() * 1000.,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.,
        })
    }
}
