//! The inference behind the speech server: text to speech (Supertonic 3) and speech to text (Parakeet TDT 0.6B v3).
//!
//! Or speech to text with TinyASR, in one chosen language (`SPOKEN`, `load_spoken`).
//!
//! The server knows only this file: `MODELS` (what to download), `load_tts`, `load_stt` and the two traits. It splits
//! text into sentences, puts the pause between them, serializes requests, and decides when models load and unload.
//! An implementation does one sentence or one utterance at a time, as fast as it can.

use anyhow::Result;
use std::path::Path;
use std::sync::atomic::AtomicBool;

/// Ends a test that was not given what it needs (environment variables), so that all can be run together.
#[cfg(test)]
macro_rules! needs {
    ($($name:literal),+) => { $(if std::env::var_os($name).is_none() { println!("skipped: needs {}", $name); return; })+ };
}

mod features;
mod gguf;
mod matrix;
mod models;
mod nn;
mod onnx;
mod parakeet;
mod pool;
mod simd;
mod supertonic;
mod text;
mod tiny;
mod turn;

pub use tiny::{load as load_spoken, Spoken, SPOKEN};

/// One sentence to say.
pub struct Sentence<'a> {
    /// Never empty; as the person or agent wrote it (the engine normalizes it).
    pub text: &'a str,
    /// One of `VOICES`' ids.
    pub voice: &'a str,
    /// 0.5 to 2.0.
    pub speed: f32,
    /// One of `LANGUAGES`' codes.
    pub language: &'a str,
    /// Fixes the starting noise, for tests; `None` in service.
    pub seed: Option<u64>,
}

/// Takes a chunk of mono float samples (-1 to 1) at `SAMPLE_RATE`, in order. Called on the caller's thread.
pub type Sink<'a> = &'a mut dyn FnMut(&[f32]);

pub trait Tts: Send + Sync {
    /// Says `sentence` into `sink`, in one or more chunks as soon as each is ready: together exactly the sentence's
    /// audio, without a leading or trailing pause of the engine's own. Returns early, with `Ok`, soon after `stop` is
    /// set. Blocking. The server calls it from one thread at a time.
    fn say(&self, sentence: &Sentence, stop: &AtomicBool, sink: Sink) -> Result<()>;
}

/// What was heard, and how sure the recognizer was of it: of its words' parts on average, and of the least sure one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Said {
    pub text: String,
    pub sure: f32,
    pub least: f32,
}

pub trait Stt: Send + Sync {
    /// As `transcribe`, with how sure it is.
    fn hear(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<Said>>;

    /// The text of `samples` (16 kHz mono, -1 to 1; up to about 32 s), trimmed; empty when nothing was said. The same
    /// samples always give the same text (the server reuses a decode it made ahead). `None` soon after `stop` is set: a
    /// decode nobody needs any more. Blocking. The server calls it from several threads at once: serialize inside if
    /// that is faster.
    fn transcribe(&self, samples: &[f32], stop: &AtomicBool) -> Result<Option<String>>;
}

/// Hears whether somebody who has just fallen silent has finished, or only pauses.
pub trait Ends: Send + Sync {
    /// How sure it is that they have finished, 0 to 1. `samples`: all of the utterance so far, its silence at the end
    /// included; `heard`: a new one for each utterance, given back with more of the same samples each time, so that
    /// only what is new is computed. Blocking, a few milliseconds.
    fn finished(&self, heard: &mut Heard, samples: &[f32]) -> f32;
}

pub use turn::Heard;

/// The output rate of `Tts::say`.
pub const SAMPLE_RATE: u32 = 44_100;

/// Loads the voice from `dir`, the folder `MODELS` were downloaded into. Ready for a fast first sentence on return
/// (warmed up). Dropping the value gives all of its memory back.
pub fn load_tts(dir: &Path) -> Result<Box<dyn Tts>> {
    let tts = supertonic::Supertonic::load(dir)?;
    tts.warm_up();
    Ok(Box::new(tts))
}

/// Loads the recognizer from `dir`, as `load_tts`.
pub fn load_stt(dir: &Path) -> Result<Box<dyn Stt>> {
    let stt = parakeet::Parakeet::load(dir)?;
    stt.transcribe(&vec![0.0; 16_000], &AtomicBool::new(false));
    Ok(Box::new(stt))
}

/// Loads what hears the end of a turn from `dir`, as `load_tts`.
pub fn load_ends(dir: &Path) -> Result<Box<dyn Ends>> {
    let ends = turn::Nano::load(dir)?;
    ends.finished(&mut Heard::default(), &[0.0; 16_000]);
    Ok(Box::new(ends))
}

/// A file an engine needs, downloaded once.
pub struct ModelFile {
    /// Its path below the model folder, with `/`.
    pub path: &'static str,
    /// Where it comes from: https, pinned to a commit, a server that answers `Range`.
    pub url: &'static str,
    pub size: u64,
    /// Lowercase hex.
    pub sha256: &'static str,
}

/// Every file `load_tts` and `load_stt` read.
pub const MODELS: &[ModelFile] = models::MODELS;

/// The file `load_ends` reads.
pub const ENDS: &[ModelFile] = models::ENDS;

/// Paths below the model folder of files only earlier versions read: to delete once `MODELS` are there.
pub const RETIRED: &[&str] = models::RETIRED;

/// Voice id and display name, the default first. Clients see `supertonic-<id>`.
pub const VOICES: &[(&str, &str)] = &[
    ("F1", "Female 1"), ("F2", "Female 2"), ("F3", "Female 3"), ("F4", "Female 4"), ("F5", "Female 5"),
    ("M1", "Male 1"), ("M2", "Male 2"), ("M3", "Male 3"), ("M4", "Male 4"), ("M5", "Male 5"),
];

/// Supertonic 3's languages with their own names, the default first.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"), ("ar", "العربية"), ("bg", "Български"), ("cs", "Čeština"), ("da", "Dansk"), ("de", "Deutsch"),
    ("el", "Ελληνικά"), ("es", "Español"), ("et", "Eesti"), ("fi", "Suomi"), ("fr", "Français"), ("hi", "हिन्दी"),
    ("hr", "Hrvatski"), ("hu", "Magyar"), ("id", "Bahasa Indonesia"), ("it", "Italiano"), ("ja", "日本語"),
    ("ko", "한국어"), ("lt", "Lietuvių"), ("lv", "Latviešu"), ("nl", "Nederlands"), ("pl", "Polski"),
    ("pt", "Português"), ("ro", "Română"), ("ru", "Русский"), ("sk", "Slovenčina"), ("sl", "Slovenščina"),
    ("sv", "Svenska"), ("tr", "Türkçe"), ("uk", "Українська"), ("vi", "Tiếng Việt"),
];
