//! Qwen: Qwen3-TTS 1.7B (`crates/qwen`), beside Supertonic's. It has no voice of its own: each is made from
//! a recording and what is said in it. Some come with this program (`PREMADE`), others are made here and stay on this
//! machine (`Voices`).
//!
//! It says two or three sentences better than one, and starts to speak long before they are done: text goes to it in
//! `pieces`. It makes speech about twice as fast as it is spoken on a fast PC, and not at all fast enough on many other
//! machines: `Speed` is measured once, on this one, before anybody is offered it.

use crate::text::sentences;
use crate::premade::{premade, PREMADE};
use anyhow::{anyhow, bail, ensure, Context, Result};
use qwen_engine::engine::{self, Engine, Mode, Support, Voice};
use serde_json::{json, Value};
use speech_engine::ModelFile;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

pub const ENGINE: &str = "qwen";
pub const NAME: &str = "Qwen3-TTS";
pub const SAMPLE_RATE: u32 = 24_000;
/// What the ids of its voices begin with.
pub const PREFIX: &str = "qwen-";

/// Its languages with their own names, the default first.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("en", "English"), ("de", "Deutsch"), ("es", "Español"), ("fr", "Français"), ("it", "Italiano"), ("ja", "日本語"),
    ("ko", "한국어"), ("pt", "Português"), ("ru", "Русский"), ("zh", "中文"),
];

/// How much of a text is said in one go.
pub const PIECE_SENTENCES: usize = 3;
pub const PIECE_CHARS: usize = 320;
/// The same take of the same text each time.
const SEED: u64 = 1;
/// The most pieces made together.
pub const TOGETHER: usize = 4;
/// Frames of 80 ms.
const FRAMES_A_SECOND: f64 = 12.5;
/// Seconds of computing for a second of speech above which it could not keep up: the next piece needs time to begin.
const TOO_SLOW: f64 = 0.8;
/// How often a machine is tried before it is called too slow.
const ROUNDS: usize = 6;

/// A recording's length in seconds.
pub const RECORDING: std::ops::RangeInclusive<f32> = 5.0..=30.5;
const MAX_NAME: usize = 60;
const MAX_TRANSCRIPT: usize = 1000;

/// Its files: made of Qwen's by `crates/qwen`'s converter, in a repository of our own, pinned to
/// a commit.
macro_rules! file {
    ($path:literal, $size:literal, $sha256:literal) => {
        ModelFile { path: $path, size: $size, sha256: $sha256,
            url: concat!("https://huggingface.co/badlogicgames/Qwen3-TTS-12Hz-1.7B-Base-CPU-Q4/resolve/", "b571cb302ab28e79dc6caf120653bcc3862066e6", "/", $path) }
    };
}
const FILES: &[ModelFile] = &[
    file!("config.json", 4464, "45b3876bfe8b4358ed440fe84aa98961d9959f58ee8ba626e17dc3de0f9c421e"),
    file!("vocab.json", 2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    file!("merges.txt", 1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    file!("clone.qwen", 214205248, "7598060622ab574e49c84f56d0e593044de2ec0d6db0c4986095ee86099e0c06"),
    file!("model.qwen", 1798490240, "2356186c5159c0b9890e57c39ced4208ae182e43c998641fb586ec1ec005f60e"),
];

/// `FILES`; from `VOICE_QWEN_SOURCE` instead, an address with the same files, where somebody set it: a copy nearer by, or
/// a test's. What comes is checked all the same.
pub fn files() -> Vec<&'static ModelFile> {
    let source = std::env::var("VOICE_QWEN_SOURCE").unwrap_or_default();
    FILES
        .iter()
        .map(|file| match source.trim_end_matches('/') {
            "" => file,
            source => &*Box::leak(Box::new(ModelFile { url: format!("{source}/{}", file.path).leak(), ..*file })),
        })
        .collect()
}

/// Whether it can run here at a speed worth trying.
pub fn supported() -> bool {
    engine::supported() == Support::Fast
}

/// `text` as it is said: whole sentences, up to `PIECE_SENTENCES` and `PIECE_CHARS` together; a longer sentence is cut
/// at a comma, else between words.
pub fn pieces(text: &str) -> Vec<String> {
    let mut out: Vec<(usize, String)> = vec![];
    for sentence in sentences(text).iter().flat_map(|sentence| wide_sentences(sentence)) {
        for part in cut(&sentence) {
            let length = part.chars().count();
            match out.last_mut() {
                Some((count, piece)) if *count < PIECE_SENTENCES && piece.chars().count() + 1 + length <= PIECE_CHARS => {
                    *count += 1;
                    piece.push(' ');
                    piece.push_str(&part);
                }
                _ => out.push((1, part)),
            }
        }
    }
    out.into_iter().map(|(_, piece)| piece).collect()
}

/// Chinese and Japanese end sentences without a space after them.
fn wide_sentences(text: &str) -> Vec<String> {
    text.split_inclusive(['。', '！', '？']).map(|part| part.trim().to_string()).filter(|part| !part.is_empty()).collect()
}

fn cut(sentence: &str) -> Vec<String> {
    let mut out = vec![];
    let mut rest = sentence;
    while let Some((limit, _)) = rest.char_indices().nth(PIECE_CHARS) {
        let head = &rest[..limit];
        // Not so early that a few words stand alone.
        let after = |at: usize| at > limit / 3;
        let comma = head.rmatch_indices([',', ';', ':', '，', '、', '；']).map(|(at, mark)| at + mark.len()).find(|at| after(*at));
        let end = comma.or_else(|| head.rfind(char::is_whitespace).filter(|at| after(*at))).unwrap_or(limit);
        out.push(rest[..end].trim().to_string());
        rest = rest[end..].trim_start();
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

/// A recording to try the engine with where there is none: 10 s of a hum that rises and falls as speech does, and words it
/// might be. What comes of it is thrown away; how long it takes doesn't depend on what is said.
pub fn stand_in() -> (Vec<f32>, &'static str) {
    let rate = SAMPLE_RATE as f32;
    let mut phase = 0.0f32;
    let samples = (0..SAMPLE_RATE * 10)
        .map(|n| {
            let t = n as f32 / rate;
            let syllable = (t * 4.0 * std::f32::consts::PI).sin().max(0.0).powf(0.6);
            phase += std::f32::consts::TAU * (130.0 + 25.0 * (t * 2.1).sin()) / rate;
            let open = 0.5 + 0.5 * (t * 7.3).sin();
            let voice: f32 = (1..24).map(|k| (phase * k as f32).sin() / k as f32 * (1.0 - open * (k as f32 / 24.0))).sum();
            0.15 * syllable * voice
        })
        .collect();
    (samples, "The weather was fine this morning, so I walked along the river to the market. I bought bread, apples and cheese.")
}

/// The most frames `text` may take: speech that never ends is cut, far beyond what the slowest speaker needs.
fn most_frames(text: &str) -> usize {
    let length: f64 = text.chars().map(|c| if ('\u{2e80}'..'\u{fb00}').contains(&c) { 5.0 } else if c.is_ascii_digit() { 6.0 } else { 2.2 }).sum();
    (40.0 + length).min(1000.0) as usize
}

/// How fast it is here: seconds of computing for a second of speech, and until the first sound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speed {
    pub factor: f64,
    pub first: f64,
    /// Somebody wants them although it is too slow: it was only busy, or gaps are fine with them.
    pub accepted: bool,
}

impl Speed {
    pub fn enough(&self) -> bool {
        self.accepted || self.factor <= TOO_SLOW
    }

    /// As measured before with the files in `dir`.
    pub fn read(dir: &Path) -> Option<Speed> {
        let kept: Value = serde_json::from_slice(&fs::read(dir.join("speed.json")).ok()?).ok()?;
        Some(Speed { factor: kept["factor"].as_f64()?, first: kept["first"].as_f64()?, accepted: kept["accepted"] == true })
    }

    pub fn write(&self, dir: &Path) -> Result<()> {
        Ok(fs::write(dir.join("speed.json"), json!({ "factor": self.factor, "first": self.first, "accepted": self.accepted }).to_string())?)
    }
}

/// What the server needs of the engine, so that tests can do without the model.
pub trait Natural: Send {
    /// Makes `voice` ready to speak `language`: the first time takes a second or two.
    fn prepare(&mut self, voice: &str, language: &str) -> Result<()>;
    /// Says up to `TOGETHER` pieces, each into `sink` with its index, in order; made together where `heard`, how long what was
    /// said before is still heard, allows it: that takes less work for each. The first one starts without the silence it
    /// begins with when nothing is heard before it. Ends within a frame or two of `stop`.
    fn say(&mut self, voice: &str, language: &str, pieces: &[&str], heard: Duration, stop: &AtomicBool, sink: &mut dyn FnMut(usize, &[f32])) -> Result<()>;
    /// A voice's file, from `samples` (mono, `rate`) of somebody saying `text`.
    fn learn(&mut self, samples: &[f32], rate: u32, text: &str) -> Result<Vec<u8>>;
    /// Lets go of what is ready of a voice that is gone.
    fn forget(&mut self, voice: &str);
    /// How fast it speaks as the voice in `file`.
    fn measure(&mut self, file: &[u8]) -> Result<Speed>;
}

/// `Natural` with the model in `dir`.
pub struct Qwen {
    engine: Engine,
    voices: Voices,
    /// What of a voice can be made again.
    cache: PathBuf,
    /// The voices made ready, by id, language and their file, the last used last.
    ready: Vec<((String, String, u64), Voice)>,
}

/// How many voices stay ready, each in one language: some 40 MB each.
const READY: usize = 3;
/// How many of them the disk keeps.
const KEPT: usize = 12;
/// The folder of `Qwen::cache`, beside the model.
const CACHE: &str = "ready";

/// Deletes what was made ready of every voice, for one that is gone: its files don't say whose they are.
fn forget_ready(cache: &Path) {
    for entry in fs::read_dir(cache).into_iter().flatten().flatten() {
        if let Err(error) = fs::remove_file(entry.path()) {
            eprintln!("speech: deleting what was ready of a voice: {error}");
        }
    }
}

/// Keeps what was made ready last: some 20 MB each.
fn prune(cache: &Path) {
    let mut all: Vec<_> =
        fs::read_dir(cache).into_iter().flatten().flatten().filter_map(|entry| Some((entry.metadata().ok()?.modified().ok()?, entry.path()))).collect();
    all.sort();
    for (_, path) in all.iter().rev().skip(KEPT) {
        let _ = fs::remove_file(path);
    }
}

/// `forget_ready` where the model isn't loaded.
pub fn forget_all(dir: &Path) {
    forget_ready(&dir.join(CACHE));
}

fn engine_error(error: String) -> anyhow::Error {
    anyhow!("{NAME}: {error}")
}

impl Qwen {
    pub fn load(dir: &Path, voices: Voices) -> Result<Self> {
        let cache = dir.join(CACHE);
        private_folder(&cache)?;
        Ok(Qwen { engine: Engine::load(dir, None).map_err(engine_error)?, voices, cache, ready: vec![] })
    }
}

impl Natural for Qwen {
    fn prepare(&mut self, voice: &str, language: &str) -> Result<()> {
        let file = self.voices.file(voice)?;
        // Its file may be another one since: a better recording.
        let hash = std::hash::BuildHasher::hash_one(&std::hash::BuildHasherDefault::<std::hash::DefaultHasher>::default(), &file);
        let key = (voice.to_string(), language.to_string(), hash);
        if let Some(at) = self.ready.iter().position(|(known, _)| *known == key) {
            let used = self.ready.remove(at);
            self.ready.push(used);
            return Ok(());
        }
        let made = self.engine.voice(&file, language, Some(&self.cache)).map_err(engine_error)?;
        prune(&self.cache);
        self.ready.push((key, made));
        if self.ready.len() > READY {
            self.ready.remove(0);
        }
        Ok(())
    }

    fn say(&mut self, voice: &str, language: &str, pieces: &[&str], heard: Duration, stop: &AtomicBool, sink: &mut dyn FnMut(usize, &[f32])) -> Result<()> {
        self.prepare(voice, language)?;
        let Qwen { engine, ready, .. } = self;
        let (_, voice) = ready.last().context("a voice")?;
        let requests: Vec<(&str, u64, usize)> = pieces.iter().map(|text| (*text, SEED, most_frames(text))).collect();
        // On its battery a machine takes half its cores for what is made well ahead; the first sound is as fast as ever.
        if heard.is_zero() {
            engine.set_mode(if crate::power::saving() { Mode::Balanced } else { Mode::Fast });
        }
        let stats = if heard.is_zero() {
            engine.say_batch(voice, &requests, true, stop, sink)
        } else {
            engine.say_batch_with_lead(voice, &requests, heard, stop, sink)
        }
        .map_err(engine_error)?;
        for (piece, text) in stats.pieces.iter().zip(pieces).filter(|(piece, _)| piece.hit_max) {
            // Never the text: it is somebody's conversation.
            eprintln!("speech: {NAME} did not end by itself after {} frames for {} characters", piece.frames, text.chars().count());
        }
        Ok(())
    }

    fn learn(&mut self, samples: &[f32], rate: u32, text: &str) -> Result<Vec<u8>> {
        self.engine.clone_voice(samples, rate, text).map_err(engine_error)
    }

    fn forget(&mut self, voice: &str) {
        self.ready.retain(|((known, ..), _)| known != voice);
        forget_ready(&self.cache);
    }

    fn measure(&mut self, file: &[u8]) -> Result<Speed> {
        let voice = self.engine.voice(file, "en", None).map_err(engine_error)?;
        self.engine.set_max_frames(100).map_err(engine_error)?;
        let text = "This is a test of how fast this computer can speak, and it takes only a few seconds to find out.";
        let mut best: Option<Speed> = None;
        for round in 0..ROUNDS {
            let stats = self.engine.say(&voice, text, SEED + round as u64, &AtomicBool::new(false), &mut |_| {}).map_err(engine_error)?;
            if stats.frames < 25 {
                continue; // too short to say anything about
            }
            let spoken = (stats.frames - 1) as f64 / FRAMES_A_SECOND;
            let speed = Speed { factor: (stats.elapsed_ms - stats.first_ms) / 1000.0 / spoken, first: stats.first_ms / 1000.0, accepted: false };
            let better = best.is_none_or(|best| speed.factor < best.factor);
            if better {
                best = Some(speed);
            }
            // The first one finds nothing in the processor's caches.
            if round > 0 && best.is_some_and(|best| best.enough()) {
                break;
            }
            // Too slow: maybe only because the machine is at something else just now.
            if round > 0 {
                std::thread::sleep(std::time::Duration::from_secs(3));
            }
        }
        best.context("a speed")
    }
}

/// A voice made from a recording.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    pub id: String,
    pub name: String,
    /// Made on this machine, not one of `PREMADE`: it can be deleted.
    pub here: bool,
    /// The language of its recording, where that is known.
    pub language: Option<&'static str>,
}

/// The voices made on this machine: for each `<id>.voice`, what the engine needs of the recording (never the recording
/// itself), and `<id>.json`, its name. Only this user of the machine can read them.
#[derive(Clone)]
pub struct Voices {
    dir: PathBuf,
}

/// Whether `id` may be one of `Voices`': nothing else reaches a path.
pub fn voice_id(id: &str) -> bool {
    id.strip_prefix(PREFIX).is_some_and(|rest| (1..=40).contains(&rest.len()) && rest.bytes().all(|b| b.is_ascii_alphanumeric()))
}

impl Voices {
    pub fn new(dir: PathBuf) -> Self {
        Voices { dir }
    }

    /// `PREMADE`, then those made here by name.
    pub fn all(&self) -> Vec<Made> {
        let premade = PREMADE.iter().map(|voice| Made { id: voice.id.clone(), name: voice.name.clone(), here: false, language: Some(voice.language) });
        premade.chain(self.made()).collect()
    }

    fn made(&self) -> Vec<Made> {
        let Ok(entries) = fs::read_dir(&self.dir) else { return vec![] };
        let mut all: Vec<Made> = entries
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                let id = path.file_name()?.to_str()?.strip_suffix(".json")?.to_string();
                if !voice_id(&id) || !self.path(&id, "voice").exists() {
                    return None;
                }
                let kept: Value = serde_json::from_slice(&fs::read(&path).ok()?).ok()?;
                Some(Made { id, name: kept["name"].as_str()?.to_string(), here: true, language: None })
            })
            .collect();
        all.sort_by(|a, b| (&a.name, &a.id).cmp(&(&b.name, &b.id)));
        all
    }

    fn path(&self, id: &str, end: &str) -> PathBuf {
        self.dir.join(format!("{id}.{end}"))
    }

    pub fn has(&self, id: &str) -> bool {
        premade(id).is_some() || (voice_id(id) && self.path(id, "voice").exists() && self.path(id, "json").exists())
    }

    fn file(&self, id: &str) -> Result<Vec<u8>> {
        if let Some(voice) = premade(id) {
            // A newer one in the voices' folder comes first: a voice is made better without another program.
            let newer = self.dir.join("premade").join(format!("{id}.json"));
            return Ok(fs::read(newer).unwrap_or_else(|_| voice.file()));
        }
        ensure!(voice_id(id), "unknown voice {id}");
        fs::read(self.path(id, "voice")).map_err(|_| anyhow!("the voice {id} is no longer there"))
    }

    pub fn add(&self, name: &str, file: &[u8]) -> Result<Made> {
        private_folder(&self.dir)?;
        let id = format!("{PREFIX}{}", random_name()?);
        // The name last: a voice without one isn't listed.
        private_file(&self.path(&id, "voice"), file)?;
        private_file(&self.path(&id, "json"), json!({ "name": name }).to_string().as_bytes())?;
        Ok(Made { id, name: name.to_string(), here: true, language: None })
    }

    /// Whether it was there.
    pub fn remove(&self, id: &str) -> Result<bool> {
        if !voice_id(id) {
            return Ok(false);
        }
        let mut found = false;
        for end in ["json", "voice"] {
            match fs::remove_file(self.path(id, end)) {
                Ok(()) => found = true,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => bail!("deleting the voice: {error}"),
            }
        }
        Ok(found)
    }
}

/// The language `voice` was recorded in, where that is known.
pub fn recorded_in(voice: &str) -> Option<&'static str> {
    premade(voice).map(|voice| voice.language)
}

fn random_name() -> Result<String> {
    let mut bytes = [0; 12];
    getrandom::fill(&mut bytes).map_err(|error| anyhow!("no random numbers: {error}"))?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

fn private_folder(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    #[cfg(unix)]
    fs::set_permissions(dir, std::os::unix::fs::PermissionsExt::from_mode(0o700))?;
    Ok(())
}

fn private_file(path: &Path, content: &[u8]) -> Result<()> {
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path).context("keeping the voice")?;
    std::io::Write::write_all(&mut file, content).context("keeping the voice")?;
    Ok(())
}

/// A name and transcript as given, trimmed; what is wrong with them.
pub fn checked<'a>(name: &'a str, text: &'a str) -> Result<(&'a str, &'a str), String> {
    let (name, text) = (name.trim(), text.trim());
    if name.is_empty() || name.chars().count() > MAX_NAME || name.chars().any(char::is_control) {
        return Err(format!("name: 1-{MAX_NAME} characters"));
    }
    if text.is_empty() || text.chars().count() > MAX_TRANSCRIPT {
        return Err(format!("text: what is said in the recording, 1-{MAX_TRANSCRIPT} characters"));
    }
    Ok((name, text))
}

/// The samples (mono) and rate of a WAV file: 16, 24 or 32 bits, or 32-bit floats.
pub fn read_wav(data: &[u8]) -> Result<(Vec<f32>, u32), String> {
    const WRONG: &str = "not a WAV file this server reads (PCM of 16, 24 or 32 bits, or floats)";
    let word = |at: usize| data.get(at..at + 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize);
    let long = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    if data.get(..4) != Some(b"RIFF") || data.get(8..12) != Some(b"WAVE") {
        return Err(WRONG.into());
    }
    let mut format = None;
    let mut at = 12;
    while let (Some(name), Some(size)) = (data.get(at..at + 4), long(at + 4)) {
        let start = at + 8;
        if name == b"fmt " {
            let mut kind = word(start).ok_or(WRONG)?;
            if kind == 0xfffe {
                kind = word(start + 24).ok_or(WRONG)?; // the real one, in the longer header
            }
            format = Some((kind, word(start + 2).ok_or(WRONG)?, long(start + 4).ok_or(WRONG)?, word(start + 14).ok_or(WRONG)?));
        } else if name == b"data" {
            let (kind, channels, rate, bits) = format.ok_or(WRONG)?;
            if !(1..=8).contains(&channels) || !(8_000..=192_000).contains(&rate) {
                return Err(WRONG.into());
            }
            // A file written as a stream says more than there is.
            let body = &data[start..(start + size).min(data.len())];
            let samples: Vec<f32> = match (kind, bits) {
                (1, 16) => body.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect(),
                (1, 24) => body.chunks_exact(3).map(|b| i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2147483648.0).collect(),
                (1, 32) => body.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0).collect(),
                (3, 32) => body.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                _ => return Err(WRONG.into()),
            };
            if samples.iter().any(|sample| !sample.is_finite()) {
                return Err(WRONG.into());
            }
            return Ok((samples.chunks_exact(channels).map(|all| all.iter().sum::<f32>() / channels as f32).collect(), rate as u32));
        }
        at = start + size + size % 2;
    }
    Err(WRONG.into())
}

/// A recording to make a voice of, or to hear what it says: read, and as long as one may be.
pub fn recording(data: &[u8]) -> Result<(Vec<f32>, u32), String> {
    let (samples, rate) = read_wav(data)?;
    let seconds = samples.len() as f32 / rate as f32;
    if !RECORDING.contains(&seconds) {
        return Err(format!("the recording is {seconds:.1} s long: it must be 5 to 30 s"));
    }
    if samples.iter().fold(0f32, |most, sample| most.max(sample.abs())) < 0.01 {
        return Err("the recording is silent".into());
    }
    Ok((samples, rate))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn says_whole_sentences_together() {
        assert_eq!(pieces("Eins. Zwei! Drei? Vier."), ["Eins. Zwei! Drei?", "Vier."]);
        assert_eq!(pieces(" "), Vec::<String>::new());
        let long = format!("{}.", "wort ".repeat(50).trim());
        assert_eq!(pieces(&format!("{long} {long}")), [long.clone(), long], "together they would be too long");
        assert_eq!(pieces("你好。今天天气很好！我们走吧？好。"), ["你好。 今天天气很好！ 我们走吧？", "好。"]);
    }

    #[test]
    fn cuts_an_endless_sentence_at_a_comma_or_between_words() {
        let text = format!("{}, {}", "a".repeat(200), "b ".repeat(200).trim());
        let parts = pieces(&text);
        assert_eq!(parts[0], format!("{},", "a".repeat(200)));
        assert!(parts.iter().all(|part| part.chars().count() <= PIECE_CHARS));
        assert_eq!(parts.join(" "), text);
        let solid = "ü".repeat(700);
        assert_eq!(pieces(&solid).concat(), solid, "nothing is lost, and no character is cut");
    }

    #[test]
    fn ends_speech_that_never_ends() {
        assert_eq!(most_frames("Ja."), 46);
        assert!(most_frames(&"a".repeat(PIECE_CHARS)) as f64 / FRAMES_A_SECOND > 40.0);
    }

    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pi-speech-voices-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn keeps_voices_for_this_user_only() {
        let dir = folder("kept");
        let voices = Voices::new(dir.join("voices"));
        assert_eq!(voices.made(), []);
        assert!(voices.has("qwen-pipi-de") && !voices.remove("qwen-pipi-de").unwrap(), "one that comes along stays");
        assert_eq!(recorded_in("qwen-pipi-de"), Some("de"));
        assert!(voices.file("qwen-pipi-de").unwrap().starts_with(b"{"));
        let one = voices.add("Zoë", b"one").unwrap();
        let two = voices.add("Anna", b"two").unwrap();
        assert!(voice_id(&one.id) && one.id != two.id);
        assert_eq!(voices.made(), [two.clone(), one.clone()]);
        let all: Vec<(String, bool)> = voices.all().into_iter().map(|voice| (voice.name, voice.here)).collect();
        assert_eq!(all[..2], [("Pipi (EN)".into(), false), ("Pipi (DE)".into(), false)]);
        assert_eq!(all[PREMADE.len()..], [("Anna".into(), true), ("Zoë".into(), true)]);
        assert_eq!(voices.file(&one.id).unwrap(), b"one");
        #[cfg(unix)]
        for path in [dir.join("voices"), voices.path(&one.id, "voice"), voices.path(&one.id, "json")] {
            let mode = std::os::unix::fs::PermissionsExt::mode(&fs::metadata(&path).unwrap().permissions());
            assert_eq!(mode & 0o077, 0, "{}", path.display());
        }
        assert!(voices.remove(&one.id).unwrap() && !voices.remove(&one.id).unwrap());
        assert_eq!(voices.made(), [two]);
        for wrong in ["qwen-../x", "qwen-", "x", "qwen-a/b", "supertonic-F1"] {
            assert!(!voices.has(wrong) && voices.file(wrong).is_err() && !voices.remove(wrong).unwrap(), "{wrong}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    fn wav(kind: u16, bits: u16, channels: u16, rate: u32, body: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF\0\0\0\0WAVELIST\x03\0\0\0abc\0fmt \x10\0\0\0".to_vec();
        out.extend(kind.to_le_bytes());
        out.extend(channels.to_le_bytes());
        out.extend(rate.to_le_bytes());
        out.extend([0; 6]);
        out.extend(bits.to_le_bytes());
        out.extend(b"data");
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    #[test]
    fn reads_recordings() {
        assert_eq!(read_wav(&wav(1, 16, 2, 48_000, &[0, 64, 0, 0, 0, 128, 0, 128])).unwrap(), (vec![0.25, -1.0], 48_000));
        assert_eq!(read_wav(&wav(1, 24, 1, 44_100, &[0, 0, 64])).unwrap().0, [0.5]);
        assert_eq!(read_wav(&wav(3, 32, 1, 24_000, &0.5f32.to_le_bytes())).unwrap().0, [0.5]);
        for wrong in [&b"ID3"[..], &wav(1, 8, 1, 8_000, &[1]), &wav(1, 16, 0, 24_000, &[]), &wav(3, 32, 1, 24_000, &f32::NAN.to_le_bytes()), &wav(1, 16, 1, 24_000, &[])[..30]] {
            assert!(read_wav(wrong).is_err());
        }
        let loud = |seconds: usize| wav(1, 16, 1, 8_000, &[0, 64].repeat(8_000 * seconds));
        assert!(recording(&loud(5)).is_ok() && recording(&loud(30)).is_ok());
        assert!(recording(&loud(4)).unwrap_err().contains("5 to 30 s") && recording(&loud(31)).is_err());
        assert!(recording(&wav(1, 16, 1, 8_000, &[0, 0].repeat(80_000))).unwrap_err().contains("silent"));
    }

    #[test]
    fn checks_what_a_voice_is_called_and_says() {
        assert_eq!(checked(" Oma ", " Guten Tag. "), Ok(("Oma", "Guten Tag.")));
        assert!(checked("", "x").is_err() && checked("x", " ").is_err() && checked("a\nb", "x").is_err());
    }
}
