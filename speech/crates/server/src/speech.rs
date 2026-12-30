//! The engines as the server uses them: loaded when somebody connects, kept warm while anyone is there, unloaded when
//! idle; one utterance spoken at a time, finals before interims.
//!
//! **Cold starts.** An idle process's memory ends up in swap, and the first answer then waits seconds for the disk. So
//! an idle server holds no models at all (nothing to swap out; they load from the page cache in a second or two), a
//! connection loads them before anybody has spoken, and while someone is connected a tiny run every `WARM` keeps every
//! weight in use.

use crate::models::Models;
use crate::segmenter::{Segmenter, Settings};
use crate::text::sentences;
use anyhow::{ensure, Context, Result};
use speech_engine::{Heard, Sentence, Stt, Tts, SAMPLE_RATE};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Mutex as FairMutex, Semaphore};

pub const NOT_READY: &str = "the speech models are not downloaded yet";
const GAP: f32 = 0.25; // seconds between sentences
pub const DEFAULT_SPEED: f32 = 1.05;
const WARM: Duration = Duration::from_secs(120);
/// The most audio decoded ahead of an utterance's end: longer ones are split by the detector.
const MAX_AHEAD: usize = 30 * crate::segmenter::RATE;

/// What to say, checked.
#[derive(Clone, Debug)]
pub struct Say {
    pub text: String,
    pub voice: &'static str,
    pub speed: Option<f32>,
    pub language: &'static str,
}

struct Slot<T: ?Sized>(Mutex<Option<Arc<T>>>);

impl<T: ?Sized> Slot<T> {
    /// The loaded engine; loads it while others wait. Blocking.
    fn get(&self, load: impl FnOnce() -> Result<Box<T>>) -> Result<Arc<T>> {
        let mut slot = self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_none() {
            *slot = Some(load()?.into());
        }
        Ok(slot.clone().unwrap())
    }

    /// Drops the engine, unless it is being loaded now.
    fn clear(&self) -> bool {
        match self.0.try_lock() {
            Ok(mut slot) => slot.take().is_some(),
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner().take().is_some(),
            Err(TryLockError::WouldBlock) => false,
        }
    }

    fn loaded(&self) -> Option<Arc<T>> {
        self.0.try_lock().ok()?.clone()
    }
}

pub struct Speech {
    pub models: Arc<Models>,
    tts: Slot<dyn Tts>,
    /// Parakeet, for whoever chose no language.
    stt: Slot<dyn Stt>,
    /// TinyASR, by the language's id.
    heard: Mutex<HashMap<&'static str, Arc<Slot<dyn Stt>>>>,
    /// One utterance at a time, in the order asked.
    speaking: FairMutex<()>,
    finals: Semaphore,
    interims: Semaphore,
    aheads: Semaphore,
    users: AtomicUsize,
    used: Mutex<Instant>,
    idle: Duration,
    vad: Settings,
}

/// Someone is connected: the models stay loaded while this lives.
pub struct User(Arc<Speech>);

impl Drop for User {
    fn drop(&mut self) {
        self.0.touch();
        self.0.users.fetch_sub(1, Ordering::SeqCst);
    }
}

fn setting(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|value| value.parse().ok()).unwrap_or(default)
}

impl Speech {
    pub fn new(models: Arc<Models>) -> Arc<Self> {
        Arc::new(Speech {
            models,
            tts: Slot(Mutex::new(None)),
            stt: Slot(Mutex::new(None)),
            heard: Mutex::default(),
            speaking: FairMutex::new(()),
            finals: Semaphore::new(2),
            interims: Semaphore::new(1),
            aheads: Semaphore::new(1),
            users: AtomicUsize::new(0),
            used: Mutex::new(Instant::now()),
            idle: Duration::from_secs_f32(setting("VOICE_IDLE_S", 600.0).max(1.0)),
            vad: Settings {
                threshold: setting("VOICE_VAD_THRESHOLD", 0.5),
                silence: setting("VOICE_VAD_SILENCE", 0.8),
                min_speech: setting("VOICE_VAD_MIN_SPEECH", 0.15),
                preroll_ms: setting("VOICE_VAD_PREROLL_MS", 750.0),
                ..Default::default()
            },
        })
    }

    fn touch(&self) {
        *self.used.lock().unwrap() = Instant::now();
    }

    fn tts(&self) -> Result<Arc<dyn Tts>> {
        ensure!(self.models.ready(), NOT_READY);
        self.touch();
        self.tts.get(|| timed("voice", || speech_engine::load_tts(&self.models.dir)))
    }

    /// The recognizer of the language `heard`, its pack downloaded when it is missing; Parakeet without one.
    fn stt(&self, heard: Option<&'static Heard>) -> Result<Arc<dyn Stt>> {
        ensure!(self.models.ready(), NOT_READY);
        self.touch();
        let Some(heard) = heard else {
            return self.stt.get(|| timed("recognizer", || speech_engine::load_stt(&self.models.dir)));
        };
        let slot = self.heard.lock().unwrap().entry(heard.id).or_insert_with(|| Arc::new(Slot(Mutex::new(None)))).clone();
        slot.get(|| {
            self.models.need(&heard.files())?;
            timed(&format!("recognizer ({})", heard.id), || speech_engine::load_heard(&self.models.dir, heard))
        })
    }

    /// The recognizers loaded now.
    fn recognizers(&self) -> Vec<Arc<dyn Stt>> {
        let heard = self.heard.lock().unwrap();
        std::iter::once(&self.stt).chain(heard.values().map(|slot| &**slot)).filter_map(Slot::loaded).collect()
    }

    /// Loads the recognizer somebody is about to need.
    pub async fn prepare(self: &Arc<Self>, heard: Option<&'static Heard>) -> Result<()> {
        let speech = self.clone();
        tokio::task::spawn_blocking(move || speech.stt(heard).map(drop)).await?
    }

    fn unload(&self) -> bool {
        let heard = self.heard.lock().unwrap().values().fold(false, |any, slot| any | slot.clear());
        // `|`: all.
        self.tts.clear() | self.stt.clear() | heard
    }

    /// Notes a connection and loads the voice for it; its recognizer is loaded once it is known which (`prepare`).
    pub fn connect(self: &Arc<Self>) -> User {
        self.users.fetch_add(1, Ordering::SeqCst);
        self.touch();
        if self.models.ready() {
            let speech = self.clone();
            tokio::task::spawn_blocking(move || {
                if let Err(error) = speech.tts() {
                    eprintln!("speech: {error:#}");
                }
            });
        }
        User(self.clone())
    }

    /// Unloads idle models and keeps used ones warm. Runs forever.
    pub async fn watch(self: Arc<Self>) {
        let mut warmed = Instant::now();
        loop {
            tokio::time::sleep(self.idle.min(WARM) / 4).await;
            let quiet = self.used.lock().unwrap().elapsed();
            if self.users.load(Ordering::SeqCst) == 0 {
                if quiet > self.idle {
                    let _turn = self.speaking.lock().await;
                    if self.unload() {
                        give_back();
                        eprintln!("speech: models unloaded after {} s without use", quiet.as_secs());
                    }
                }
            } else if quiet.min(warmed.elapsed()) > WARM && self.models.ready() {
                warmed = Instant::now();
                let speech = self.clone();
                let _turn = self.speaking.lock().await;
                let _ = tokio::task::spawn_blocking(move || -> Result<()> {
                    let used = *speech.used.lock().unwrap();
                    for stt in speech.recognizers() {
                        stt.transcribe(&[0.0; 8_000], &AtomicBool::new(false))?;
                    }
                    let hello = Sentence { text: "Yes.", voice: speech_engine::VOICES[0].0, speed: 1.0, language: "en", seed: None };
                    speech.tts()?.say(&hello, &AtomicBool::new(false), &mut |_| {})?;
                    *speech.used.lock().unwrap() = used;
                    Ok(())
                })
                .await;
            }
        }
    }

    pub fn segmenter(&self, silence: Option<f32>) -> Segmenter {
        Segmenter::new(Settings { silence: silence.unwrap_or(self.vad.silence), ..self.vad.clone() })
    }

    /// Says `say` into `chunks` as 16-bit PCM, sentence by sentence; ends early once `stop` is set.
    pub async fn say(self: &Arc<Self>, say: Say, stop: Arc<AtomicBool>, chunks: mpsc::UnboundedSender<Vec<u8>>) -> Result<()> {
        let _turn = self.speaking.lock().await;
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let speech = self.clone();
        tokio::task::spawn_blocking(move || {
            let tts = speech.tts()?;
            for (index, text) in sentences(&say.text).iter().enumerate() {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                // The pause goes out with the sentence's first chunk.
                let mut gap = if index == 0 { 0 } else { gap() };
                let sentence = Sentence { text, voice: say.voice, speed: say.speed.unwrap_or(DEFAULT_SPEED), language: say.language, seed: None };
                tts.say(&sentence, &stop, &mut |samples| {
                    if !samples.is_empty() && !stop.load(Ordering::Relaxed) {
                        let _ = chunks.send(pcm16(samples, std::mem::take(&mut gap)));
                    }
                })?;
            }
            speech.touch();
            Ok(())
        })
        .await?
    }

    async fn decode(self: &Arc<Self>, samples: Arc<Vec<f32>>, heard: Option<&'static Heard>, turns: &Semaphore) -> Result<String> {
        let _turn = turns.acquire().await?;
        let speech = self.clone();
        tokio::task::spawn_blocking(move || speech.stt(heard)?.transcribe(&samples, &AtomicBool::new(false))).await??.context("no text")
    }

    /// The text of an utterance still in progress.
    pub async fn interim(self: &Arc<Self>, samples: Vec<f32>, heard: Option<&'static Heard>) -> Result<String> {
        self.decode(Arc::new(samples), heard, &self.interims).await
    }
}

/// Decodes one connection's utterances, ahead of their end where a pause allows it.
pub struct Decoder {
    speech: Arc<Speech>,
    /// The language spoken; `None`: Parakeet finds out.
    pub heard: Option<&'static Heard>,
    ahead: Option<Ahead>,
}

struct Ahead {
    samples: Arc<Vec<f32>>,
    /// Set once nobody needs it.
    stop: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    text: tokio::task::JoinHandle<Result<Option<String>>>,
}

impl Decoder {
    pub fn new(speech: Arc<Speech>) -> Self {
        Decoder { speech, heard: None, ahead: None }
    }

    /// A pause: decodes `samples` now, in case they turn out to be the whole utterance.
    pub fn pause(&mut self, samples: Vec<f32>) {
        self.forget();
        if samples.len() > MAX_AHEAD {
            return;
        }
        let samples = Arc::new(samples);
        let (stop, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let heard = self.heard;
        let (speech, audio, stopped, begun) = (self.speech.clone(), samples.clone(), stop.clone(), started.clone());
        let text = tokio::spawn(async move {
            let _turn = speech.aheads.acquire().await?;
            begun.store(true, Ordering::SeqCst);
            let engine = speech.clone();
            tokio::task::spawn_blocking(move || engine.stt(heard)?.transcribe(&audio, &stopped)).await?
        });
        self.ahead = Some(Ahead { samples, stop, started, text });
    }

    /// The speaker went on, was reset or left: the decode is not needed.
    pub fn forget(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            ahead.stop.store(true, Ordering::SeqCst);
        }
    }

    /// The utterance ended: its text, from the decode made ahead when that has exactly these samples.
    pub fn end(&mut self, samples: Vec<f32>) -> tokio::task::JoinHandle<Result<String>> {
        let speech = self.speech.clone();
        // One still waiting for its turn is dropped: finals have turns of their own.
        let same = self.ahead.as_ref().is_some_and(|ahead| ahead.started.load(Ordering::SeqCst) && *ahead.samples == samples);
        if let Some(ahead) = self.ahead.take_if(|_| same) {
            return tokio::spawn(async move { ahead.text.await??.context("the decode was stopped") });
        }
        self.forget();
        let heard = self.heard;
        tokio::spawn(async move { speech.decode(Arc::new(samples), heard, &speech.finals).await })
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.forget();
    }
}

/// Samples of the pause between sentences.
pub fn gap() -> usize {
    (SAMPLE_RATE as f32 * GAP) as usize
}

/// `samples` as 16-bit PCM, after `gap` silent ones.
pub fn pcm16(samples: &[f32], gap: usize) -> Vec<u8> {
    let mut pcm = vec![0; gap * 2];
    pcm.reserve(samples.len() * 2);
    pcm.extend(samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    pcm
}

fn timed<T>(what: &str, load: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = Instant::now();
    let loaded = load()?;
    eprintln!("speech: {what} loaded in {} ms", start.elapsed().as_millis());
    Ok(loaded)
}

/// Returns freed memory to the system: glibc keeps it otherwise.
fn give_back() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: takes no pointers and may run at any time.
    unsafe {
        libc::malloc_trim(0);
    }
}
