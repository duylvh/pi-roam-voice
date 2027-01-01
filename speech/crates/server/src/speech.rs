//! The engines as the server uses them: loaded when somebody connects, kept warm while anyone is there, unloaded when
//! idle; one utterance spoken at a time with each (`Turns`), finals before interims.
//!
//! **Cold starts.** An idle process's memory ends up in swap, and the first answer then waits seconds for the disk. So
//! an idle server holds no models at all (nothing to swap out; they load from the page cache in a second or two), a
//! connection loads them before anybody has spoken, and while someone is connected a tiny run every `WARM` keeps every
//! weight in use.
//!
//! **No engine nobody wants.** Supertonic or Qwen, whichever is asked for; the other is unloaded first, so that both take
//! memory together only while rooms want both (`want`). Each has turns of its own: Supertonic, done in a blink, never waits
//! for a sentence of Qwen's.

use crate::models::{Models, State};
use crate::natural::{self, Made, Natural, Qwen, Voices};
use crate::segmenter::{Segmenter, Settings};
use crate::text::sentences;
use crate::turns::{Turn, Turns};
use anyhow::{bail, ensure, Context, Result};
use speech_engine::{Ends, Heard, Said, Sentence, Spoken, Stt, Tts, SAMPLE_RATE};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, Semaphore};

pub const NOT_READY: &str = "the speech recognizer is not downloaded yet";
const NO_SUPERTONIC: &str = "Supertonic is not downloaded";
const GAP: f32 = 0.25; // seconds between sentences
pub const DEFAULT_SPEED: f32 = 1.05;
const WARM: Duration = Duration::from_secs(120);
/// The most audio decoded ahead of an utterance's end: longer ones are split by the detector.
const MAX_AHEAD: usize = 30 * crate::segmenter::RATE;

/// Who speaks: a voice of Supertonic's (one of `VOICES`), or one made for Qwen (its id).
#[derive(Clone, Debug, PartialEq)]
pub enum Voice {
    Quick(&'static str),
    Natural(Arc<str>),
}

impl Voice {
    pub fn engine(&self) -> &'static str {
        match self {
            Voice::Quick(_) => crate::api::ENGINE,
            Voice::Natural(_) => natural::ENGINE,
        }
    }

    /// Its id in the API.
    pub fn id(&self) -> String {
        match self {
            Voice::Quick(name) => format!("{}-{name}", crate::api::ENGINE),
            Voice::Natural(id) => id.to_string(),
        }
    }

    pub fn rate(&self) -> u32 {
        match self {
            Voice::Quick(_) => SAMPLE_RATE,
            Voice::Natural(_) => natural::SAMPLE_RATE,
        }
    }

    pub fn languages(&self) -> &'static [(&'static str, &'static str)] {
        match self {
            Voice::Quick(_) => speech_engine::LANGUAGES,
            Voice::Natural(_) => natural::LANGUAGES,
        }
    }
}

/// What to say, checked.
#[derive(Clone, Debug)]
pub struct Say {
    /// One after another; what comes of each is told apart (`say`'s chunks).
    pub texts: Vec<String>,
    pub voice: Voice,
    /// Supertonic's only: Qwen speaks as fast as its recording did.
    pub speed: Option<f32>,
    pub language: &'static str,
    /// How long what was said before it is still heard. Nothing: a silence it begins with is only a wait.
    pub heard: Duration,
}

/// The engine that speaks quickly, and the natural one, while they are loaded.
type Quick = Option<Box<dyn Tts>>;
type Slow = Option<Box<dyn Natural>>;

/// Unloads an engine; whether it was loaded.
fn unload<T>(engine: &mut Option<T>) -> bool {
    let gone = engine.take().is_some();
    if gone {
        give_back();
    }
    gone
}

/// What a room is about.
struct Wish {
    /// Qwen speaks there, else Supertonic.
    natural: bool,
    spoke: Option<Instant>,
}

/// How long after its last words a room counts as speaking: its next answer in the same conversation shouldn't wait for
/// all that another one has made together.
const SPEAKING: Duration = Duration::from_secs(120);

/// Loads `Natural` for the voices given.
type Load = dyn Fn(&Voices) -> Result<Box<dyn Natural>> + Send + Sync;

/// The Qwen's side: their model, downloaded only when somebody asks, and the voices made.
pub struct Naturals {
    pub models: Arc<Models>,
    pub voices: Voices,
    pub supported: bool,
    load: Box<Load>,
    /// As measured; read again from the disk after a download.
    speed: Mutex<Option<natural::Speed>>,
}

impl Naturals {
    pub fn new(models: Arc<Models>, voices: PathBuf) -> Self {
        let dir = models.dir.clone();
        Self::with(models, Voices::new(voices), natural::supported(), Box::new(move |voices| Ok(Box::new(Qwen::load(&dir, voices.clone())?))))
    }

    pub fn with(models: Arc<Models>, voices: Voices, supported: bool, load: Box<Load>) -> Self {
        let speed = Mutex::new(natural::Speed::read(&models.dir));
        Naturals { models, voices, supported, load, speed }
    }

    pub fn speed(&self) -> Option<natural::Speed> {
        *self.speed.lock().unwrap()
    }

    /// Has them used although this machine was measured as too slow; whether there was a measure.
    pub fn accept(&self) -> Result<bool> {
        let mut speed = self.speed.lock().unwrap();
        let Some(measured) = speed.as_mut().filter(|_| self.models.ready()) else { return Ok(false) };
        let accepted = natural::Speed { accepted: true, ..*measured };
        accepted.write(&self.models.dir)?;
        *measured = accepted;
        Ok(true)
    }

    /// Why nobody can speak with them now; `None`: they can.
    pub fn trouble(&self) -> Option<&'static str> {
        if !self.supported {
            Some("this processor is too slow for Qwen")
        } else if self.models.state() == State::Checking {
            Some("Qwen is being tried out")
        } else if !self.models.ready() {
            Some("Qwen is not downloaded yet")
        } else if !self.speed().is_some_and(|speed| speed.enough()) {
            Some("this machine is too slow for Qwen")
        } else {
            None
        }
    }

    pub fn report(&self) -> serde_json::Value {
        let mut report = self.models.report();
        if !self.supported {
            report["state"] = "unsupported".into();
        } else if self.models.ready() && self.trouble().is_some() {
            report["state"] = "slow".into();
        }
        report["speed"] = self.speed().map_or(serde_json::Value::Null, |speed| serde_json::json!({ "factor": speed.factor, "first": speed.first }));
        report
    }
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
    /// The recognizer's: without it there is no voice mode.
    pub models: Arc<Models>,
    pub supertonic: Arc<Models>,
    pub ends: Arc<Models>,
    /// Utterances end when the speaker sounds finished, for clients that do not say whether they want that.
    pub turn_end: bool,
    /// How sure the recognizer and the detector must be together of a few words alone (0 to 2; 0: anything goes).
    least_sure: f32,
    pub naturals: Arc<Naturals>,
    /// Parakeet, for whoever chose no language.
    stt: Slot<dyn Stt>,
    /// TinyASR, by the language's id.
    spoken: Mutex<HashMap<&'static str, Arc<Slot<dyn Stt>>>>,
    hears_ends: Slot<dyn Ends>,
    quicks: Arc<Turns<Quick>>,
    slows: Arc<Turns<Slow>>,
    /// The open rooms, by their ids.
    rooms: Mutex<HashMap<String, Wish>>,
    /// The last one asked for was `Natural`: the next connection loads it.
    natural: AtomicBool,
    /// Milliseconds to Qwen's last first sound.
    pub begins: AtomicU64,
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
    pub fn new(models: Arc<Models>, supertonic: Arc<Models>, ends: Arc<Models>, naturals: Naturals) -> Arc<Self> {
        let speech = Arc::new(Speech {
            models,
            supertonic,
            ends,
            turn_end: setting("VOICE_TURN_END", 0.0) > 0.0,
            least_sure: setting("VOICE_LEAST_SURE", 1.4),
            naturals: Arc::new(naturals),
            stt: Slot(Mutex::new(None)),
            spoken: Mutex::default(),
            hears_ends: Slot(Mutex::new(None)),
            quicks: Arc::default(),
            slows: Arc::default(),
            rooms: Mutex::default(),
            natural: AtomicBool::new(false),
            begins: AtomicU64::new(1000),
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
        });
        let measured = Arc::downgrade(&speech);
        speech.naturals.models.check(Arc::new(move || measured.upgrade().map_or(Ok(()), |speech| speech.measure())));
        speech
    }

    fn touch(&self) {
        *self.used.lock().unwrap() = Instant::now();
    }

    /// Qwen's turn, for something asked for now; waits for it.
    async fn turn(&self) -> Turn<Slow> {
        self.slows.turn(Instant::now()).await
    }

    /// Unloads `engines`' one, unless a room wants it or it is in use.
    fn spare<T>(&self, engines: &Arc<Turns<Option<T>>>, natural: bool) {
        if !self.wanted(natural) {
            if let Some(mut turn) = engines.idle() {
                unload(&mut turn);
            }
        }
    }

    /// Notes that room `id` speaks with Qwen or with Supertonic.
    pub fn want(&self, id: &str, voice: &Voice) {
        let natural = matches!(voice, Voice::Natural(_));
        self.rooms.lock().unwrap().entry(id.into()).and_modify(|wish| wish.natural = natural).or_insert(Wish { natural, spoke: None });
    }

    /// Room `id` is gone.
    pub fn unwant(&self, id: &str) {
        self.rooms.lock().unwrap().remove(id);
    }

    /// Notes that room `id` speaks now.
    pub fn speaks(&self, id: &str) {
        if let Some(wish) = self.rooms.lock().unwrap().get_mut(id) {
            wish.spoke = Some(Instant::now());
        }
    }

    /// Whether another room than `id` speaks too, with Qwen.
    pub fn shared(&self, id: &str) -> bool {
        let speaking = |wish: &Wish| wish.natural && wish.spoke.is_some_and(|at| at.elapsed() < SPEAKING);
        self.rooms.lock().unwrap().iter().any(|(other, wish)| other != id && speaking(wish))
    }

    fn wanted(&self, natural: bool) -> bool {
        self.rooms.lock().unwrap().values().any(|wish| wish.natural == natural)
    }

    /// Supertonic, loaded. Blocking.
    fn quick<'a>(&self, engine: &'a mut Quick) -> Result<&'a dyn Tts> {
        ensure!(self.supertonic.ready(), NO_SUPERTONIC);
        self.touch();
        self.natural.store(false, Ordering::SeqCst);
        if engine.is_none() {
            self.spare(&self.slows, true);
            *engine = Some(timed("Supertonic", || speech_engine::load_tts(&self.supertonic.dir))?);
        }
        Ok(&**engine.as_ref().unwrap())
    }

    /// Qwen, loaded. Blocking.
    fn natural<'a>(&self, engine: &'a mut Slow) -> Result<&'a mut dyn Natural> {
        if let Some(trouble) = self.naturals.trouble() {
            bail!("{trouble}");
        }
        self.touch();
        self.natural.store(true, Ordering::SeqCst);
        self.load_natural(engine)
    }

    fn load_natural<'a>(&self, engine: &'a mut Slow) -> Result<&'a mut dyn Natural> {
        if engine.is_none() {
            self.spare(&self.quicks, false);
            *engine = Some(timed("Qwen", || (self.naturals.load)(&self.naturals.voices))?);
        }
        Ok(&mut **engine.as_mut().unwrap())
    }

    /// Has `voice` ready before it is asked to speak: Qwen's, which take a moment.
    pub fn prepare(self: &Arc<Self>, voice: &Voice, language: &'static str) {
        let Voice::Natural(id) = voice.clone() else { return };
        let speech = self.clone();
        tokio::spawn(async move {
            let mut turn = speech.turn().await;
            let result = tokio::task::spawn_blocking(move || speech.natural(&mut turn)?.prepare(&id, language)).await;
            if let Ok(Err(error)) = result {
                eprintln!("speech: {error:#}");
            }
        });
    }

    /// Tries Qwen out after its download: how fast it speaks here. Blocking, on a thread of its own.
    fn measure(&self) -> Result<()> {
        // Nobody speaks meanwhile: it would count as slowness.
        let _quiet = self.quicks.blocking(Instant::now());
        let mut turn = self.slows.blocking(Instant::now());
        let natural = self.load_natural(&mut turn)?;
        let (samples, said) = natural::stand_in();
        let file = natural.learn(&samples, natural::SAMPLE_RATE, said)?;
        let speed = natural.measure(&file)?;
        eprintln!("speech: Qwen takes {:.2} s for a second of speech here, {:.2} s to begin", speed.factor, speed.first);
        speed.write(&self.naturals.models.dir)?;
        *self.naturals.speed.lock().unwrap() = Some(speed);
        if !speed.enough() {
            unload(&mut turn);
        }
        Ok(())
    }

    /// Deletes Supertonic's files.
    pub async fn remove_supertonic(self: &Arc<Self>) -> Result<()> {
        let models = self.supertonic.clone();
        let mut turn = self.quicks.turn(Instant::now()).await;
        unload(&mut turn);
        tokio::task::spawn_blocking(move || models.remove()).await?
    }

    /// Makes a voice of a recording of somebody saying `text`.
    pub async fn learn(self: &Arc<Self>, name: String, samples: Vec<f32>, rate: u32, text: String) -> Result<Made> {
        let mut turn = self.turn().await;
        let speech = self.clone();
        tokio::task::spawn_blocking(move || {
            let file = speech.natural(&mut turn)?.learn(&samples, rate, &text)?;
            speech.naturals.voices.add(&name, &file)
        })
        .await?
    }

    /// Deletes a voice made here, and what was made ready of it; whether it was there.
    pub async fn unlearn(self: &Arc<Self>, id: String) -> Result<bool> {
        let mut turn = self.turn().await;
        let naturals = self.naturals.clone();
        tokio::task::spawn_blocking(move || {
            let found = naturals.voices.remove(&id)?;
            match &mut *turn {
                Some(natural) => natural.forget(&id),
                None => natural::forget_all(&naturals.models.dir),
            }
            Ok(found)
        })
        .await?
    }

    /// Deletes the Qwen's model; the voices made stay for the next time.
    pub async fn remove_naturals(self: &Arc<Self>) -> Result<()> {
        let naturals = self.naturals.clone();
        // Before the turn: what goes on may hold it.
        let models = naturals.models.clone();
        tokio::task::spawn_blocking(move || models.stop()).await?;
        let mut turn = self.turn().await;
        unload(&mut turn);
        self.natural.store(false, Ordering::SeqCst);
        *naturals.speed.lock().unwrap() = None;
        tokio::task::spawn_blocking(move || naturals.models.remove()).await?
    }

    /// The recognizer of the language `spoken`, its pack downloaded when it is missing; Parakeet without one.
    fn stt(&self, spoken: Option<&'static Spoken>) -> Result<Arc<dyn Stt>> {
        ensure!(self.models.ready(), NOT_READY);
        self.touch();
        let Some(spoken) = spoken else {
            return self.stt.get(|| timed("recognizer", || speech_engine::load_stt(&self.models.dir)));
        };
        let slot = self.spoken.lock().unwrap().entry(spoken.id).or_insert_with(|| Arc::new(Slot(Mutex::new(None)))).clone();
        slot.get(|| {
            self.models.need(&spoken.files())?;
            timed(&format!("recognizer ({})", spoken.id), || speech_engine::load_spoken(&self.models.dir, spoken))
        })
    }

    /// The recognizers loaded now.
    fn recognizers(&self) -> Vec<Arc<dyn Stt>> {
        let spoken = self.spoken.lock().unwrap();
        std::iter::once(&self.stt).chain(spoken.values().map(|slot| &**slot)).filter_map(Slot::loaded).collect()
    }

    fn clear_recognizers(&self) -> bool {
        // `|`: all.
        self.stt.clear() | self.spoken.lock().unwrap().values().fold(false, |any, slot| any | slot.clear())
    }

    /// Loads the recognizer somebody is about to need.
    pub async fn load_recognizer(self: &Arc<Self>, spoken: Option<&'static Spoken>) -> Result<()> {
        let speech = self.clone();
        tokio::task::spawn_blocking(move || speech.stt(spoken).map(drop)).await?
    }

    /// Somebody's utterances are to end when they sound finished: has the model there and loaded.
    pub fn want_ends(self: &Arc<Self>) {
        self.ends.download();
        self.load_ends();
    }

    /// Has it loaded, if it is there.
    pub fn load_ends(self: &Arc<Self>) {
        if self.ends.ready() {
            let speech = self.clone();
            tokio::task::spawn_blocking(move || {
                if let Err(error) = speech.finished(&mut Heard::default(), &[]) {
                    eprintln!("speech: {error:#}");
                }
            });
        }
    }

    #[cfg(test)]
    pub fn forget_ends(&self) {
        self.hears_ends.clear();
    }

    #[cfg(test)]
    pub fn hears_ends_with(&self, ends: Arc<dyn Ends>) {
        *self.hears_ends.0.lock().unwrap() = Some(ends);
    }

    /// How sure the engine is that who said `samples` has finished. Blocking.
    pub fn finished(&self, heard: &mut Heard, samples: &[f32]) -> Result<f32> {
        Ok(self.hears_ends.get(|| timed("what hears the end of a turn", || speech_engine::load_ends(&self.ends.dir)))?.finished(heard, samples))
    }

    /// Notes a connection and loads what speaks for it, which one that only `hears` does not need. Its recognizer is loaded
    /// once it is known which (`load_recognizer`).
    pub fn connect(self: &Arc<Self>, hears: bool) -> User {
        self.users.fetch_add(1, Ordering::SeqCst);
        self.touch();
        if self.models.ready() && !hears {
            let speech = self.clone();
            // The one that spoke last stays: whoever connected may well want it. One in use is there.
            let (Some(mut quick), Some(mut slow)) = (self.quicks.idle(), self.slows.idle()) else { return User(self.clone()) };
            if quick.is_none() && slow.is_none() {
                tokio::task::spawn_blocking(move || {
                    let natural = speech.naturals.trouble().is_none();
                    let result = if natural && (speech.natural.load(Ordering::SeqCst) || !speech.supertonic.ready()) {
                        drop(quick);
                        speech.natural(&mut slow).map(drop)
                    } else if speech.supertonic.ready() {
                        drop(slow);
                        speech.quick(&mut quick).map(drop)
                    } else {
                        Ok(()) // nobody speaks yet
                    };
                    if let Err(error) = result {
                        eprintln!("speech: {error:#}");
                    }
                });
            }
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
                    let (mut quick, mut slow) = (self.quicks.turn(Instant::now()).await, self.turn().await);
                    // `|`: all.
                    if unload(&mut quick) | unload(&mut slow) | self.clear_recognizers() | self.hears_ends.clear() {
                        give_back();
                        eprintln!("speech: models unloaded after {} s without use", quiet.as_secs());
                    }
                }
            } else if quiet.min(warmed.elapsed()) > WARM && self.models.ready() {
                warmed = Instant::now();
                let speech = self.clone();
                // One that spoke only a sample, or for a room that is gone, while rooms want the other.
                if self.wanted(false) {
                    self.spare(&self.slows, true);
                } else if self.wanted(true) {
                    self.spare(&self.quicks, false);
                }
                let turn = self.quicks.turn(Instant::now()).await;
                let _ = tokio::task::spawn_blocking(move || -> Result<()> {
                    let used = *speech.used.lock().unwrap();
                    for stt in speech.recognizers() {
                        stt.transcribe(&[0.0; 8_000], &AtomicBool::new(false))?;
                    }
                    // Qwen's weights lie in a file the system maps: nothing of them goes to swap.
                    if let Some(tts) = &*turn {
                        let hello = Sentence { text: "Yes.", voice: speech_engine::VOICES[0].0, speed: 1.0, language: "en", seed: None };
                        tts.say(&hello, &AtomicBool::new(false), &mut |_| {})?;
                    }
                    *speech.used.lock().unwrap() = used;
                    Ok(())
                })
                .await;
            }
        }
    }

    /// Whether what was heard is a throat's noise rather than words (`cues::noise`).
    pub fn noise(&self, said: &Said, voice: f32) -> bool {
        crate::cues::noise(&said.text, said.sure + voice, self.least_sure)
    }

    /// The pause that ends an utterance when nobody asks for another.
    pub fn pause(&self) -> f32 {
        self.vad.silence
    }

    pub fn segmenter(&self, silence: Option<f32>) -> Segmenter {
        Segmenter::new(Settings { silence: silence.unwrap_or(self.vad.silence), ..self.vad.clone() })
    }

    /// Says `say` into `chunks`, each the number of its text and 16-bit PCM, sentence by sentence (Qwen: a few at a time); ends early once `stop` is set.
    pub async fn say(self: &Arc<Self>, say: Say, stop: Arc<AtomicBool>, chunks: mpsc::UnboundedSender<(usize, Vec<u8>)>) -> Result<()> {
        let due = Instant::now() + say.heard;
        // The turn with the one engine that speaks.
        let (mut quick, mut slow) = match &say.voice {
            Voice::Quick(_) => (Some(self.quicks.turn(due).await), None),
            Voice::Natural(_) => (None, Some(self.slows.turn(due).await)),
        };
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        let speech = self.clone();
        tokio::task::spawn_blocking(move || {
            // The pause goes out with the sentence's first chunk.
            let send = |text: usize, samples: &[f32], gap: &mut usize| {
                if !samples.is_empty() && !stop.load(Ordering::Relaxed) {
                    let _ = chunks.send((text, pcm16(samples, std::mem::take(gap))));
                }
            };
            match &say.voice {
                Voice::Quick(voice) => {
                    let tts = speech.quick(quick.as_mut().context("a turn")?)?;
                    let all = say.texts.iter().enumerate().flat_map(|(n, text)| sentences(text).into_iter().map(move |one| (n, one)));
                    for (index, (n, text)) in all.enumerate() {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let mut gap = if index == 0 { 0 } else { gap() };
                        let sentence = Sentence { text: &text, voice, speed: say.speed.unwrap_or(DEFAULT_SPEED), language: say.language, seed: None };
                        tts.say(&sentence, &stop, &mut |samples| send(n, samples, &mut gap))?;
                    }
                }
                Voice::Natural(id) => {
                    let natural = speech.natural(slow.as_mut().context("a turn")?)?;
                    let until = std::cell::Cell::new(Instant::now() + say.heard);
                    let pieces: Vec<(usize, String)> =
                        say.texts.iter().enumerate().flat_map(|(n, text)| natural::pieces(text).into_iter().map(move |piece| (n, piece))).collect();
                    let mut rest: &[(usize, String)] = &pieces;
                    while !rest.is_empty() && !stop.load(Ordering::Relaxed) {
                        let heard = until.get().saturating_duration_since(Instant::now());
                        // The first one alone, for its first sound's sake.
                        let (now, later) = rest.split_at(if heard.is_zero() { 1 } else { rest.len().min(natural::TOGETHER) });
                        rest = later;
                        let texts: Vec<&str> = now.iter().map(|(_, text)| text.as_str()).collect();
                        let (started, mut silent) = (Instant::now(), true);
                        natural.say(id, say.language, &texts, heard, &stop, &mut |piece, samples| {
                            if std::mem::take(&mut silent) {
                                speech.begins.store(started.elapsed().as_millis() as u64, Ordering::Relaxed);
                            }
                            let length = Duration::from_secs_f64(samples.len() as f64 / f64::from(natural::SAMPLE_RATE));
                            until.set(until.get().max(Instant::now()) + length);
                            send(now[piece].0, samples, &mut 0);
                        })?;
                    }
                }
            }
            speech.touch();
            Ok(())
        })
        .await?
    }

    /// The text of a recording.
    pub async fn transcribe(self: &Arc<Self>, samples: Vec<f32>) -> Result<String> {
        Ok(self.decode(Arc::new(samples), None, &self.finals).await?.text)
    }

    async fn decode(self: &Arc<Self>, samples: Arc<Vec<f32>>, spoken: Option<&'static Spoken>, turns: &Semaphore) -> Result<Said> {
        let _turn = turns.acquire().await?;
        let speech = self.clone();
        tokio::task::spawn_blocking(move || speech.stt(spoken)?.hear(&samples, &AtomicBool::new(false))).await??.context("no text")
    }

    /// The text of an utterance still in progress.
    pub async fn interim(self: &Arc<Self>, samples: Vec<f32>, spoken: Option<&'static Spoken>) -> Result<Said> {
        self.decode(Arc::new(samples), spoken, &self.interims).await
    }
}

/// Decodes one connection's utterances, ahead of their end where a pause allows it.
pub struct Decoder {
    speech: Arc<Speech>,
    /// The language spoken; `None`: Parakeet finds out.
    pub spoken: Option<&'static Spoken>,
    ahead: Option<Ahead>,
    /// The pieces of the utterance that are over: their samples' count and their texts.
    pieces: Vec<(usize, tokio::task::JoinHandle<Result<Said>>)>,
}

struct Ahead {
    samples: Arc<Vec<f32>>,
    /// Set once nobody needs it.
    stop: Arc<AtomicBool>,
    started: Arc<AtomicBool>,
    text: tokio::task::JoinHandle<Result<Option<Said>>>,
    /// The same, once it is there.
    said: Arc<OnceLock<Said>>,
}

impl Decoder {
    pub fn new(speech: Arc<Speech>) -> Self {
        Decoder { speech, spoken: None, ahead: None, pieces: vec![] }
    }

    /// A pause: decodes `samples` now, in case they turn out to be the whole utterance.
    pub fn pause(&mut self, samples: Vec<f32>) {
        self.forget();
        if samples.len() > MAX_AHEAD {
            return;
        }
        let samples = Arc::new(samples);
        let (stop, started) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (speech, audio, stopped, begun) = (self.speech.clone(), samples.clone(), stop.clone(), started.clone());
        let spoken = self.spoken;
        let said = Arc::new(OnceLock::new());
        let known = said.clone();
        let text = tokio::spawn(async move {
            let _turn = speech.aheads.acquire().await?;
            begun.store(true, Ordering::SeqCst);
            let engine = speech.clone();
            let heard = tokio::task::spawn_blocking(move || engine.stt(spoken)?.hear(&audio, &stopped)).await?;
            if let Ok(Some(said)) = &heard {
                let _ = known.set(said.clone());
            }
            heard
        });
        self.ahead = Some(Ahead { samples, stop, started, text, said });
    }

    /// What was said up to the pause, once it is decoded.
    pub fn said(&self) -> Option<&Said> {
        self.ahead.as_ref()?.said.get()
    }

    /// The speaker went on, was reset or left: the decode is not needed.
    pub fn forget(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            ahead.stop.store(true, Ordering::SeqCst);
        }
    }

    /// The utterance is dropped.
    pub fn reset(&mut self) {
        self.forget();
        self.pieces.clear();
    }

    /// This much of the utterance is over, and it goes on.
    pub fn piece(&mut self, samples: Vec<f32>) {
        let length = samples.len();
        let text = self.text(samples);
        self.pieces.push((length, text));
    }

    /// The utterance ended: its text, of its pieces and `samples`, the rest.
    pub fn end(&mut self, samples: Vec<f32>) -> tokio::task::JoinHandle<Result<Said>> {
        let length = samples.len();
        let rest = self.text(samples);
        if self.pieces.is_empty() {
            return rest;
        }
        let pieces = std::mem::take(&mut self.pieces);
        tokio::spawn(async move {
            let mut whole = vec![];
            let last = pieces.len();
            for (index, (length, piece)) in pieces.into_iter().chain([(length, rest)]).enumerate() {
                let said: Said = piece.await??;
                // Parakeet makes nothing at all of some that begin within a sentence, NVIDIA's own arithmetic as well.
                if said.text.is_empty() && index < last {
                    eprintln!("turn: piece {} of {}, {:.0} s, gave no text", index + 1, last + 1, length as f32 / crate::segmenter::RATE as f32);
                }
                whole.push(said);
            }
            Ok(joined(&whole))
        })
    }

    /// The text of `samples`, from the decode made ahead when that has exactly these.
    fn text(&mut self, samples: Vec<f32>) -> tokio::task::JoinHandle<Result<Said>> {
        let speech = self.speech.clone();
        // One still waiting for its turn is dropped: finals have turns of their own.
        let same = self.ahead.as_ref().is_some_and(|ahead| ahead.started.load(Ordering::SeqCst) && *ahead.samples == samples);
        if let Some(ahead) = self.ahead.take_if(|_| same) {
            return tokio::spawn(async move { ahead.text.await??.context("the decode was stopped") });
        }
        self.forget();
        let spoken = self.spoken;
        tokio::spawn(async move { speech.decode(Arc::new(samples), spoken, &speech.finals).await })
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.forget();
    }
}

/// One text of an utterance's pieces. The recognizer ends each with a full stop, which goes where the next goes on in the
/// middle of a sentence.
fn joined(pieces: &[Said]) -> Said {
    let mut whole = Said { least: 1.0, ..Default::default() };
    let mut words = 0.0;
    for piece in pieces.iter().filter(|piece| !piece.text.is_empty()) {
        if piece.text.starts_with(char::is_lowercase) && whole.text.ends_with('.') {
            whole.text.pop();
        }
        if !whole.text.is_empty() {
            whole.text.push(' ');
        }
        whole.text.push_str(&piece.text);
        let count = piece.text.split_whitespace().count() as f32;
        whole.sure += piece.sure * count;
        words += count;
        whole.least = whole.least.min(piece.least);
    }
    Said { sure: if words > 0.0 { whole.sure / words } else { 0.0 }, ..whole }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joins_pieces_into_one_text() {
        let said = |text: &str, sure| Said { text: text.into(), sure, least: sure };
        let whole = joined(&[said("I looked at it.", 0.9), said("and it works.", 0.6), said("", 0.0), said("Good.", 0.8)]);
        assert_eq!(whole.text, "I looked at it and it works. Good.");
        assert!((whole.sure - (0.9 * 4.0 + 0.6 * 3.0 + 0.8) / 8.0).abs() < 1e-6 && whole.least == 0.6);
        assert_eq!(joined(&[said("", 0.0), said("", 0.0)]).text, "");
    }
}
