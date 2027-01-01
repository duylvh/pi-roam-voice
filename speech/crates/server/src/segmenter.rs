//! Speech segmentation: the voice activity detector plus a pre-roll, so quiet first words survive.
//!
//! The detector starts an utterance 2 windows + min speech before the window in which it is sure of speech, so a first
//! word too quiet or short to make it sure is lost. The segmenter keeps recent audio and starts the utterance `preroll`
//! before that window, never reaching back into the previous utterance.
//!
//! If a client stops sending mid-utterance, the server calls `flush` once `stalled`, so the utterance still ends on time.
//!
//! **Looking ahead.** An utterance ends a whole pause (0.8 s, and `linger`) after the last word, and what it holds is known long
//! before: the detector cuts it at a point fixed by where the silence began. After `PAUSE` windows of silence,
//! `Event::Pause` carries the utterance as it will be if nobody speaks on. The server decodes it at once and uses the
//! text only if the utterance's samples turn out equal.
//!
//! The end-of-speech pause changes per connection with `set_silence`, at the next point outside an utterance, with a new
//! detector; sample indices go on through `base`.

use crate::vad::{samples, Detector, WINDOW};

pub use crate::vad::RATE;
pub const MIN_SILENCE: f32 = 0.3;
pub const MAX_SILENCE: f32 = 2.0;
const STALL_MARGIN: f32 = 0.3;
/// Windows of silence before `Event::Pause`: 0.192 s, below `MIN_SILENCE`.
const PAUSE: usize = 6;
/// An utterance may last as long as it likes; the recognizer takes some 30 s at a time. After `PIECE` samples it is given what
/// there is at the next pause the speaker goes on after, and at `MOST` without one, at the quietest moment of the last
/// `SEARCH` windows. Whether the utterance has ended has nothing to do with it.
const PIECE: usize = 10 * RATE;
const MOST: usize = 24 * RATE;
const SEARCH: usize = 6 * RATE / WINDOW;
/// Samples kept before a cut, for what hears the end of a turn.
const KEPT: usize = 8 * RATE;

#[derive(Debug, PartialEq)]
pub enum Event {
    Start,
    /// A pause began: the utterance, should it end here.
    Pause(Vec<f32>),
    /// The speaker went on after a pause.
    Resume,
    /// The speaker goes on, and this much of the utterance is over: its text can be made now. What follows holds the rest.
    Piece(Vec<f32>),
    End(Vec<f32>),
}

#[derive(Clone)]
pub struct Settings {
    pub threshold: f32,
    pub silence: f32,
    pub min_speech: f32,
    pub preroll_ms: f32,
    /// Added to `silence`. Silero 4, which this service had first, went on hearing speech for some tenths of a second
    /// after it; Silero 6 stops with the voice. In meetings people who pause to think are cut off as often as before
    /// with this much (at 0.8 s), and half as often again without it.
    pub linger: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { threshold: 0.5, silence: 0.8, min_speech: 0.15, preroll_ms: 750.0, linger: 0.25 }
    }
}

impl Settings {
    fn detector(&self) -> Detector {
        Detector::new(self.threshold, self.silence + self.linger, self.min_speech)
    }
}

/// The recent audio when speech was detected.
struct Snapshot {
    detected: usize,
    start: usize,
    audio: Vec<f32>,
}

/// How an utterance sounded: seconds from its first speech to its last, of silence after it, and how sure the detector was
/// on average that there was speech in it (0 to 1): throat noises make it less sure than words.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shape {
    pub spoken: f32,
    pub silent: f32,
    pub voice: f32,
}

/// Windows before the one in which speech was detected that count for `Shape::voice`.
const RISING: usize = 4;

/// The utterance in progress.
struct Current {
    /// Index of `audio`'s first sample.
    begin: usize,
    audio: Vec<f32>,
    /// Where the finished utterance, or what is left of it, will start.
    cut: usize,
    /// Where the utterance began.
    first: usize,
    /// Where the pause now going on, or the last, ends it.
    end: usize,
}

pub struct Segmenter {
    settings: Settings,
    preroll: usize,
    vad: Detector,
    /// `Pause` was said, and nobody has spoken since.
    paused: bool,
    /// History kept: the pre-roll and the detector's own look-back.
    keep: usize,
    next_silence: Option<f32>,
    /// Utterances started so far, never reset: tells a stale interim from a current one.
    pub utterances: u64,
    /// Index of the detector's sample 0.
    base: usize,
    pending: Vec<f32>,
    history: Vec<f32>,
    history_start: usize,
    /// Samples given to the detector since the last reset.
    fed: usize,
    pub speaking: bool,
    snapshot: Option<Snapshot>,
    previous_end: usize,
    current: Option<Current>,
    /// Samples fed since speech was detected.
    pub since_start: usize,
    /// The detector's probabilities: the last few before an utterance, then all of it.
    voiced: Vec<f32>,
    /// The shape of the utterance that ended last.
    pub shape: Shape,
}

impl Segmenter {
    pub fn new(settings: Settings) -> Self {
        let preroll = (RATE as f32 * settings.preroll_ms.max(0.0) / 1000.0) as usize;
        Segmenter {
            vad: settings.detector(),
            paused: false,
            keep: preroll + RATE,
            preroll,
            settings,
            next_silence: None,
            utterances: 0,
            base: 0,
            pending: vec![],
            history: vec![],
            history_start: 0,
            fed: 0,
            speaking: false,
            snapshot: None,
            previous_end: 0,
            current: None,
            since_start: 0,
            voiced: vec![],
            shape: Shape::default(),
        }
    }

    /// Takes these probabilities of speech, window by window, instead of the detector's own.
    #[cfg(test)]
    pub fn follow(&mut self, probabilities: impl DoubleEndedIterator<Item = f32>) {
        self.vad.script = probabilities.rev().collect();
    }

    pub fn silence(&self) -> f32 {
        self.settings.silence
    }

    /// The pause that ends an utterance, `MIN_SILENCE` to `MAX_SILENCE` (checked by the caller), from the next one on.
    pub fn set_silence(&mut self, seconds: f32) {
        self.next_silence = Some(seconds);
    }

    /// `set_silence`, and a longer one holds for the utterance in progress too: the speaker was interrupting, or began right
    /// after somebody else, when only a short pause was wanted.
    pub fn extend_silence(&mut self, seconds: f32) {
        if self.speaking && seconds > self.settings.silence {
            self.settings.silence = seconds;
            self.next_silence = None;
            self.vad.set_silence(seconds + self.settings.linger);
        } else {
            self.set_silence(seconds);
        }
    }

    /// What `silence` will be: the pending change, or the current value.
    pub fn next_silence(&self) -> f32 {
        self.next_silence.unwrap_or(self.settings.silence)
    }

    pub fn reset(&mut self) {
        self.vad.reset();
        self.paused = false;
        self.base = 0;
        self.pending.clear();
        self.history.clear();
        self.history_start = 0;
        self.fed = 0;
        self.speaking = false;
        self.snapshot = None;
        self.previous_end = 0;
        self.current = None;
        self.since_start = 0;
        self.voiced.clear();
    }

    /// Samples of the utterance so far, those no longer kept included.
    pub fn heard(&self) -> Option<usize> {
        self.current.as_ref().map(|current| current.begin + current.audio.len() - current.first)
    }

    /// The utterance from its sample `from` on, or from the first that is kept; with where that is.
    pub fn after(&self, from: usize) -> Option<(usize, &[f32])> {
        let current = self.current.as_ref()?;
        let from = from.max(current.begin - current.first);
        Some((from, current.audio.get(from + current.first - current.begin..)?))
    }

    /// The utterance so far, from as early as it may start, as far as it is kept; `None` outside one.
    pub fn partial(&self) -> Option<&[f32]> {
        self.current.as_ref().map(|current| &current.audio[..])
    }

    /// Mid-utterance, and no audio for longer than the pause.
    pub fn stalled(&self, idle: f32) -> bool {
        self.speaking && idle > self.settings.silence + STALL_MARGIN
    }

    /// Ends the utterance as if silence had arrived, for clients that stop sending in the middle of one.
    pub fn flush(&mut self) -> Vec<Event> {
        let mut events = vec![];
        let step = vec![0.0; RATE / 10];
        // Silero's probability decays over a few windows, then the pause must pass: at most the pause + 1 s.
        for _ in 0..((self.settings.silence + self.settings.linger + 1.0) * 10.0) as usize {
            events.extend(self.accept(&step));
            if !self.speaking {
                break;
            }
        }
        events
    }

    /// How long the utterance in progress has been silent, once `Event::Pause` was said for it.
    pub fn silent(&self) -> Option<f32> {
        self.vad.pause().filter(|_| self.paused).map(|(silent, _)| silent as f32 / RATE as f32)
    }

    /// Whether the utterance in progress has been silent for a pause of `seconds`, as one that ends it.
    pub fn lasted(&self, seconds: f32) -> bool {
        self.silent().is_some_and(|silent| silent >= seconds + self.settings.linger)
    }

    /// The shape of the utterance in progress.
    pub fn sounds(&self) -> Shape {
        let silent = self.vad.pause().map_or(0, |(silent, _)| silent);
        let voiced = &self.voiced[..self.voiced.len().saturating_sub(silent / WINDOW)];
        Shape {
            spoken: (self.since_start as f32 - silent as f32) / RATE as f32 + self.settings.min_speech,
            silent: silent as f32 / RATE as f32,
            voice: voiced.iter().sum::<f32>() / voiced.len().max(1) as f32,
        }
    }

    /// Ends the utterance in the middle of its pause, with what `Event::Pause` said of it.
    pub fn finish(&mut self) -> Option<Event> {
        let shape = self.sounds();
        let (start, audio) = self.vad.end()?;
        self.shape = shape;
        Some(self.ended(start, audio))
    }

    /// Feeds 16 kHz audio of any length.
    pub fn accept(&mut self, samples: &[f32]) -> Vec<Event> {
        let mut events = vec![];
        self.pending.extend_from_slice(samples);
        let pending = std::mem::take(&mut self.pending);
        let mut windows = pending.chunks_exact(WINDOW);
        for window in &mut windows {
            self.window(window, &mut events);
        }
        self.pending = windows.remainder().to_vec();
        events
    }

    fn window(&mut self, window: &[f32], events: &mut Vec<Event>) {
        if !self.speaking {
            self.apply_silence();
        }
        let shape = self.sounds();
        let ended = self.vad.accept(window);
        if !self.speaking && self.voiced.len() > RISING {
            self.voiced.remove(0);
        }
        self.voiced.push(self.vad.last);
        self.fed += WINDOW;
        self.history.extend_from_slice(window);
        if self.history.len() > self.keep {
            let drop = self.history.len() - self.keep;
            self.history.drain(..drop);
            self.history_start += drop;
        }
        if let (true, Some(current)) = (self.speaking, &mut self.current) {
            current.audio.extend_from_slice(window);
            self.since_start += WINDOW;
        }
        if let (Some(start), false) = (self.vad.speaking(), self.speaking) {
            self.start(self.base + start);
            events.push(Event::Start);
        }
        if let Some((start, audio)) = ended {
            self.shape = Shape { silent: shape.silent + WINDOW as f32 / RATE as f32, ..shape };
            let event = self.ended(start, audio);
            events.push(event);
        }
        match self.vad.pause() {
            Some((silent, end)) if silent >= PAUSE * WINDOW && !self.paused => {
                self.paused = true;
                let end = self.base + end;
                if let Some(current) = &mut self.current {
                    current.end = end;
                }
                events.extend(self.ahead(end).map(Event::Pause));
            }
            None if self.paused => {
                self.paused = false;
                let end = self.current.as_ref().filter(|current| current.end - current.cut >= PIECE).map(|current| current.end);
                events.push(end.and_then(|end| self.split(end)).unwrap_or(Event::Resume));
            }
            None if self.current.as_ref().is_some_and(|current| self.fed - current.cut >= MOST) => {
                let last = &self.voiced[self.voiced.len().saturating_sub(SEARCH)..];
                let quietest = (0..last.len()).min_by(|a, b| last[*a].total_cmp(&last[*b])).unwrap_or(0);
                let end = self.fed - (last.len() - quietest) * WINDOW + WINDOW / 2;
                events.extend(self.split(end));
            }
            _ => {}
        }
    }

    /// Ends a piece of the utterance at sample `end`; the utterance goes on.
    fn split(&mut self, end: usize) -> Option<Event> {
        let piece = self.ahead(end)?;
        let current = self.current.as_mut()?;
        current.cut = end;
        let begin = end.saturating_sub(KEPT).max(current.begin);
        current.audio.drain(..begin - current.begin);
        current.begin = begin;
        self.snapshot = None; // what came before the utterance went with its first piece
        self.vad.split(end - self.base);
        Some(Event::Piece(piece))
    }

    /// The detector cut `audio` out, from its sample `start` on.
    fn ended(&mut self, start: usize, audio: Vec<f32>) -> Event {
        let start = self.base + start;
        self.speaking = false;
        self.paused = false;
        self.current = None;
        self.voiced.clear();
        let end = start + audio.len();
        let whole = self.extend(start, audio);
        self.previous_end = end;
        Event::End(whole)
    }

    fn apply_silence(&mut self) {
        if let Some(silence) = self.next_silence.take() {
            self.settings.silence = silence;
            self.vad = self.settings.detector();
            self.base = self.fed;
        }
    }

    /// Speech was detected; the detector has the utterance start at `start`.
    fn start(&mut self, start: usize) {
        self.speaking = true;
        self.utterances += 1;
        self.since_start = 0;
        let floor = self.history_start.max(self.previous_end);
        // For the interims: earlier than the finished utterance by as much as the detector looks back.
        let look_back = 2 * WINDOW + samples(self.settings.min_speech);
        let begin = self.fed.saturating_sub(self.preroll + look_back).max(floor);
        // Where `extend` will have it start.
        let cut = if self.preroll == 0 { start } else { self.fed.saturating_sub(self.preroll).max(floor).min(start) };
        self.current = Some(Current { begin, audio: self.history[begin - self.history_start..].to_vec(), cut, first: begin, end: begin });
        self.snapshot = Some(Snapshot { detected: self.fed, start: self.history_start, audio: self.history.clone() });
    }

    /// The utterance if it ends at `end`.
    fn ahead(&self, end: usize) -> Option<Vec<f32>> {
        let current = self.current.as_ref()?;
        current.audio.get(current.cut.checked_sub(current.begin)?..end.checked_sub(current.begin)?).map(<[f32]>::to_vec)
    }

    fn extend(&mut self, start: usize, audio: Vec<f32>) -> Vec<f32> {
        let Some(snapshot) = self.snapshot.take() else { return audio };
        if self.preroll == 0 || start < snapshot.start || start > snapshot.start + snapshot.audio.len() {
            return audio; // no pre-roll, or a continuation after a long utterance was split
        }
        let begin = snapshot.detected.saturating_sub(self.preroll).max(snapshot.start).max(self.previous_end);
        if begin >= start {
            return audio;
        }
        let mut out = snapshot.audio[begin - snapshot.start..start - snapshot.start].to_vec();
        out.extend(audio);
        out
    }
}
