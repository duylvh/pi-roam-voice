//! Ends an utterance before its whole pause has passed, when the speaker sounds finished, and lets it last longer when
//! not: the engine's `Ends`, asked from the pause's first 0.2 s on, again and again while it lasts. Off unless somebody
//! asks for it (`VOICE_TURN_END`, or `turn` in a client's `vad`). The segmenter's pause is then the longest wait.
//!
//! **Without an answer the fixed pause decides**, as if this were off: while the model is downloaded or loaded, when it
//! fails, and where it is too slow to answer in time. The first answer in a pause puts it in charge.
//!
//! **The words have a say:** after "and", "the", "und dann" (`cues.rs`) it waits the longest pause, whatever the model hears.
//!
//! It never waits for the model: the question goes to a thread of its own, and an answer that comes after the speaker
//! went on is dropped. The text is there by then: it was decoded when the pause began.

use crate::cues::unfinished;
use crate::segmenter::{Event, Segmenter, Shape, RATE};
use crate::vad::WINDOW;
use crate::speech::Speech;
use speech_engine::{Heard, Said};
use std::sync::Arc;
use tokio::task::JoinHandle;

/// From this much silence on (seconds) this sure is enough: sure, it is sent at once; unsure, after about the usual pause;
/// and only somebody who clearly goes on gets the whole of the longest wait.
const ENOUGH: &[(f32, f32)] = &[(0.0, 0.7), (0.6, 0.6), (1.0, 0.45), (1.3, 0.35)];
/// The same for a word alone, less than `WORD` seconds of speech: "Ja." tells the model little (0.25 to 0.5), and is a whole answer.
const ENOUGH_WORD: &[(f32, f32)] = &[(0.0, 0.7), (0.6, 0.6), (1.0, 0.25)];
const WORD: f32 = 0.6;

/// Less sure than this at the end of a pause: they go on (`Turn::open`). Of real calls' pauses of a second and more this knows
/// half, and takes 2 to 4 of 100 true ends for such; the words alone know a sixth of them. A word alone tells the model
/// little: it is judged by less.
const OPEN: f32 = 0.3;
const OPEN_WORD: f32 = 0.2;

/// Samples of silence between two questions.
const AGAIN: usize = 3 * WINDOW;
/// More than `MOST_NEW` samples it has not heard yet: it begins anew with the last `NEW`. It looks back 6 s.
const MOST_NEW: usize = 12 * RATE;
const NEW: usize = 8 * RATE;

fn enough(spoken: f32, silent: f32, sure: f32) -> bool {
    let steps = if spoken < WORD { ENOUGH_WORD } else { ENOUGH };
    steps.iter().rev().find(|(from, _)| silent >= *from).is_some_and(|(_, least)| sure >= *least)
}

/// What the model has heard of an utterance: goes to the thread and comes back with the answer.
#[derive(Default)]
struct Hearing {
    utterance: u64,
    /// Which sample of the utterance `samples` begins with: only the latest are kept.
    first: usize,
    samples: Vec<f32>,
    heard: Heard,
}

pub struct Endings {
    speech: Arc<Speech>,
    /// The words have a say: what is spoken may be English or German (`cues.rs`).
    pub words: bool,
    pub on: bool,
    /// The pause that ends an utterance while the model does not answer.
    fixed: f32,
    /// It failed: it is not asked again on this connection.
    broken: bool,
    answered: Option<Answer>,
    /// The utterance the words kept from ending when the model would have ended it.
    held: u64,
    /// The model's last answer in the pause now going on.
    latest: Option<f32>,
    /// Why the utterance now ending does.
    why: Option<Why>,
    hearing: Option<Hearing>,
    asked: Option<JoinHandle<Option<(Hearing, f32)>>>,
    /// Samples of the utterance at the last question.
    last: usize,
}

impl Endings {
    pub fn new(speech: Arc<Speech>, asked: Asked) -> Self {
        let mut endings = Endings {
            fixed: speech.pause(), speech, words: true, on: false, broken: false, answered: None, held: 0, latest: None, why: None, hearing: None, asked: None, last: 0,
        };
        endings.set(Asked { turn: asked.turn.or(Some(endings.speech.turn_end)), ..asked });
        // With a fixed pause it is asked as well: whether somebody goes on.
        endings.speech.load_ends();
        endings
    }

    /// What is left out stays as it is.
    pub fn set(&mut self, asked: Asked) {
        self.fixed = asked.fixed.unwrap_or(self.fixed);
        if let Some(on) = asked.turn {
            self.on = on;
            if on {
                self.speech.want_ends();
            }
        }
    }

    /// `Segmenter::stalled`: no audio comes, so there is nothing to ask about, and the fixed pause counts.
    pub fn stalled(&self, segmenter: &Segmenter, idle: f32) -> bool {
        let earlier = if self.on { (segmenter.silence() - self.fixed).max(0.0) } else { 0.0 };
        segmenter.stalled(idle + earlier)
    }

    /// The model's answer in this pause of `silent` seconds, and the silence there was when it was asked.
    fn heard_from(&self, segmenter: &Segmenter, silent: f32) -> Option<(f32, f32)> {
        let answer = self.answered.as_ref().filter(|answer| answer.utterance == segmenter.utterances)?;
        let since = since(segmenter, answer.samples)?;
        // A pause shorter than what passed since is another one.
        (since < silent).then_some((answer.sure, silent - since))
    }

    /// After the segmenter took audio: asks when it is time to, and ends the utterance when enough is known. `said`:
    /// what was said up to this pause, once it is decoded.
    pub fn listen(&mut self, segmenter: &mut Segmenter, said: Option<&Said>) -> Option<Event> {
        // None of an earlier pause; that of an utterance just ended stays for `why`.
        if segmenter.speaking {
            self.latest = segmenter.silent().and_then(|silent| self.heard_from(segmenter, silent)).map(|(sure, _)| sure);
        }
        let event = self.decide(segmenter, said);
        if event.is_none() && segmenter.silent().is_some() {
            self.ask(segmenter);
        }
        event
    }

    /// The model answered.
    pub fn answered(&mut self, answer: Answer, segmenter: &mut Segmenter, said: Option<&Said>) -> Option<Event> {
        self.answered = Some(answer);
        self.latest = segmenter.silent().and_then(|silent| self.heard_from(segmenter, silent)).map(|(sure, _)| sure);
        self.decide(segmenter, said)
    }

    fn decide(&mut self, segmenter: &mut Segmenter, said: Option<&Said>) -> Option<Event> {
        let silent = segmenter.silent().filter(|_| self.on)?;
        let usual = segmenter.lasted(self.fixed);
        let why = match self.heard_from(segmenter, silent) {
            None if usual => Why::NoAnswer,
            Some((sure, asked)) if enough(segmenter.sounds().spoken, asked, sure) => match said {
                // The words come a moment later than the first answer at times; without a recognizer they never do.
                None if !usual => return None,
                Some(said) if self.words && unfinished(&said.text) => {
                    self.held = segmenter.utterances;
                    return None;
                }
                _ => Why::Finished(sure),
            },
            _ => return None,
        };
        self.why = Some(why);
        segmenter.finish()
    }

    /// Why the utterance that just ended did, for the log and the client.
    pub fn why(&mut self, segmenter: &Segmenter) -> Turn {
        let why = self.why.take().unwrap_or(if self.on { Why::Longest(self.held == segmenter.utterances) } else { Why::Pause });
        Turn { why, words: self.words, sure: self.latest.take(), shape: segmenter.shape }
    }

    fn ask(&mut self, segmenter: &Segmenter) {
        if self.asked.is_some() || self.broken || !self.speech.ends.ready() {
            return;
        }
        let Some(heard) = segmenter.heard() else { return };
        let mut hearing = self.hearing.take().filter(|hearing| hearing.utterance == segmenter.utterances).unwrap_or_else(|| {
            self.last = 0;
            Hearing { utterance: segmenter.utterances, ..Default::default() }
        });
        if heard < self.last + AGAIN {
            self.hearing = Some(hearing);
            return;
        }
        self.last = heard;
        let next = hearing.first + hearing.samples.len();
        // Long speech without a pause: its last seconds are all the model looks at, and all it need catch up on.
        let from = if heard - next > MOST_NEW { heard - NEW } else { next };
        let Some((from, audio)) = segmenter.after(from) else { return };
        if from != next {
            hearing = Hearing { utterance: hearing.utterance, first: from, ..Default::default() };
        }
        hearing.samples.extend_from_slice(audio);
        let speech = self.speech.clone();
        self.asked = Some(tokio::task::spawn_blocking(move || match speech.finished(&mut hearing.heard, &hearing.samples) {
            Ok(sure) => {
                hearing.first += hearing.heard.trim(&mut hearing.samples);
                Some((hearing, sure))
            }
            Err(error) => {
                eprintln!("endings: {error:#}");
                None
            }
        }));
    }

    /// The next answer; never, when nothing was asked. May be dropped and called again at any point.
    pub async fn answer(&mut self) -> Answer {
        let Some(asked) = &mut self.asked else { return std::future::pending().await };
        let answer = asked.await.ok().flatten();
        self.asked = None;
        match answer {
            Some((hearing, sure)) => {
                let answer = Answer { utterance: hearing.utterance, samples: hearing.first + hearing.samples.len(), sure };
                self.hearing = Some(hearing);
                answer
            }
            None => {
                self.broken = true;
                Answer { utterance: 0, samples: 0, sure: 0.0 }
            }
        }
    }
}

/// What a client asks for: `turn`, and the pause that counts while the model does not answer.
#[derive(Clone, Copy, Default)]
pub struct Asked {
    pub turn: Option<bool>,
    pub fixed: Option<f32>,
}

/// Seconds of the utterance in progress after its first `samples`.
fn since(segmenter: &Segmenter, samples: usize) -> Option<f32> {
    Some(segmenter.heard()?.checked_sub(samples)? as f32 / RATE as f32)
}

/// How sure the model is that the speaker had finished `samples` into the utterance.
pub struct Answer {
    utterance: u64,
    samples: usize,
    sure: f32,
}

/// Why an utterance ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Why {
    /// It sounds finished: how sure the model was.
    Finished(f32),
    /// The model gave no answer in time: the fixed pause.
    NoAnswer,
    /// The longest wait passed; whether the words kept it waiting.
    Longest(bool),
    /// The fixed pause, nothing else being asked for.
    Pause,
}

/// An utterance that ended, for the log: how, and how it sounded. Never what was said.
#[derive(Clone, Copy, Debug)]
pub struct Turn {
    pub why: Why,
    words: bool,
    /// How finished it sounded to the model at the end of its pause.
    pub sure: Option<f32>,
    pub shape: Shape,
}

impl Turn {
    /// Whether they clearly go on: the model says so, or `text` ends where nobody stops.
    pub fn open(&self, text: &str) -> bool {
        let least = if self.shape.spoken < WORD { OPEN_WORD } else { OPEN };
        !text.is_empty() && (self.words && unfinished(text) || (!matches!(self.why, Why::Finished(_)) && self.sure.is_some_and(|sure| sure < least)))
    }

    fn model(&self) -> String {
        self.sure.map_or("no answer".into(), |sure| format!("{sure:.2}"))
    }

    /// One line about it once `said` is known; `noise`: it was taken for no words.
    pub fn line(&self, said: &Said, noise: bool) -> String {
        let why = match self.why {
            Why::Finished(sure) => format!("sounds finished ({sure:.2})"),
            Why::NoAnswer => "fixed pause, the model gave no answer".into(),
            Why::Longest(held) => format!("longest wait ({}{})", self.model(), if held { ", the words want more" } else { "" }),
            Why::Pause => format!("fixed pause ({})", self.model()),
        };
        let Shape { spoken, silent, voice } = self.shape;
        let end = if said.text.is_empty() { "nothing recognized" } else if noise { "dropped as noise" } else if self.words && unfinished(&said.text) { "the words end open" } else if self.open(&said.text) { "sounds unfinished" } else { "sent" };
        format!("{end}: {why} after {silent:.2} s of silence; {spoken:.1} s of speech, {} words, recognizer {:.2}, voice {voice:.2}", said.text.split_whitespace().count(), said.sure)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::Models;
    use crate::segmenter::Settings;
    use crate::speech::Naturals;
    use speech_engine::{Ends, ModelFile};
    use std::sync::Mutex;

    /// Says one of these after another, and that nothing follows; notes how much it was given.
    struct Script(Mutex<(Vec<f32>, Vec<usize>)>);
    impl Ends for Script {
        fn finished(&self, _: &mut Heard, samples: &[f32]) -> f32 {
            if samples.is_empty() {
                return 0.0; // loaded ahead, nobody spoke
            }
            let mut script = self.0.lock().unwrap();
            script.1.push(samples.len());
            if script.0.is_empty() { 0.0 } else { script.0.remove(0) }
        }
    }

    fn speech(name: &str, says: Vec<f32>) -> (Arc<Speech>, Arc<Script>) {
        let dir = std::env::temp_dir().join(format!("pi-speech-endings-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("model"), "x").unwrap();
        let file: &'static ModelFile = Box::leak(Box::new(ModelFile { path: "model", url: "", size: 1, sha256: "00000000" }));
        let models = |name: &str| Arc::new(Models::of(dir.join(name), vec![file], &[]));
        let script = Arc::new(Script(Mutex::new((says, vec![]))));
        let speech = Speech::new(models("none"), models("none"), models(""), Naturals::new(models("none"), dir.join("voices")));
        speech.hears_ends_with(script.clone());
        (speech, script)
    }

    /// Speech for `spoken` windows of 32 ms, then `silent` ones, over and over; the events, and when each came (windows).
    async fn run(speech: Arc<Speech>, on: bool, pattern: &[(usize, usize)]) -> Vec<(usize, Event)> {
        let mut endings = Endings::new(speech, Asked { turn: Some(on), fixed: None });
        talk(&mut endings, pattern, true).await
    }

    fn said(text: &str) -> Said {
        Said { text: text.into(), sure: 0.9, least: 0.8 }
    }

    /// `run` on a connection there is already; without `wait` no answer ever comes in time.
    async fn talk(endings: &mut Endings, pattern: &[(usize, usize)], wait: bool) -> Vec<(usize, Event)> {
        words(endings, pattern, wait, &said("I looked at it.")).await
    }

    /// `talk`, with what was said.
    async fn words(endings: &mut Endings, pattern: &[(usize, usize)], wait: bool, said: &Said) -> Vec<(usize, Event)> {
        let mut segmenter = Segmenter::new(Settings { silence: 2.0, ..Default::default() });
        let probabilities: Vec<f32> = pattern.iter().flat_map(|(spoken, silent)| [vec![0.9; *spoken], vec![0.0; *silent]].concat()).collect();
        segmenter.follow(probabilities.clone().into_iter());
        let mut events = vec![];
        for window in 0..probabilities.len() {
            let sound: Vec<f32> = (0..512).map(|n| (window * 512 + n) as f32 * 1e-6).collect();
            events.extend(segmenter.accept(&sound).into_iter().map(|event| (window, event)));
            events.extend(endings.listen(&mut segmenter, Some(said)).map(|event| (window, event)));
            if wait && endings.asked.is_some() {
                let answer = endings.answer().await;
                events.extend(endings.answered(answer, &mut segmenter, Some(said)).map(|event| (window, event)));
            }
        }
        events
    }

    fn ends(events: &[(usize, Event)]) -> Vec<(usize, &Vec<f32>)> {
        events.iter().filter_map(|(at, event)| if let Event::End(samples) = event { Some((*at, samples)) } else { None }).collect()
    }

    #[test]
    fn less_is_enough_the_longer_it_is_silent() {
        assert!(enough(3.0, 0.2, 0.95) && !enough(3.0, 0.2, 0.5) && enough(3.0, 1.3, 0.4) && !enough(3.0, 1.9, 0.1));
        assert!(enough(0.4, 1.0, 0.3) && !enough(0.4, 0.9, 0.3), "a word alone");
        for steps in [ENOUGH, ENOUGH_WORD] {
            assert!(steps.windows(2).all(|two| two[0].0 < two[1].0 && two[0].1 > two[1].1));
        }
    }

    #[tokio::test]
    async fn sent_at_once_when_finished_and_waited_for_when_not() {
        let pattern = [(30, 100), (30, 100)];
        // The first is finished at the first question; the second never is.
        let (speech, script) = speech("both", vec![0.99]);
        let events = run(speech.clone(), true, &pattern).await;
        let found = ends(&events);
        assert_eq!(found.len(), 2);
        assert!((30 + 6..30 + 9).contains(&found[0].0), "after 0.2 s: {}", found[0].0);
        assert!((160 + 69..160 + 73).contains(&found[1].0), "after the whole pause: {}", found[1].0);
        // The text was decoded for exactly these samples.
        let ahead: Vec<&Vec<f32>> = events.iter().filter_map(|(_, event)| if let Event::Pause(samples) = event { Some(samples) } else { None }).collect();
        assert_eq!(ahead, found.iter().map(|(_, samples)| *samples).collect::<Vec<_>>());
        let given = script.0.lock().unwrap().1.clone();
        assert!(given.len() > 15 && given.len() < 25, "asked every 0.1 s: {}", given.len());
        // Off: the pause alone ends it; the model only says whether they go on.
        let (speech, script) = self::speech("off", vec![0.99]);
        let events = run(speech, false, &pattern).await;
        assert!(ends(&events)[0].0 > 30 + 68 && !script.0.lock().unwrap().1.is_empty());
    }

    #[tokio::test]
    async fn a_pause_to_think_is_not_the_end() {
        let (speech, _) = speech("think", [vec![0.05; 15], vec![0.99]].concat());
        // 1.6 s of thinking, then the rest.
        let events = run(speech, true, &[(30, 50), (30, 60)]).await;
        let found = ends(&events);
        assert_eq!(found.len(), 1);
        assert!((110 + 6..110 + 14).contains(&found[0].0), "{}", found[0].0);
        assert!(found[0].1.len() > 105 * 512, "both parts in one: {}", found[0].1.len());
    }

    /// Windows from the last word to the end of the only utterance: 30 of speech, then silence.
    async fn wait_for(endings: &mut Endings, wait: bool) -> usize {
        endings.hearing = None; // another segmenter counts from 1 again
        endings.answered = None;
        let events = talk(endings, &[(30, 100)], wait).await;
        let found = ends(&events);
        assert_eq!(found.len(), 1);
        let ahead = events.iter().find_map(|(_, event)| if let Event::Pause(samples) = event { Some(samples) } else { None });
        assert_eq!(ahead, Some(found[0].1), "the text decoded ahead still fits");
        found[0].0 - 29
    }

    /// 0.8 s and the quarter more; 2 s and that.
    const FIXED: std::ops::Range<usize> = 33..36;
    const LONGEST: std::ops::Range<usize> = 70..74;

    #[tokio::test]
    async fn the_fixed_pause_decides_until_the_model_is_there() {
        let dir = std::env::temp_dir().join(format!("pi-speech-endings-late-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let body = b"model".to_vec();
        let (url, _) = crate::models::tests::serve(body.clone(), usize::MAX);
        let there = Arc::new(Models::of(dir.join("ends"), vec![crate::models::tests::file(url, &body, None)], &[]));
        let none = Arc::new(Models::of(dir.join("none"), vec![crate::models::tests::file("http://127.0.0.1:9/model".into(), &body, None)], &[]));
        let speech = Speech::new(none.clone(), none.clone(), there.clone(), Naturals::new(none, dir.join("voices")));
        speech.hears_ends_with(Arc::new(Script(Mutex::new((vec![], vec![])))));
        let mut endings = Endings::new(speech.clone(), Asked { turn: Some(false), fixed: None });
        endings.on = true; // without its download
        assert!(FIXED.contains(&wait_for(&mut endings, true).await), "missing: the usual pause");
        endings.set(Asked { turn: None, fixed: Some(1.2) });
        assert!((45..48).contains(&wait_for(&mut endings, true).await), "missing: the person's own");
        endings.set(Asked { turn: Some(true), fixed: Some(0.8) });
        while !there.ready() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        // On the same connection, nobody touched anything: it says "goes on", so the longest wait counts.
        assert!(LONGEST.contains(&wait_for(&mut endings, true).await), "there: it decides");
        assert!(FIXED.contains(&wait_for(&mut endings, false).await), "too slow to answer: the usual pause");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn the_fixed_pause_decides_when_the_model_fails() {
        let (speech, _) = speech("fails", vec![]);
        speech.forget_ends(); // it loads the file, which is none of a model
        let mut endings = Endings::new(speech, Asked { turn: Some(true), fixed: None });
        assert!(FIXED.contains(&wait_for(&mut endings, true).await));
        assert!(endings.broken && FIXED.contains(&wait_for(&mut endings, true).await), "and it is not asked again");
    }

    #[tokio::test]
    async fn a_stall_counts_by_the_fixed_pause() {
        let (speech, _) = speech("stall", vec![]);
        let mut segmenter = Segmenter::new(Settings { silence: 2.0, ..Default::default() });
        segmenter.follow(vec![0.9; 30].into_iter());
        segmenter.accept(&vec![0.1; 30 * 512]);
        let mut endings = Endings::new(speech, Asked { turn: Some(true), fixed: None });
        assert!(!endings.stalled(&segmenter, 1.0) && endings.stalled(&segmenter, 1.2));
        endings.set(Asked { turn: Some(false), fixed: None });
        assert!(!endings.stalled(&segmenter, 1.2) && endings.stalled(&segmenter, 2.4));
    }

    #[test]
    fn says_what_is_wrong_with_a_pause() {
        let parse = |body: serde_json::Value| crate::listen::parse_turn(&body);
        assert_eq!(parse(serde_json::json!({ "turn": true, "fixed": 9 })).err(), Some("fixed must be 0.3-2.0 s".into()));
        assert!(parse(serde_json::json!({})).is_ok_and(|asked| asked.turn.is_none() && asked.fixed.is_none()));
        assert!(parse(serde_json::json!({ "turn": false, "fixed": 1.2 })).is_ok_and(|asked| asked.turn == Some(false) && asked.fixed == Some(1.2)));
    }

    #[tokio::test]
    async fn words_that_want_more_wait_the_longest_pause() {
        let (speech, _) = speech("words", vec![0.99; 200]);
        for (text, waits) in [("Okay, um I've tried the", true), ("But", true), ("Und dann", true), ("Okay.", false), ("Mach das an.", false)] {
            let mut endings = Endings::new(speech.clone(), Asked { turn: Some(true), fixed: None });
            let events = words(&mut endings, &[(30, 100)], true, &said(text)).await;
            let at = ends(&events)[0].0 - 29;
            assert!(if waits { LONGEST.contains(&at) } else { (6..12).contains(&at) }, "{text}: {at}");
        }
    }

    #[tokio::test]
    async fn an_answer_too_late_counts_for_nothing() {
        let (speech, _) = speech("late", vec![]);
        let mut endings = Endings::new(speech, Asked { turn: Some(true), fixed: None });
        let whole = said("Fine.");
        let mut segmenter = Segmenter::new(Settings { silence: 2.0, ..Default::default() });
        segmenter.follow([vec![0.9; 30], vec![0.0; 10], vec![0.9; 10], vec![0.0; 8]].concat().into_iter());
        segmenter.accept(&vec![0.1; 40 * 512]);
        let answer = |segmenter: &Segmenter, samples: usize| Answer { utterance: segmenter.utterances, samples, sure: 1.0 };
        let samples = segmenter.partial().unwrap().len();
        segmenter.accept(&vec![0.1; 5 * 512]);
        assert!(endings.answered(answer(&segmenter, samples), &mut segmenter, Some(&whole)).is_none(), "somebody speaks");
        segmenter.accept(&vec![0.1; 13 * 512]);
        assert!(segmenter.silent().is_some() && endings.answered(answer(&segmenter, samples), &mut segmenter, Some(&whole)).is_none(), "another pause");
        let samples = segmenter.partial().unwrap().len();
        assert!(endings.answered(answer(&segmenter, samples), &mut segmenter, None).is_none(), "the words are not there yet");
        assert!(matches!(endings.listen(&mut segmenter, Some(&whole)), Some(Event::End(_))) && !segmenter.speaking);
        let turn = endings.why(&segmenter);
        assert_eq!((turn.why, turn.sure), (Why::Finished(1.0), Some(1.0)));
        assert!(turn.shape.silent > 0.2 && turn.shape.silent < 0.3 && (turn.shape.spoken - 1.6).abs() < 0.2 && turn.shape.voice > 0.7, "{:?}", turn.shape);
        assert!(endings.answered(answer(&segmenter, samples), &mut segmenter, Some(&whole)).is_none(), "it ended already");
    }

    #[tokio::test]
    async fn the_models_last_word_is_known_when_a_pause_ends_it() {
        for (on, silence) in [(false, 0.8), (true, 2.0)] {
            let (speech, _) = speech("last", vec![0.21; 60]);
            let mut endings = Endings::new(speech, Asked { turn: Some(on), fixed: None });
            let mut segmenter = Segmenter::new(Settings { silence, ..Default::default() });
            segmenter.follow([vec![0.9; 40], vec![0.0; 100]].concat().into_iter());
            let text = said("I looked at the file and");
            let turn = loop {
                let mut events = segmenter.accept(&vec![0.1; 512]);
                events.extend(endings.listen(&mut segmenter, Some(&text)));
                if events.iter().any(|event| matches!(event, Event::End(_))) {
                    break endings.why(&segmenter);
                }
                if endings.asked.is_some() {
                    let answer = endings.answer().await;
                    assert!(endings.answered(answer, &mut segmenter, Some(&text)).is_none());
                }
            };
            assert_eq!(turn.sure, Some(0.21), "{on}");
            assert!(turn.open("I looked at it.") && (turn.shape.silent - silence - 0.25).abs() < 0.05, "{on}: {:?}", turn.shape);
        }
    }

    #[tokio::test]
    async fn a_longer_wait_holds_for_the_utterance_in_progress() {
        let (speech, _) = speech("longer", vec![0.2; 60]);
        let mut endings = Endings::new(speech, Asked { turn: Some(false), fixed: None });
        // He talks over her: a pause of 0.8 s. She stops, and it may last 2 s again.
        let mut segmenter = Segmenter::new(Settings::default());
        segmenter.follow([vec![0.9; 40], vec![0.0; 100]].concat().into_iter());
        let mut ended = None;
        for window in 0..140 {
            if window == 20 {
                endings.set(Asked { turn: Some(true), fixed: Some(0.8) });
                segmenter.extend_silence(2.0);
            }
            let mut events = segmenter.accept(&vec![0.1; 512]);
            events.extend(endings.listen(&mut segmenter, Some(&said("No, I think um"))));
            if endings.asked.is_some() {
                let answer = endings.answer().await;
                events.extend(endings.answered(answer, &mut segmenter, Some(&said("No, I think um"))));
            }
            if events.iter().any(|event| matches!(event, Event::End(_))) {
                ended.get_or_insert(window - 39);
            }
        }
        assert!(LONGEST.contains(&ended.unwrap()), "{ended:?}");
        // A shorter one waits for the next.
        segmenter.extend_silence(0.8);
        assert_eq!((segmenter.silence(), segmenter.next_silence()), (2.0, 0.8));
    }

    #[test]
    fn the_log_says_why_and_not_what() {
        let shape = Shape { spoken: 2.31, silent: 0.42, voice: 0.88 };
        let line = |why, text: &str, noise| Turn { why, words: true, sure: Some(0.9), shape }.line(&said(text), noise);
        assert_eq!(line(Why::Finished(0.81), "Open the secret file.", false), "sent: sounds finished (0.81) after 0.42 s of silence; 2.3 s of speech, 4 words, recognizer 0.90, voice 0.88");
        assert!(line(Why::Longest(true), "Open the", false).starts_with("the words end open: longest wait (0.90, the words want more)"));
        assert!(line(Why::Finished(0.7), "Yeah.", true).starts_with("dropped as noise: "));
        assert!(line(Why::Pause, "", false).starts_with("nothing recognized: fixed pause (0.90) after"));
        let turn = |why, sure, spoken| Turn { why, words: true, sure, shape: Shape { spoken, ..shape } };
        // Vietnamese "to" is "big": English words count only where English may be spoken.
        let vietnamese = |words| Turn { words, ..turn(Why::Pause, Some(0.9), 2.0) }.open("Cái này to");
        assert!(vietnamese(true) && !vietnamese(false));
        assert!(turn(Why::Pause, Some(0.21), 2.7).open("No, I looked") && turn(Why::Longest(false), Some(0.21), 2.7).open("No, I looked"));
        assert!(turn(Why::Pause, None, 2.7).open("No, I think um") && turn(Why::Pause, Some(0.8), 2.7).open("But"), "the words suffice");
        assert!(!turn(Why::Pause, Some(0.27), 0.4).open("Ja.") && !turn(Why::Pause, Some(0.5), 2.7).open("I looked.") && !turn(Why::NoAnswer, None, 2.7).open("I looked."));
        assert!(!turn(Why::Pause, Some(0.1), 2.7).open(""), "nothing was said");
    }
}
