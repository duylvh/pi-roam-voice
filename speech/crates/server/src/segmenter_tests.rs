//! The segmenter with the real detector and voices: `PI_SPEECH_MODELS=<folder> cargo test --release -- --ignored`
//! (`pi-speech download` fills the folder).

use super::segmenter::*;
use rand::{rngs::StdRng, SeedableRng};
use rand_distr::{Distribution, Normal};
use speech_engine::{Sentence, Stt, Tts, SAMPLE_RATE};
use std::path::PathBuf;
use std::sync::OnceLock;

fn dir() -> PathBuf {
    std::env::var("PI_SPEECH_MODELS").expect("PI_SPEECH_MODELS names the model folder").into()
}

fn tts() -> &'static dyn Tts {
    static TTS: OnceLock<Box<dyn Tts>> = OnceLock::new();
    &**TTS.get_or_init(|| speech_engine::load_tts(&dir()).unwrap())
}

fn hear(samples: &[f32]) -> String {
    static STT: OnceLock<Box<dyn Stt>> = OnceLock::new();
    STT.get_or_init(|| speech_engine::load_stt(&dir()).unwrap()).transcribe(samples, &false.into()).unwrap().unwrap().to_lowercase()
}

fn segmenter(preroll_ms: f32) -> Segmenter {
    Segmenter::new(Settings { preroll_ms, ..Default::default() })
}

/// `text` said at 16 kHz, without the silence around it.
fn say(text: &str, voice: &str) -> Vec<f32> {
    let mut audio = vec![];
    // One call at a time, as the trait promises its engines.
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    let sentence = Sentence { text, voice, speed: 1.05, language: "en", seed: Some(7) };
    tts().say(&sentence, &false.into(), &mut |chunk| audio.extend_from_slice(chunk)).unwrap();
    let step = SAMPLE_RATE as f64 / RATE as f64;
    let audio: Vec<f32> = (0..(audio.len() as f64 / step) as usize)
        .map(|n| {
            let (at, part) = ((n as f64 * step) as usize, (n as f64 * step).fract() as f32);
            audio[at] * (1.0 - part) + audio.get(at + 1).unwrap_or(&0.0) * part
        })
        .collect();
    let first = audio.iter().position(|s| s.abs() > 0.01).unwrap();
    let last = audio.iter().rposition(|s| s.abs() > 0.01).unwrap();
    audio[first..=last].to_vec()
}

fn pause(seconds: f32) -> Vec<f32> {
    vec![0.0; (seconds * RATE as f32) as usize]
}

/// `parts` one after another over a faint noise floor.
fn scene(parts: &[&[f32]], seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let noise = Normal::new(0.0f32, 0.0005).unwrap();
    parts.concat().iter().map(|sample| sample + noise.sample(&mut rng)).collect()
}

fn run(segmenter: &mut Segmenter, audio: &[f32]) -> Vec<Event> {
    audio.chunks(1600).flat_map(|frame| segmenter.accept(frame)).collect()
}

fn ends(events: Vec<Event>) -> Vec<Vec<f32>> {
    events.into_iter().filter_map(|event| if let Event::End(audio) = event { Some(audio) } else { None }).collect()
}

/// Where `part` starts in `audio`: a slice of it, no sample doubled or missing.
fn locate(audio: &[f32], part: &[f32]) -> usize {
    audio.windows(part.len()).position(|window| window == part).expect("a contiguous slice of the input")
}

/// Sound with what the reference made of it (`tests/fixtures/vad.py`): computed here, and any recordings beside it
/// (`more-*`, kept out of git).
pub fn recordings() -> Vec<(Vec<f32>, serde_json::Value)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let pcm = |name: &str| crate::listen::samples(&std::fs::read(dir.join(name)).unwrap());
    let json = |name: &str| std::fs::read(dir.join(name)).ok().map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).unwrap());
    let scene = crate::voicelike::scene().iter().map(|sample| *sample as f32 / 32768.0).collect();
    let mut all = vec![(scene, json("voicelike.json").unwrap())];
    for (index, more) in json("more.json").iter().flat_map(|more| more.as_array().unwrap()).enumerate() {
        all.push((pcm(&format!("more-{index}.pcm")), more.clone()));
    }
    all
}

/// `VOICELIKE=<file>`: writes the computed sound for `tests/fixtures/vad.py`.
#[test]
#[ignore = "writes a file"]
fn write_voicelike() {
    let Ok(file) = std::env::var("VOICELIKE") else { return };
    std::fs::write(file, crate::voicelike::scene().iter().flat_map(|sample| sample.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
}

/// From the same probabilities the same utterances as sherpa-onnx's detector cuts (Silero 4's then), from the same frame
/// on, to the sample; and each known at its pause.
#[test]
fn cuts_as_the_reference() {
    let (mut utterances, mut known) = (0, 0);
    for (audio, expected) in recordings() {
        for case in expected["cases"].as_array().unwrap() {
            let usual = Settings::default();
            let silence = case["silence"].as_f64().map_or(usual.silence, |silence| silence as f32);
            let mut segmenter = Segmenter::new(Settings { preroll_ms: case["preroll"].as_f64().unwrap() as f32, silence, linger: 0.0, ..usual });
            segmenter.follow(expected["followed"].as_array().unwrap().iter().map(|p| p.as_f64().unwrap() as f32));
            let (mut events, mut found, mut ahead, mut pieces) = (vec![], vec![], None, vec![]);
            for (index, frame) in audio.chunks(1600).enumerate() {
                for event in segmenter.accept(frame) {
                    match event {
                        Event::Start => events.push(serde_json::json!([false, index])),
                        Event::Pause(samples) => ahead = Some(samples),
                        Event::Resume => ahead = None,
                        Event::Piece(samples) => {
                            assert!(ahead.take().is_none_or(|ahead| ahead == samples), "it is decoded already");
                            pieces.extend(samples);
                        }
                        Event::End(samples) => {
                            let same = ahead.take().as_ref() == Some(&samples);
                            // In pieces or not, all of it once.
                            let samples = [std::mem::take(&mut pieces), samples].concat();
                            events.push(serde_json::json!([true, index]));
                            found.push((samples.len(), samples.iter().map(|s| s.abs() as f64).sum::<f64>()));
                            utterances += 1;
                            known += usize::from(same);
                        }
                    }
                }
            }
            let name = format!("{:.0} s, pre-roll {}, silence {}", audio.len() as f32 / RATE as f32, case["preroll"], case["silence"]);
            assert_eq!(serde_json::Value::from(events), case["events"], "{name}");
            for ((length, sum), other) in found.iter().zip(case["utterances"].as_array().unwrap()) {
                assert_eq!(*length as u64, other[0].as_u64().unwrap(), "{name}");
                assert!((sum - other[1].as_f64().unwrap()).abs() < 0.01, "{name}: other samples");
            }
        }
    }
    println!("{utterances} utterances, {known} known at their pause");
    assert!(known * 100 >= utterances * 95, "{known} of {utterances}");
}

/// However long somebody speaks: no end before theirs, the same pause after it, every sample once, and little of it kept.
#[test]
fn long_speech_ends_as_short_speech_does() {
    // Windows of speech and silence: pauses every few seconds; 70 s without any; a cough's worth at the end.
    let busy: Vec<(usize, usize)> = (0..40).map(|n| (90 + n * 7 % 80, 8 + n % 20)).collect();
    let cases = [vec![(60, 0)], busy.clone(), vec![(2200, 0)], [busy, vec![(2200, 9), (12, 0)]].concat()];
    let mut waits = vec![];
    for pattern in cases {
        let mut probabilities = vec![0.0; 40];
        for (spoken, silent) in &pattern {
            // Quieter for a moment every second and a half: where to cut when nothing else is offered.
            probabilities.extend((0..*spoken).map(|n| if n % 47 == 46 { 0.6 } else { 0.95 }));
            probabilities.extend(vec![0.0; *silent]);
        }
        let last = probabilities.len() - pattern.last().unwrap().1; // the last word's end
        probabilities.extend(vec![0.0; 60]);
        let audio: Vec<f32> = (0..probabilities.len() * 512).map(|n| (n % 65_536) as f32 / 65_536.0 + (n / 65_536) as f32).collect();
        let mut segmenter = Segmenter::new(Settings::default());
        segmenter.follow(probabilities.into_iter());
        let (mut whole, mut ends, mut longest, mut kept) = (vec![], vec![], 0, 0);
        for (window, sound) in audio.chunks(512).enumerate() {
            for event in segmenter.accept(sound) {
                match event {
                    Event::Piece(samples) => {
                        longest = longest.max(samples.len());
                        whole.extend(samples);
                    }
                    Event::End(samples) => {
                        longest = longest.max(samples.len());
                        whole.extend(samples);
                        ends.push(window - last);
                    }
                    _ => {}
                }
            }
            kept = kept.max(segmenter.partial().map_or(0, <[f32]>::len));
        }
        assert_eq!(ends.len(), 1, "one utterance");
        waits.push(ends[0]);
        let first = (whole[0] * 65_536.0) as usize;
        assert!(whole.iter().zip(&audio[first..]).all(|(a, b)| a == b), "contiguous");
        assert!(whole.len() + first >= last * 512, "to the last word");
        assert!(longest <= 28 * RATE && kept <= 34 * RATE, "{} s in a piece, {} s kept", longest / RATE, kept / RATE);
    }
    assert!(waits.iter().all(|wait| *wait == waits[0]), "{waits:?}");
}

#[test]
#[ignore = "needs the models"]
fn preroll_keeps_a_quiet_first_word() {
    let word: Vec<f32> = say("Okay.", "F1").iter().map(|s| s * 0.03).collect(); // about -30 dB
    let rest = say("Deploy the voice service to production now.", "F1");
    let audio = scene(&[&pause(1.5), &word, &pause(0.15), &rest, &pause(2.0)], 1);
    let onset = (1.5 * RATE as f32) as usize;
    let mut starts = vec![];
    for preroll in [0.0, 750.0] {
        let utterances = ends(run(&mut segmenter(preroll), &audio));
        assert_eq!(utterances.len(), 1, "pre-roll {preroll}");
        starts.push(locate(&audio, &utterances[0]));
        let text = hear(&utterances[0]);
        println!("pre-roll {preroll}: from {} samples before the word, heard {text:?}", onset as i64 - starts[starts.len() - 1] as i64);
        assert!(preroll == 0.0 || text.starts_with("okay") || text.starts_with("ok"), "first word missing: {text:?}");
    }
    assert!(starts[1] <= onset, "the pre-roll reaches the first word");
    assert!(starts[0] > starts[1], "the pre-roll adds something");
}

#[test]
#[ignore = "needs the models"]
fn the_pause_splits() {
    let [a, b, c] = ["Open the settings page.", "Then pick a voice.", "Save it when you are done."].map(|text| say(text, "F1"));
    let gap = pause(1.3);
    let audio = scene(&[&gap, &a, &gap, &b, &gap, &c, &pause(2.0)], 2);
    for (silence, expected) in [(None, 3), (Some(0.8), 3), (Some(1.5), 1)] {
        let mut segmenter = segmenter(750.0);
        if let Some(silence) = silence {
            segmenter.set_silence(silence);
        }
        let utterances = ends(run(&mut segmenter, &audio));
        for utterance in &utterances {
            locate(&audio, utterance);
        }
        assert_eq!(utterances.len(), expected, "silence {silence:?}");
    }
    // Changed in the middle of the first sentence: from the second on.
    let middle = (gap.len() + a.len() / 2) / 1600 * 1600;
    let mut segmenter = segmenter(750.0);
    let mut utterances = ends(run(&mut segmenter, &audio[..middle]));
    assert!(segmenter.speaking);
    segmenter.set_silence(1.5);
    assert_eq!((segmenter.silence(), segmenter.next_silence()), (0.8, 1.5));
    utterances.extend(ends(run(&mut segmenter, &audio[middle..])));
    assert_eq!(utterances.len(), 2, "[a] [b c]");
    let second = locate(&audio, &utterances[1]);
    assert!(second <= gap.len() + a.len() + gap.len() && second + utterances[1].len() > audio.len() - 2 * RATE - c.len() / 2);
}

#[test]
#[ignore = "needs the models"]
fn a_stall_ends_the_utterance() {
    let [okay, later] = ["Okay.", "Deploy it."].map(|text| say(text, "M1"));
    let mut segmenter = segmenter(750.0);
    assert!(ends(run(&mut segmenter, &scene(&[&pause(0.5), &okay], 4))).is_empty());
    assert!(segmenter.speaking && !segmenter.stalled(0.5) && segmenter.stalled(1.2));
    let first = ends(segmenter.flush());
    assert!(first.len() == 1 && !segmenter.speaking);
    let second = ends(run(&mut segmenter, &scene(&[&later, &pause(2.0)], 5)));
    assert_eq!(second.len(), 1);
    let heard = [hear(&first[0]), hear(&second[0])];
    println!("stall: {heard:?}");
    assert!(heard[0].starts_with("ok") && !heard[0].contains("deploy"), "{heard:?}");
}

#[test]
#[ignore = "needs the models"]
fn a_partial_grows() {
    let sentence = say("Wait, use the other file instead.", "M1");
    let audio = scene(&[&pause(1.0), &sentence, &pause(2.0)], 6);
    let mut segmenter = segmenter(750.0);
    assert!(segmenter.partial().is_none());
    let (mut lengths, mut middle) = (vec![], None);
    for (index, frame) in audio.chunks(1600).enumerate() {
        segmenter.accept(frame);
        if let Some(part) = segmenter.partial() {
            lengths.push(part.len());
            if index * 1600 >= RATE + sentence.len() / 2 {
                middle.get_or_insert_with(|| part.to_vec());
            }
        }
    }
    let middle = middle.expect("in progress at its middle");
    assert!(lengths.is_sorted() && segmenter.partial().is_none() && segmenter.utterances == 1);
    assert!(locate(&audio, &middle) <= RATE);
    let heard = hear(&middle);
    assert!(heard.starts_with("wait"), "{heard:?}");
}

/// What `Pause` says ahead is, to the sample, what `End` brings, whatever the pause and the sentences; and it comes
/// most of the pause earlier.
#[test]
#[ignore = "needs the models"]
fn a_pause_knows_the_end() {
    let texts = ["Yes.", "No, wait.", "Open the settings page.", "I checked it, and it looks fine to me.", "Run the tests again, please."];
    let mut rng = 1u64;
    let mut random = |below: u64| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) % below
    };
    let (mut hits, mut all) = (0, 0);
    for silence in [0.3, 0.55, 0.8, 1.1, 2.0] {
        let mut parts = vec![pause(1.0)];
        for turn in 0..12 {
            parts.push(say(texts[turn % texts.len()], ["F1", "M1", "F3", "M4"][random(4) as usize]));
            parts.push(pause((silence + Settings::default().linger) * (0.4 + 0.2 * random(8) as f32)));
        }
        parts.push(pause(3.0));
        let audio = scene(&parts.iter().map(|part| &part[..]).collect::<Vec<_>>(), 8);
        for preroll in [0.0, 100.0, 750.0] {
            let mut segmenter = segmenter(preroll);
            segmenter.set_silence(silence);
            let mut ahead = None;
            for event in run(&mut segmenter, &audio) {
                match event {
                    Event::Start | Event::Resume | Event::Piece(_) => ahead = None,
                    Event::Pause(samples) => ahead = Some(samples),
                    Event::End(samples) => {
                        all += 1;
                        hits += usize::from(ahead.take() == Some(samples));
                    }
                }
            }
        }
    }
    println!("ahead: {hits} of {all}");
    assert!(all > 80 && hits * 100 >= all * 95, "{hits} of {all} utterances known ahead");
}
