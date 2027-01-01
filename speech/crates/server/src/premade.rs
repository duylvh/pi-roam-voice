//! The voices for Qwen that come with this program: what `learn` made of one recording each, and the language it is in, whose
//! accent Qwen copies, too. Somebody recorded in two languages is two voices. THIRD-PARTY-NOTICES.md says whose they are.
//!
//! Pipi's lie here as they were made; the others, Supertonic's ten in several languages, packed by `scripts/pack-voices.py`.

use serde_json::json;
use std::sync::LazyLock;

pub struct Premade {
    pub id: String,
    pub name: String,
    pub language: &'static str,
    file: File,
}

enum File {
    Whole(&'static [u8]),
    Packed { text: &'static str, speaker: &'static [u8], codes: &'static [u8] },
}

/// Bytes of a voice's numbers: 2048 floats, and 16 codes for each frame.
const SPEAKER: usize = 2048 * 4;
const FRAME: usize = 16 * 2;

/// The first one is Qwen's voice until another is chosen.
pub static PREMADE: LazyLock<Vec<Premade>> = LazyLock::new(|| {
    let pipi = |id: &str, name: &str, language, file| Premade { id: id.into(), name: name.into(), language, file: File::Whole(file) };
    let mut all = vec![
        pipi("qwen-pipi-en", "Pipi (EN)", "en", include_bytes!("../assets/voices/pipi-en.json")),
        pipi("qwen-pipi-de", "Pipi (DE)", "de", include_bytes!("../assets/voices/pipi-de.json")),
    ];
    let mut rest: &[u8] = include_bytes!("../assets/voices/premade.bin");
    while let Some((voice, after)) = unpack(rest) {
        all.push(voice);
        rest = after;
    }
    all
});

fn unpack(rest: &'static [u8]) -> Option<(Premade, &'static [u8])> {
    let (head, rest) = rest.split_at_checked(8)?;
    let (voice, language) = (std::str::from_utf8(&head[..2]).ok()?, std::str::from_utf8(&head[2..4]).ok()?);
    let count = |at: usize| usize::from(u16::from_le_bytes([head[at], head[at + 1]]));
    let (text, rest) = rest.split_at_checked(count(4))?;
    let (speaker, rest) = rest.split_at_checked(SPEAKER)?;
    let (codes, rest) = rest.split_at_checked(count(6) * FRAME)?;
    let name = speech_engine::VOICES.iter().find(|(id, _)| *id == voice)?.1;
    let voice = Premade {
        id: format!("qwen-{}-{language}", voice.to_lowercase()),
        name: format!("{name} ({})", language.to_uppercase()),
        language,
        file: File::Packed { text: std::str::from_utf8(text).ok()?, speaker, codes },
    };
    Some((voice, rest))
}

impl Premade {
    /// As the engine reads a voice.
    pub fn file(&self) -> Vec<u8> {
        match &self.file {
            File::Whole(file) => file.to_vec(),
            File::Packed { text, speaker, codes } => {
                let speaker: Vec<f32> = speaker.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
                let codes: Vec<Vec<u16>> =
                    codes.chunks_exact(FRAME).map(|frame| frame.chunks_exact(2).map(|x| u16::from_le_bytes([x[0], x[1]])).collect()).collect();
                json!({ "text": text, "codes": codes, "speaker": speaker }).to_string().into_bytes()
            }
        }
    }
}

pub fn premade(id: &str) -> Option<&'static Premade> {
    PREMADE.iter().find(|voice| voice.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_are_there_whole() {
        assert_eq!(PREMADE.len(), 2 + 10 * 9);
        let mut ids: Vec<&str> = PREMADE.iter().map(|voice| voice.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), PREMADE.len());
        assert_eq!(premade("qwen-f1-de").map(|voice| (voice.name.as_str(), voice.language)), Some(("Female 1 (DE)", "de")));
        for voice in PREMADE.iter() {
            assert!(crate::natural::LANGUAGES.iter().any(|(code, _)| *code == voice.language), "{}", voice.id);
            let made: serde_json::Value = serde_json::from_slice(&voice.file()).unwrap();
            assert!(made["codes"].as_array().is_some_and(|codes| codes.len() > 90 && codes.len() < 170), "{}", voice.id);
            assert!(made["speaker"].as_array().is_some_and(|speaker| speaker.len() == 2048));
            assert!(made["text"].as_str().is_some_and(|text| text.chars().count() > 40), "{}", voice.id);
        }
    }
}
