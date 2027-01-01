//! What the words say about whether somebody has finished: "and", "the", "und dann" are no end of anything. The lists hold
//! words after which people in LiveKit's eot-bench recordings went on (und: 16 of 16, the: 14 of 14, and: 25 of 26, uh:
//! 46 of 47) and leave out those that end sentences as well: "Komm mit.", "fang an", "I am.", "I like that."
//! English and German; another language gives no cue.

use crate::text::english_or_german;

/// Hesitation, in either language as the recognizer writes it.
const SOUNDS: &[&str] = &["uh", "um", "uhm", "er", "erm", "äh", "ähm", "öh", "ehm", "hm", "mm"];
const ENGLISH: &[&str] = &[
    "and", "but", "or", "because", "the", "a", "an", "to", "my", "your", "our", "their", "i", "we", "they", "he", "she", "if", "of", "at",
    "for", "with", "like", "so", "it's", "i'm", "i've", "i'd", "there's", "we're", "they're", "when", "while", "although", "about", "into",
];
const GERMAN: &[&str] = &[
    "und", "aber", "oder", "weil", "dass", "wenn", "ob", "ich", "wir", "der", "die", "den", "dem", "des", "mein", "meine", "meinen", "meiner",
    "meinem", "dein", "deine", "deinen", "ihre", "seinen", "eine", "einen", "einem", "einer", "eines", "also", "für", "von", "zum", "zur",
    "im", "am", "vom", "beim", "ins", "lautet", "heißt", "sondern", "sowie", "obwohl", "damit", "denn", "unter", "bei",
];
/// Words that begin something when nothing else was said: "Und dann", "Okay, well".
const OPENERS: &[&str] = &["then", "now", "well", "maybe", "also", "dann", "da", "jetzt", "noch", "auch", "naja", "na"];
/// Answers: they neither begin nor end anything.
const ANSWERS: &[&str] = &["okay", "ok", "yeah", "yes", "oh", "ja", "ach"];
/// "I think so." is whole.
const BEFORE_SO: &[&str] = &["think", "hope", "guess", "suppose", "not"];

/// Whether `text` ends where nobody stops: after a word that wants another, or before anything was said at all.
pub fn unfinished(text: &str) -> bool {
    if text.trim_end().ends_with('?') {
        return false; // "…, oder?"
    }
    let words: Vec<String> = text.split(|c: char| !(c.is_alphanumeric() || "'’-".contains(c)))
        .map(|word| word.trim_matches(|c| "'’-".contains(c)).to_lowercase().replace('’', "'")).filter(|word| !word.is_empty()).collect();
    let Some(last) = words.last().map(String::as_str) else { return false };
    let is = |list: &[&str], word: &str| list.contains(&word);
    // A few words may leave the language open: then either's will do, but not a word that ends sentences in the other.
    let wants = |word: &str| is(SOUNDS, word) || match english_or_german(text) {
        Some("en") => is(ENGLISH, word),
        Some(_) => is(GERMAN, word),
        None => (is(ENGLISH, word) && !["an", "so", "at"].contains(&word)) || (is(GERMAN, word) && !["am", "die", "also", "den"].contains(&word)) || words.len() == 1 && ["so", "also"].contains(&word),
    };
    if last == "so" && words.len() > 1 && is(BEFORE_SO, &words[words.len() - 2]) {
        return false;
    }
    if wants(last) {
        return true;
    }
    let mut rest = words.iter().map(String::as_str).filter(|word| !is(ANSWERS, word)).peekable();
    // At least one that wants another: "Okay, now." is an answer.
    rest.peek().is_some() && rest.clone().any(wants) && rest.all(|word| wants(word) || is(OPENERS, word))
}

/// A word that must always get through.
const ALWAYS: &[&str] = &["stop", "stopp", "halt"];

/// Whether `text` is what the recognizer made of a cough, a sneeze or a clearing throat ("Yeah.", "Okay."): a few words,
/// of which it and the detector together (`sure`) were less sure than `least`. On open recordings (VocalSound, FSD50K)
/// 7 in 10 throat noises that become words fall below 1.4, and of the short answers in real calls 2 in 100.
pub fn noise(text: &str, sure: f32, least: f32) -> bool {
    let words: Vec<String> = text.split_whitespace().map(|word| word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).collect();
    (1..=3).contains(&words.len()) && sure < least && !words.iter().any(|word| ALWAYS.contains(&word.as_str()))
}

#[cfg(test)]
mod tests {
    use super::{noise, unfinished};

    #[test]
    fn a_doubtful_word_alone_is_noise() {
        assert!(noise("Yeah.", 1.29, 1.4) && noise("Oh yeah.", 1.1, 1.4));
        assert!(!noise("Yeah.", 1.83, 1.4) && !noise("Stopp!", 0.8, 1.4) && !noise("No, stop.", 0.8, 1.4) && !noise("", 0.0, 1.4));
        assert!(!noise("I looked at it yesterday.", 1.0, 1.4), "more than a few words come from no throat");
        assert!(!noise("Yeah.", 0.1, 0.0), "off");
    }

    #[test]
    fn hears_that_more_must_come() {
        for text in [
            "But", "And", "Aber.", "Und dann", "Okay, um I've tried the", "Okay, um I've tried the.", "And then", "Und", "Ähm.", "Um", "So", "Also",
            "Ich glaube, wir sollten ähm", "I think we should um", "I want you to", "Kannst du mir bitte die", "Das Problem ist, dass", "Okay, uh",
            "Schick das bitte an den", "Meine Nummer lautet", "Ja, und", "We need milk, eggs, and",
        ] {
            assert!(unfinished(text), "{text}");
        }
        for text in [
            "Ja.", "Nein.", "Okay.", "Stopp.", "Yes.", "Stop.", "No, thanks.", "Yes, I am.", "Mach das an.", "Fang an.", "Komm mit.", "Schau mal nach.",
            "I think so.", "I like that.", "Das machen wir so.", "Du kommst auch, oder?", "Thank you.", "Und du?", "Okay, now.", "Mach weiter.",
            "Dreh es auf.", "What is it for?", "Genau.", "Alles klar.", "Is it done?", "Ich will das.", "", "...",
        ] {
            assert!(!unfinished(text), "{text}");
        }
    }
}
