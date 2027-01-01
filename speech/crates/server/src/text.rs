//! Splits text into the sentences spoken one at a time: at sentence ends and paragraphs, common abbreviations kept
//! together. The same split as Supertonic's `chunk_text` with `max_len=0` (its Python helper), which the voices' prosody
//! depends on; `tests/fixtures/sentences.json` holds what that answers.

const ABBREVIATIONS: &[&str] = &[
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Ph.D.", "etc.", "e.g.", "i.e.", "vs.", "Inc.", "Ltd.", "Co.",
    "Corp.", "St.", "Ave.", "Blvd.",
];

/// Python's `str.isspace`.
fn space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Whether a sentence ends right after `before`.
fn ends(before: &str) -> bool {
    if !before.ends_with(['.', '!', '?']) || ABBREVIATIONS.iter().any(|a| before.ends_with(a)) {
        return false;
    }
    // A single capital, as in "J. Smith".
    let mut back = before.chars().rev();
    let initial = back.next() == Some('.')
        && back.next().is_some_and(|c| c.is_ascii_uppercase())
        && !back.next().is_some_and(|c| c.is_alphanumeric() || c == '_');
    !initial
}

pub fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut start = 0; // of the sentence in progress
    let mut at = 0;
    let mut push = |part: &str| {
        let part = part.trim_matches(space);
        if !part.is_empty() {
            out.push(part.to_string());
        }
    };
    while let Some(found) = text[at..].find(space) {
        let run = at + found;
        let end = text[run..].find(|c| !space(c)).map_or(text.len(), |n| run + n);
        let paragraph = text[run..end].matches('\n').count() >= 2;
        if paragraph || ends(&text[start..run]) {
            push(&text[start..run]);
            start = end;
        }
        at = end;
    }
    push(&text[start..]);
    out
}

/// Words that are common in one of the two languages and no word of the other.
const ENGLISH: &[&str] = &[
    "the", "and", "is", "not", "you", "your", "to", "with", "on", "for", "of", "we", "it", "it's", "this", "that", "are", "have", "has",
    "can", "if", "then", "but", "or", "be", "as", "i", "i'll", "i'm", "my", "they", "from", "what", "when", "there", "which", "would", "done",
];
const GERMAN: &[&str] = &[
    "der", "das", "und", "ist", "nicht", "ich", "du", "dein", "deine", "ein", "eine", "einen", "zu", "mit", "auf", "für", "von", "den", "dem",
    "wir", "sie", "es", "noch", "auch", "aber", "oder", "wenn", "dann", "kann", "hat", "habe", "wird", "sich", "im", "mir", "dir", "wie", "schon",
];

/// Whether `text` is English or German, where its words leave no doubt.
pub fn english_or_german(text: &str) -> Option<&'static str> {
    let (mut english, mut german) = (0, 0);
    for word in text.split(|c: char| !(c.is_alphanumeric() || c == '\'' || c == '’')).filter(|word| !word.is_empty()) {
        let word = word.to_lowercase().replace('’', "'");
        english += usize::from(ENGLISH.contains(&word.as_str()));
        german += usize::from(GERMAN.contains(&word.as_str()) || word.contains(['ä', 'ö', 'ü', 'ß']));
    }
    match (english, german) {
        (2.., _) if english > 2 * german => Some("en"),
        (_, 2..) if german > 2 * english => Some("de"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn tells_english_from_german() {
        for (text, language) in [
            ("I will look at the file and tell you.", Some("en")),
            ("The tests are green.", Some("en")),
            ("Ich schaue mir die Datei an und sage dir Bescheid.", Some("de")),
            ("Das läuft schon.", Some("de")),
            ("Der Commit ist auf main, the build is noch nicht grün.", Some("de")),
            ("Okay.", None),
            ("Done.", None),
            ("Commit 04a1fda.", None),
            ("C'est la vie, mon ami.", None),
        ] {
            assert_eq!(super::english_or_german(text), language, "{text}");
        }
    }

    #[test]
    fn splits_as_the_python_helper() {
        let cases: Vec<(String, Vec<String>)> = serde_json::from_str(include_str!("../tests/fixtures/sentences.json")).unwrap();
        assert!(cases.len() > 20);
        for (text, expected) in cases {
            assert_eq!(super::sentences(&text), expected, "{text:?}");
        }
    }
}
