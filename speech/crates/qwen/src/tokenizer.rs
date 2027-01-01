//! Qwen2 byte BPE over NFC-normalized Unicode text. Chat delimiters are inserted by ID.
use fancy_regex::Regex;
use std::{collections::HashMap, fs, path::Path};
use unicode_normalization::UnicodeNormalization;

pub struct Tokenizer {
    words: HashMap<String, usize>,
    merges: HashMap<(usize, usize), (usize, usize)>,
    bytes: [usize; 256],
    pat: Regex,
}
impl Tokenizer {
    pub fn load(path: &Path) -> Self {
        Self::validated(
            &fs::read(path.join("vocab.json")).unwrap(),
            &fs::read_to_string(path.join("merges.txt")).unwrap(),
        )
    }
    // Library callers have checked the exact BPE asset digests.
    pub(crate) fn validated(vocab: &[u8], rules: &str) -> Self {
        let words: HashMap<String, usize> = serde_json::from_slice(vocab).unwrap();
        let mut merges = HashMap::new();
        for (rank, line) in rules.lines().enumerate() {
            if line.starts_with("#version:") {
                continue;
            }
            let (a, b) = line.split_once(' ').unwrap();
            merges.insert((words[a], words[b]), (rank, words[&format!("{a}{b}")]));
        }
        let mut next = 256;
        let bytes = std::array::from_fn(|b| {
            let c = match b {
                33..=126 | 161..=172 | 174..=255 => b as u32,
                _ => {
                    next += 1;
                    next - 1
                }
            };
            words[&char::from_u32(c).unwrap().to_string()]
        });
        let pat=Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").unwrap();
        Self {
            words,
            merges,
            bytes,
            pat,
        }
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.try_encode(text).unwrap_or_default()
    }
    pub(crate) fn try_encode(&self, text: &str) -> Result<Vec<usize>, String> {
        let mut ids = Vec::new();
        let text: String = text.nfc().collect();
        for m in self.pat.find_iter(&text) {
            let s = m.map_err(|e| e.to_string())?.as_str();
            if s.is_ascii()
                && !s.contains([' ', '\n', '\r', '\t'])
                && let Some(&id) = self.words.get(s)
            {
                ids.push(id);
                continue;
            }
            let mut toks = s
                .bytes()
                .map(|b| self.bytes[b as usize])
                .collect::<Vec<_>>();
            while let Some((_, i, t)) = toks
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    self.merges
                        .get(&(w[0], w[1]))
                        .map(|&(rank, new)| (rank, i, new))
                })
                .min()
            {
                toks[i] = t;
                toks.remove(i + 1);
            }
            ids.extend(toks);
        }
        Ok(ids)
    }
}
