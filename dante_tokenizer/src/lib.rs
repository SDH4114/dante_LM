//! dante_tokenizer — byte-level BPE for Dante-LM.
//!
//! What is inside:
//! - `pretokenize` — cuts text into pieces (words, numbers, punctuation, spaces)
//!   with a regex (the rule is stored in tokenizer.json, see tokenizer/pretokenizer.py);
//! - `train` — BPE training: picks merges exactly like the Python `train_bpe`
//!   (including the order when counts are equal), but hundreds of times faster;
//! - `Tokenizer` — encode / decode, compatible with `tokenizer.json`.
//!
//! The Python wrapper is in `python.rs` and is only built with the `python` feature.

use rayon::prelude::*;
use regex::Regex;
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

#[cfg(feature = "python")]
mod python;

/// The v0 rule (PATTERN_V0 in tokenizer/pretokenizer.py). Used when no pattern is given.
pub const DEFAULT_PATTERN: &str =
    r"'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

pub type Pair = (u32, u32);

/// Cuts text into pieces. BPE merges never cross a piece boundary.
pub fn pretokenize<'a>(re: &Regex, text: &'a str) -> Vec<&'a str> {
    re.find_iter(text).map(|m| m.as_str()).collect()
}

/// Merges every occurrence of `pair`, left to right, into one token `new_id`.
/// An exact copy of `merge` from `v0/tokenizer/bpe.py`.
fn merge(tokens: &[u32], pair: Pair, new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        if i + 1 < tokens.len() && tokens[i] == pair.0 && tokens[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(tokens[i]);
            i += 1;
        }
    }
    out
}

// ----------------------------------------------------------------------------
// Training
// ----------------------------------------------------------------------------

/// Heap key of a pair: higher count first; for equal counts, the pair that
/// appears earlier in the text. This is exactly how Python
/// `Counter.most_common(1)` picks, so the merges match the Python version.
type HeapKey = (i64, Reverse<(usize, usize)>, Pair);

struct Trainer {
    words: Vec<Vec<u32>>,               // unique text pieces as tokens
    freqs: Vec<i64>,                    // how many times each piece appeared
    counts: HashMap<Pair, i64>,         // count of each pair (weighted by freqs)
    where_: HashMap<Pair, BTreeSet<usize>>, // which pieces contain the pair
}

impl Trainer {
    fn first_pos(&self, pair: Pair) -> Option<(usize, usize)> {
        let w = *self.where_.get(&pair)?.iter().next()?;
        let toks = &self.words[w];
        let pos = (0..toks.len() - 1).find(|&i| (toks[i], toks[i + 1]) == pair)?;
        Some((w, pos))
    }

    fn key(&self, pair: Pair) -> Option<HeapKey> {
        let c = *self.counts.get(&pair)?;
        if c <= 0 {
            return None;
        }
        Some((c, Reverse(self.first_pos(pair)?), pair))
    }

    fn add_word_pairs(&mut self, w: usize, sign: i64, touched: &mut Vec<Pair>) {
        let freq = self.freqs[w];
        let toks = std::mem::take(&mut self.words[w]);
        for p in toks.windows(2) {
            let pair = (p[0], p[1]);
            *self.counts.entry(pair).or_insert(0) += sign * freq;
            if sign > 0 {
                self.where_.entry(pair).or_default().insert(w);
                touched.push(pair);
            } else if let Some(set) = self.where_.get_mut(&pair) {
                set.remove(&w);
            }
        }
        self.words[w] = toks;
    }
}

/// Trains BPE. Returns merges in training order: ((a, b), new_id).
/// New token ids start at 256 (0..255 are bytes).
pub fn train(texts: &[String], vocab_size: u32, pattern: &str) -> Vec<(Pair, u32)> {
    let re = Regex::new(pattern).expect("bad pretokenizer pattern");

    // 1. Count unique pieces, keeping the order of first appearance.
    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut words: Vec<Vec<u32>> = Vec::new();
    let mut freqs: Vec<i64> = Vec::new();
    for text in texts {
        for piece in pretokenize(&re, text) {
            match index.get(piece) {
                Some(&i) => freqs[i] += 1,
                None => {
                    index.insert(piece, words.len());
                    words.push(piece.bytes().map(u32::from).collect());
                    freqs.push(1);
                }
            }
        }
    }

    let mut t = Trainer { words, freqs, counts: HashMap::new(), where_: HashMap::new() };

    // 2. Initial pair counts.
    let mut touched = Vec::new();
    for w in 0..t.words.len() {
        t.add_word_pairs(w, 1, &mut touched);
    }
    let mut heap: BinaryHeap<HeapKey> = BinaryHeap::new();
    touched.sort_unstable();
    touched.dedup();
    for pair in touched.drain(..) {
        if let Some(k) = t.key(pair) {
            heap.push(k);
        }
    }

    // 3. Merges. The heap is "lazy": a stale entry is checked when it is popped.
    let mut merges = Vec::new();
    let mut next_id = 256u32;
    while next_id < vocab_size {
        let best = loop {
            let Some(top) = heap.pop() else { break None };
            match t.key(top.2) {
                Some(cur) if cur == top => break Some(top.2),
                Some(cur) => heap.push(cur), // key changed — push the fresh one
                None => {}                    // the pair is gone
            }
        };
        let Some(pair) = best else { break };

        let affected: Vec<usize> = t.where_.get(&pair).map(|s| s.iter().copied().collect()).unwrap_or_default();
        for w in affected {
            t.add_word_pairs(w, -1, &mut touched); // remove the old pairs of the piece
            t.words[w] = merge(&t.words[w], pair, next_id);
            t.add_word_pairs(w, 1, &mut touched); // add the new ones
        }
        touched.sort_unstable();
        touched.dedup();
        for p in touched.drain(..) {
            if let Some(k) = t.key(p) {
                heap.push(k);
            }
        }

        merges.push((pair, next_id));
        next_id += 1;
    }
    merges
}

// ----------------------------------------------------------------------------
// Encode / decode
// ----------------------------------------------------------------------------

#[derive(serde::Deserialize, serde::Serialize)]
struct JsonMerge {
    pair: [u32; 2],
    id: u32,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct JsonTokenizer {
    merges: Vec<JsonMerge>,
    special_tokens: HashMap<String, u32>,
}

pub struct Tokenizer {
    re: Regex,
    ranks: HashMap<Pair, (u32, u32)>, // pair -> (training order, id of the new token)
    merges: Vec<(Pair, u32)>,
    vocab: Vec<Vec<u8>>,              // id -> token bytes
    pub special_tokens: HashMap<String, u32>,
}

impl Tokenizer {
    pub fn new(merges: Vec<(Pair, u32)>, special_tokens: HashMap<String, u32>, pattern: &str) -> Self {
        let re = Regex::new(pattern).expect("bad pretokenizer pattern");
        let mut ranks = HashMap::new();
        let max_id = merges.iter().map(|m| m.1).max().unwrap_or(255);
        let mut vocab: Vec<Vec<u8>> = (0..=max_id).map(|_| Vec::new()).collect();
        for b in 0..256u32 {
            vocab[b as usize] = vec![b as u8];
        }
        for (rank, &((a, b), id)) in merges.iter().enumerate() {
            ranks.insert((a, b), (rank as u32, id));
            let mut bytes = vocab[a as usize].clone();
            bytes.extend_from_slice(&vocab[b as usize]);
            vocab[id as usize] = bytes;
        }
        Tokenizer { re, ranks, merges, vocab, special_tokens }
    }

    pub fn from_json(json: &str, pattern: &str) -> Result<Self, String> {
        let data: JsonTokenizer = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let merges = data.merges.iter().map(|m| ((m.pair[0], m.pair[1]), m.id)).collect();
        Ok(Self::new(merges, data.special_tokens, pattern))
    }

    pub fn to_json(&self) -> String {
        let data = JsonTokenizer {
            merges: self.merges.iter().map(|&((a, b), id)| JsonMerge { pair: [a, b], id }).collect(),
            special_tokens: self.special_tokens.clone(),
        };
        serde_json::to_string_pretty(&data).unwrap()
    }

    /// The largest id + 1 (including special tokens) — the vocab_size for the model.
    pub fn vocab_size(&self) -> u32 {
        let max_special = self.special_tokens.values().copied().max().unwrap_or(0);
        (self.vocab.len() as u32).max(max_special + 1)
    }

    /// BPE of one piece: each time, merge the pair that was learned earliest.
    /// Gives the same tokens as the Python `encode`.
    fn encode_piece(&self, piece: &str) -> Vec<u32> {
        let mut tokens: Vec<u32> = piece.bytes().map(u32::from).collect();
        while tokens.len() > 1 {
            let best = tokens
                .windows(2)
                .filter_map(|p| self.ranks.get(&(p[0], p[1])).map(|&(rank, id)| (rank, (p[0], p[1]), id)))
                .min_by_key(|x| x.0);
            match best {
                Some((_, pair, id)) => tokens = merge(&tokens, pair, id),
                None => break,
            }
        }
        tokens
    }

    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 2);
        if add_special {
            if let Some(&bos) = self.special_tokens.get("<BOS>") {
                out.push(bos);
            }
        }
        // Cache within one text: words repeat, so each one is computed once.
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        for piece in pretokenize(&self.re, text) {
            let toks = cache.entry(piece).or_insert_with(|| self.encode_piece(piece));
            out.extend_from_slice(toks);
        }
        if add_special {
            if let Some(&eos) = self.special_tokens.get("<EOS>") {
                out.push(eos);
            }
        }
        out
    }

    /// Encodes many texts in parallel on all CPU cores.
    pub fn encode_batch(&self, texts: &[String], add_special: bool) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t, add_special)).collect()
    }

    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            if let Some(bytes) = self.vocab.get(id as usize) {
                out.extend_from_slice(bytes); // special and reserved ids have no bytes and are skipped
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let texts: Vec<String> = vec!["hello hello world, привет мир 123 🚀".into(); 20];
        let merges = train(&texts, 300, DEFAULT_PATTERN);
        let mut sp = HashMap::new();
        sp.insert("<BOS>".to_string(), 300);
        sp.insert("<EOS>".to_string(), 301);
        let tok = Tokenizer::new(merges, sp, DEFAULT_PATTERN);
        for t in &texts {
            let ids = tok.encode(t, true);
            assert_eq!(tok.decode(&ids), *t);
        }
    }

    #[test]
    fn merge_matches_python() {
        assert_eq!(merge(&[1, 1, 1], (1, 1), 9), vec![9, 1]);
        assert_eq!(merge(&[1, 2, 1, 2], (1, 2), 9), vec![9, 9]);
    }
}
