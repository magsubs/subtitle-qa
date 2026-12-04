//! Listening detectors: compare subtitle cues with a whole-film transcript
//! (word timestamps + probabilities) and report missed lines, mishearings,
//! ghost cues, low-confidence words, split/merge problems and voiced gaps.
//!
//! Everything here is a pure function: no inference runs and no cue is changed.

use serde::{Deserialize, Serialize};

use crate::cue::{Cue, CueKind, round2};

/// One transcript word. `segment` is the index of the ASR segment it belongs to
/// (D5 uses it to decide whether two cues are the same sentence).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeardWord {
    pub start: f64,
    pub end: f64,
    #[serde(rename = "word", alias = "text")]
    pub text: String,
    #[serde(default = "full_probability")]
    pub probability: f64,
    #[serde(default)]
    pub segment: usize,
}

fn full_probability() -> f64 {
    1.0
}

impl HeardWord {
    fn mid(&self) -> f64 {
        (self.start + self.end) / 2.0
    }
}

/// Vocal loudness envelope in dB, one value per 10 ms frame; `offset_s` is the
/// time of frame 0.
#[derive(Debug, Clone, Copy)]
pub struct Envelope<'a> {
    pub db: &'a [f64],
    pub offset_s: f64,
}

impl Envelope<'_> {
    /// Frame length in seconds.
    pub const FRAME_S: f64 = 0.01;

    fn range(&self, start: f64, end: f64) -> &[f64] {
        let lo = ((start - self.offset_s) / Self::FRAME_S).floor().max(0.0) as usize;
        let hi = ((end - self.offset_s) / Self::FRAME_S).ceil().max(0.0) as usize;
        let lo = lo.min(self.db.len());
        let hi = hi.min(self.db.len());
        if lo >= hi { &[] } else { &self.db[lo..hi] }
    }

    /// Loudest finite frame in `[start, end)`.
    #[must_use]
    pub fn peak(&self, start: f64, end: f64) -> Option<f64> {
        self.range(start, end)
            .iter()
            .copied()
            .filter(|db| db.is_finite())
            .reduce(f64::max)
    }
}

/// Detector kinds. See the README for what each one means in practice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ListeningKind {
    /// D1: confident transcript words that no cue covers.
    Uncovered,
    /// D2: the transcript inside a cue is confident but disagrees with the cue text.
    Mismatch,
    /// D3: a cue with no transcript words at all (hallucinated cue, or the ASR skipped it).
    Ghost,
    /// D4: the cue contains low-probability words (stricter for capitalised names).
    LowConfidence,
    /// D5: two adjacent cues are one sentence split in two.
    SplitSentence,
    /// D5s: one cue holds two sentences with a clear pause between them.
    MultiSentence,
    /// D6: the vocal stem is loud but the transcript has no words there.
    VoicedGap,
    /// D4n: a mid-sentence capitalised word is 1–2 letters away from a known name.
    NameSuspect,
}

impl ListeningKind {
    /// Short stable id (`D1` … `D6`).
    #[must_use]
    pub fn id(self) -> &'static str {
        match self {
            Self::Uncovered => "D1",
            Self::Mismatch => "D2",
            Self::Ghost => "D3",
            Self::LowConfidence => "D4",
            Self::SplitSentence => "D5",
            Self::MultiSentence => "D5s",
            Self::VoicedGap => "D6",
            Self::NameSuspect => "D4n",
        }
    }

    /// Human-readable label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Uncovered => "missed line",
            Self::Mismatch => "possible mishearing",
            Self::Ghost => "no transcript",
            Self::LowConfidence => "low confidence",
            Self::SplitSentence => "suggest merge",
            Self::MultiSentence => "suggest split",
            Self::VoicedGap => "voiced gap",
            Self::NameSuspect => "name suspect",
        }
    }
}

/// One finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ListeningHit {
    pub kind: ListeningKind,
    /// 1-based cue number; `None` for D1/D6 findings that have no cue.
    pub line: Option<usize>,
    pub start: f64,
    pub end: f64,
    pub evidence: String,
}

/// All thresholds in one place so they can be re-tuned against your own data.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ListeningLimits {
    /// D1: a word counts as covered when its midpoint is within this pad of a cue.
    pub cover_pad_s: f64,
    /// D1: minimum probability for a word to count as "confidently heard".
    pub uncovered_min_prob: f64,
    /// D1: minimum confident words in a run.
    pub uncovered_min_words: usize,
    /// D2: minimum mean probability of the words inside the cue.
    pub mismatch_min_mean_prob: f64,
    /// D2: token LCS similarity at or below this is a mismatch.
    pub mismatch_max_similarity: f64,
    /// D2: words at or above this probability that are missing from the cue are reported.
    pub mismatch_strong_prob: f64,
    /// Words are assigned to the nearest cue within this pad.
    pub ghost_pad_s: f64,
    /// D3: shorter cues are not reported as ghosts.
    pub ghost_min_duration_s: f64,
    /// D4: any word below this probability.
    pub low_prob: f64,
    /// D4: capitalised (name-like) words below this probability.
    pub low_name_prob: f64,
    /// D5: maximum gap between the two cues.
    pub split_max_gap_s: f64,
    /// D5: merged cue must stay at or below this many characters per second.
    pub split_max_cps: f64,
    /// D5: merged cue must stay at or below this duration.
    pub split_max_merged_s: f64,
    /// D5: merged cue must stay at or below this many characters.
    pub split_max_merged_chars: usize,
    /// D5s: minimum pause after a sentence-ending word inside one cue.
    pub multi_min_pause_s: f64,
    /// D6: frames at or above this level count as voiced.
    pub gap_active_db: f64,
    /// D6: minimum gap length.
    pub gap_min_s: f64,
    /// D6: each transcript word masks this much envelope on both sides.
    pub gap_word_pad_s: f64,
}

impl Default for ListeningLimits {
    fn default() -> Self {
        Self {
            cover_pad_s: 0.15,
            uncovered_min_prob: 0.5,
            uncovered_min_words: 2,
            mismatch_min_mean_prob: 0.7,
            mismatch_max_similarity: 0.5,
            mismatch_strong_prob: 0.9,
            ghost_pad_s: 0.2,
            ghost_min_duration_s: 0.3,
            low_prob: 0.15,
            low_name_prob: 0.3,
            split_max_gap_s: 0.3,
            split_max_cps: 30.0,
            split_max_merged_s: 3.0,
            split_max_merged_chars: 50,
            multi_min_pause_s: 0.4,
            gap_active_db: -35.0,
            gap_min_s: 0.3,
            gap_word_pad_s: 0.15,
        }
    }
}

const FILLERS: &[&str] = &[
    "oh", "uh", "um", "ah", "hmm", "mm", "mhm", "huh", "hey", "whoa", "wow", "yeah", "ha", "hm",
    "the", "a", "an", "and", "to", "of", "is", "it", "i", "you", "so", "but", "that", "this",
];

pub(crate) fn tokens(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|ch: char| !(ch.is_alphanumeric() || ch == '\''))
        .filter(|word| !word.is_empty())
        .map(|word| word.trim_matches('\'').to_string())
        .filter(|word| !word.is_empty())
        .collect()
}

pub(crate) fn lcs(a: &[String], b: &[String]) -> usize {
    let mut prev = vec![0usize; b.len() + 1];
    for x in a {
        let mut cur = vec![0usize; b.len() + 1];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = if x == y {
                prev[j] + 1
            } else {
                cur[j].max(prev[j + 1])
            };
        }
        prev = cur;
    }
    prev[b.len()]
}

fn similarity(a: &[String], b: &[String]) -> f64 {
    let longest = a.len().max(b.len());
    if longest == 0 {
        return 1.0;
    }
    lcs(a, b) as f64 / longest as f64
}

fn ends_sentence(text: &str) -> bool {
    text.trim_end_matches(['"', '\'', ')', '”', '’'])
        .ends_with(['.', '?', '!', '…'])
}

fn joined(words: &[&HeardWord]) -> String {
    words
        .iter()
        .map(|word| word.text.trim())
        .collect::<Vec<_>>()
        .join(" ")
}

fn speakable(cue: &Cue) -> bool {
    cue.kind == CueKind::Dialogue && !cue.music_marker && !tokens(&cue.text).is_empty()
}

fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Each word belongs to at most one cue: the cue containing its midpoint, otherwise
/// the nearest cue within `pad`.
fn assign<'w>(cues: &[Cue], words: &'w [HeardWord], pad: f64) -> Vec<Vec<&'w HeardWord>> {
    let mut owned: Vec<Vec<&HeardWord>> = vec![Vec::new(); cues.len()];
    for word in words {
        let mid = word.mid();
        let mut best: Option<(usize, f64)> = None;
        for (index, cue) in cues.iter().enumerate() {
            let distance = if mid < cue.start {
                cue.start - mid
            } else if mid > cue.end {
                mid - cue.end
            } else {
                0.0
            };
            if distance <= pad && best.is_none_or(|(_, d)| distance < d) {
                best = Some((index, distance));
            }
        }
        if let Some((index, _)) = best {
            owned[index].push(word);
        }
    }
    owned
}

/// Runs D1–D5s against a whole-film transcript. `envelope` is only used to add the
/// vocal level to D3 evidence. Hits are sorted by start time.
#[must_use]
pub fn detect(
    cues: &[Cue],
    words: &[HeardWord],
    envelope: Option<Envelope<'_>>,
    limits: &ListeningLimits,
) -> Vec<ListeningHit> {
    let mut hits = Vec::new();
    uncovered(cues, words, limits, &mut hits);
    let owned = assign(cues, words, limits.ghost_pad_s);
    for (index, cue) in cues.iter().enumerate() {
        if !speakable(cue) {
            continue;
        }
        let inside = &owned[index];
        if inside.is_empty() {
            if cue.end - cue.start >= limits.ghost_min_duration_s {
                let volume = envelope
                    .and_then(|env| env.peak(cue.start, cue.end))
                    .map(|db| format!(", vocal peak {db:.0} dB"))
                    .unwrap_or_default();
                hits.push(ListeningHit {
                    kind: ListeningKind::Ghost,
                    line: Some(index + 1),
                    start: cue.start,
                    end: cue.end,
                    evidence: format!(
                        "no transcript words under \"{}\"{volume}: either a hallucinated cue or a line the ASR skipped; listen again",
                        one_line(&cue.text)
                    ),
                });
            }
            continue;
        }
        mismatch(index, cue, inside, limits, &mut hits);
        low_confidence(index, cue, inside, limits, &mut hits);
        multi_sentence(index, cue, inside, limits, &mut hits);
    }
    split_sentence(cues, &owned, limits, &mut hits);
    hits.sort_by(|a, b| a.start.total_cmp(&b.start));
    hits
}

fn uncovered(
    cues: &[Cue],
    words: &[HeardWord],
    limits: &ListeningLimits,
    hits: &mut Vec<ListeningHit>,
) {
    let covered = |word: &HeardWord| {
        cues.iter().any(|cue| {
            word.mid() >= cue.start - limits.cover_pad_s
                && word.mid() <= cue.end + limits.cover_pad_s
        })
    };
    let mut run: Vec<&HeardWord> = Vec::new();
    let flush = |run: &mut Vec<&HeardWord>, hits: &mut Vec<ListeningHit>| {
        let strong: Vec<&&HeardWord> = run
            .iter()
            .filter(|word| word.probability >= limits.uncovered_min_prob)
            .collect();
        let content = strong
            .iter()
            .flat_map(|word| tokens(&word.text))
            .filter(|token| !FILLERS.contains(&token.as_str()))
            .count();
        if strong.len() >= limits.uncovered_min_words && content >= 1 {
            let first = run[0];
            let last = run[run.len() - 1];
            hits.push(ListeningHit {
                kind: ListeningKind::Uncovered,
                line: None,
                start: round2(first.start),
                end: round2(last.end),
                evidence: format!("transcript has \"{}\" but no cue covers it", joined(run)),
            });
        }
        run.clear();
    };
    for word in words {
        if covered(word) || tokens(&word.text).is_empty() {
            flush(&mut run, hits);
            continue;
        }
        if let Some(last) = run.last()
            && word.start - last.end > 0.8
        {
            flush(&mut run, hits);
        }
        run.push(word);
    }
    flush(&mut run, hits);
}

fn mismatch(
    index: usize,
    cue: &Cue,
    inside: &[&HeardWord],
    limits: &ListeningLimits,
    hits: &mut Vec<ListeningHit>,
) {
    let heard: Vec<String> = inside.iter().flat_map(|word| tokens(&word.text)).collect();
    let written = tokens(&cue.text);
    if heard.len() < 2 || written.is_empty() || heard.len().max(written.len()) < 3 {
        return;
    }
    let mean = inside.iter().map(|word| word.probability).sum::<f64>() / inside.len() as f64;
    if mean < limits.mismatch_min_mean_prob {
        return;
    }
    let sim = similarity(&heard, &written);
    // Confident content words the cue does not contain (e.g. `and` written where `end`
    // was heard, or a dropped leading word).
    let missing: Vec<String> = inside
        .iter()
        .filter(|word| word.probability >= limits.mismatch_strong_prob)
        .flat_map(|word| tokens(&word.text))
        .filter(|token| !FILLERS.contains(&token.as_str()) && !written.contains(token))
        .collect();
    if sim <= limits.mismatch_max_similarity || (!missing.is_empty() && sim < 0.9) {
        let why = if missing.is_empty() {
            format!("similarity {sim:.2}")
        } else {
            format!("cue lacks \"{}\", similarity {sim:.2}", missing.join(" "))
        };
        hits.push(ListeningHit {
            kind: ListeningKind::Mismatch,
            line: Some(index + 1),
            start: cue.start,
            end: cue.end,
            evidence: format!(
                "cue \"{}\" vs transcript \"{}\" ({why}, mean probability {mean:.2})",
                one_line(&cue.text),
                joined(inside)
            ),
        });
    }
}

fn low_confidence(
    index: usize,
    cue: &Cue,
    inside: &[&HeardWord],
    limits: &ListeningLimits,
    hits: &mut Vec<ListeningHit>,
) {
    let weak: Vec<String> = inside
        .iter()
        .enumerate()
        .filter(|(position, word)| {
            let trimmed = word.text.trim_matches(|ch: char| !ch.is_alphanumeric());
            let name_like = *position > 0
                && trimmed.chars().next().is_some_and(char::is_uppercase)
                && trimmed != "I";
            word.probability < limits.low_prob
                || (name_like && word.probability < limits.low_name_prob)
        })
        .map(|(_, word)| format!("{}({:.2})", word.text.trim(), word.probability))
        .collect();
    if weak.is_empty() {
        return;
    }
    hits.push(ListeningHit {
        kind: ListeningKind::LowConfidence,
        line: Some(index + 1),
        start: cue.start,
        end: cue.end,
        evidence: format!(
            "\"{}\" has low-confidence words: {}",
            one_line(&cue.text),
            weak.join(" ")
        ),
    });
}

fn multi_sentence(
    index: usize,
    cue: &Cue,
    inside: &[&HeardWord],
    limits: &ListeningLimits,
    hits: &mut Vec<ListeningHit>,
) {
    for pair in inside.windows(2) {
        let pause = pair[1].start - pair[0].end;
        if pause >= limits.multi_min_pause_s && ends_sentence(&pair[0].text) {
            hits.push(ListeningHit {
                kind: ListeningKind::MultiSentence,
                line: Some(index + 1),
                start: cue.start,
                end: cue.end,
                evidence: format!(
                    "\"{}\" pauses {pause:.2}s after {:.2}s before \"{}\"; can be split at that word boundary",
                    one_line(&cue.text),
                    pair[0].end,
                    pair[1].text.trim()
                ),
            });
            return;
        }
    }
}

fn split_sentence(
    cues: &[Cue],
    owned: &[Vec<&HeardWord>],
    limits: &ListeningLimits,
    hits: &mut Vec<ListeningHit>,
) {
    for (index, pair) in cues.windows(2).enumerate() {
        let (left, right) = (&pair[0], &pair[1]);
        if !speakable(left) || !speakable(right) || right.start - left.end > limits.split_max_gap_s
        {
            continue;
        }
        let chars = left.text.chars().count() + right.text.chars().count();
        let duration = right.end - left.start;
        if duration <= 0.0
            || duration > limits.split_max_merged_s
            || chars > limits.split_max_merged_chars
            || left.text.trim_start().starts_with('-')
            || right.text.trim_start().starts_with('-')
        {
            continue;
        }
        // Two tiny, almost touching cues (`Hello.` / `Anyone?`) read better merged no
        // matter how the ASR segmented them.
        let tiny_pair = tokens(&left.text).len() <= 2
            && tokens(&right.text).len() <= 2
            && left.end - left.start < 1.0
            && right.end - right.start < 1.0
            && right.start - left.end <= 0.1;
        let same_sentence = match (owned[index].last(), owned[index + 1].first()) {
            (Some(tail), Some(head)) => tail.segment == head.segment && !ends_sentence(&tail.text),
            _ => false,
        };
        if !tiny_pair && !same_sentence {
            continue;
        }
        if chars as f64 / duration > limits.split_max_cps {
            continue;
        }
        hits.push(ListeningHit {
            kind: ListeningKind::SplitSentence,
            line: Some(index + 1),
            start: left.start,
            end: right.end,
            evidence: format!(
                "L{} \"{}\" and L{} \"{}\" are one sentence split in two; consider merging",
                index + 1,
                one_line(&left.text),
                index + 2,
                one_line(&right.text)
            ),
        });
    }
}

/// D6 (step one): stretches where the vocal envelope stays active but the transcript
/// has no words. Confirm each with a short-window re-decode
/// (see [`crate::recover`]).
#[must_use]
pub fn voiced_gaps(
    words: &[HeardWord],
    envelope: Envelope<'_>,
    limits: &ListeningLimits,
) -> Vec<ListeningHit> {
    let frames = envelope.db.len();
    let mut covered = vec![false; frames];
    for word in words {
        let lo = ((word.start - limits.gap_word_pad_s - envelope.offset_s) / Envelope::FRAME_S)
            .floor()
            .max(0.0) as usize;
        let hi = ((word.end + limits.gap_word_pad_s - envelope.offset_s) / Envelope::FRAME_S)
            .ceil()
            .max(0.0) as usize;
        for flag in covered.iter_mut().take(hi.min(frames)).skip(lo.min(frames)) {
            *flag = true;
        }
    }
    let active =
        |index: usize| envelope.db[index].is_finite() && envelope.db[index] >= limits.gap_active_db;
    let mut hits = Vec::new();
    let mut index = 0;
    while index < frames {
        if !active(index) || covered[index] {
            index += 1;
            continue;
        }
        let start = index;
        // Bridge dips up to 200 ms so one utterance is not cut into fragments.
        let mut last_active = index;
        while index < frames && !covered[index] && index - last_active <= 20 {
            if active(index) {
                last_active = index;
            }
            index += 1;
        }
        let end = last_active + 1;
        let seconds = (end - start) as f64 * Envelope::FRAME_S;
        if seconds >= limits.gap_min_s {
            let peak = envelope.db[start..end]
                .iter()
                .copied()
                .filter(|db| db.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            let from = round2(envelope.offset_s + start as f64 * Envelope::FRAME_S);
            let to = round2(envelope.offset_s + end as f64 * Envelope::FRAME_S);
            hits.push(ListeningHit {
                kind: ListeningKind::VoicedGap,
                line: None,
                start: from,
                end: to,
                evidence: format!(
                    "{from:.2}-{to:.2}s vocal peak {peak:.0} dB but no transcript words; re-decode a short window"
                ),
            });
        }
    }
    hits
}

fn edit_distance(a: &[char], b: &[char]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let next = (row[j + 1] + 1)
                .min(row[j] + 1)
                .min(prev + usize::from(ca != cb));
            prev = row[j + 1];
            row[j + 1] = next;
        }
    }
    row[b.len()]
}

/// A capitalised word (punctuation and possessive `'s` stripped).
fn proper_token(raw: &str) -> Option<String> {
    let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’');
    let trimmed = trimmed
        .strip_suffix("'s")
        .or_else(|| trimmed.strip_suffix("’s"))
        .unwrap_or(trimmed);
    let first = trimmed.chars().next()?;
    // ALL-CAPS (title cards, OCR) is not a mid-sentence capitalisation signal.
    let all_caps = trimmed.chars().all(char::is_uppercase);
    (first.is_uppercase()
        && !all_caps
        && trimmed.chars().count() >= 3
        && trimmed.chars().all(char::is_alphabetic))
    .then(|| trimmed.to_string())
}

/// A period after an honorific does not end the sentence (`Mr. Vance`).
fn title_abbreviation(raw: &str) -> bool {
    matches!(
        raw.trim_start_matches(['"', '\'', '(', '“', '‘']),
        "Mr." | "Mrs." | "Ms." | "Dr." | "St." | "Jr." | "Sr." | "Sgt." | "Capt." | "Lt." | "Prof."
    )
}

/// Capitalised words that are not sentence-initial (and not after a leading `-`),
/// in order of appearance. Useful for building a name lexicon from cast lists or
/// previously reviewed subtitles.
#[must_use]
pub fn mid_sentence_proper_nouns(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut sentence_start = true;
    for raw in text.split_whitespace() {
        let initial = sentence_start || raw.starts_with('-');
        sentence_start = ends_sentence(raw) && !title_abbreviation(raw);
        if !initial && let Some(token) = proper_token(raw) {
            out.push(token);
        }
    }
    out
}

/// D4n: a mid-sentence capitalised word that is not in `lexicon` but is within
/// 1 letter (words of ≤ 6 letters) or 2 letters (≥ 7 letters) of a lexicon name.
/// Sentence-initial words are skipped because ordinary capitalised verbs collide
/// with names far too often there.
#[must_use]
pub fn name_suspects(cues: &[Cue], lexicon: &[String]) -> Vec<ListeningHit> {
    let names: Vec<(String, Vec<char>)> = lexicon
        .iter()
        .map(|name| (name.clone(), name.to_lowercase().chars().collect()))
        .collect();
    let mut hits = Vec::new();
    for (index, cue) in cues.iter().enumerate() {
        let mut seen: Vec<String> = Vec::new();
        for token in mid_sentence_proper_nouns(&cue.text) {
            if seen.contains(&token) {
                continue;
            }
            seen.push(token.clone());
            let lower: Vec<char> = token.to_lowercase().chars().collect();
            if names.iter().any(|(_, name)| *name == lower) {
                continue;
            }
            // Distance 2 between 5–6 letter words is too common; only relax long names.
            let budget = if lower.len() <= 6 { 1 } else { 2 };
            if let Some((name, distance)) = names
                .iter()
                .filter(|(_, name)| name.len().abs_diff(lower.len()) <= budget)
                .map(|(name, chars)| (name, edit_distance(&lower, chars)))
                .filter(|(_, distance)| *distance <= budget)
                .min_by_key(|(_, distance)| *distance)
            {
                hits.push(ListeningHit {
                    kind: ListeningKind::NameSuspect,
                    line: Some(index + 1),
                    start: cue.start,
                    end: cue.end,
                    evidence: format!("{token} is {distance} letter(s) away from the name {name}"),
                });
            }
        }
    }
    hits
}
