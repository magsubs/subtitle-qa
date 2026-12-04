//! Helpers that annotate cues for a human reviewer. They append to
//! `Cue::review_issue` and never rewrite `Cue::text`.

use crate::cue::Cue;
use crate::listening::{HeardWord, ListeningKind, ListeningLimits, detect, lcs};

/// Prefix of the note written by [`flag_transcript_mismatches`].
pub const TRANSCRIPT_MISMATCH_PREFIX: &str = "transcript disagrees: ";
/// Prefix of the note written by [`flag_ocr_disagreements`].
pub const OCR_DISAGREE_PREFIX: &str = "on-screen text reads ";

const LOW_CLUSTER_MEAN_PROB: f64 = 0.5;
const LOW_CLUSTER_MIN_WORDS: usize = 3;
const OCR_AGREE_RECALL: f64 = 0.8;

fn append_issue(cue: &mut Cue, note: String) {
    cue.review_issue = Some(match cue.review_issue.take() {
        Some(existing) if !existing.is_empty() => format!("{existing}; {note}"),
        _ => note,
    });
}

/// For every D2 hit, record the evidence on the cue (only when the cue has no
/// issue yet). Returns how many cues were flagged.
pub fn flag_transcript_mismatches(cues: &mut [Cue], words: &[HeardWord]) -> usize {
    if words.is_empty() {
        return 0;
    }
    let hits = detect(cues, words, None, &ListeningLimits::default());
    let mut flagged = 0;
    for hit in hits {
        if hit.kind != ListeningKind::Mismatch {
            continue;
        }
        let Some(cue) = hit.line.and_then(|line| cues.get_mut(line - 1)) else {
            continue;
        };
        if cue.review_issue.is_none() {
            cue.review_issue = Some(format!("{TRANSCRIPT_MISMATCH_PREFIX}{}", hit.evidence));
            flagged += 1;
        }
    }
    flagged
}

/// Spans worth a closer look (e.g. a local OCR pass for burned-in captions, or a
/// human listen): cues whose transcript words (≥ 3) average below 0.5, or contain
/// a run of ≥ 3 consecutive words below 0.5. Spans within 1 s are merged; at most
/// `max_spans` are returned.
#[must_use]
pub fn low_confidence_spans(
    cues: &[Cue],
    words: &[HeardWord],
    max_spans: usize,
) -> Vec<(f64, f64)> {
    let mut spans: Vec<(f64, f64)> = Vec::new();
    for cue in cues {
        let inside: Vec<f64> = words
            .iter()
            .filter(|word| {
                let mid = (word.start + word.end) / 2.0;
                mid >= cue.start && mid <= cue.end
            })
            .map(|word| word.probability)
            .collect();
        if inside.len() < LOW_CLUSTER_MIN_WORDS {
            continue;
        }
        let mean = inside.iter().sum::<f64>() / inside.len() as f64;
        let mut run = 0usize;
        let longest_run = inside.iter().fold(0usize, |longest, probability| {
            run = if *probability < LOW_CLUSTER_MEAN_PROB {
                run + 1
            } else {
                0
            };
            longest.max(run)
        });
        if mean >= LOW_CLUSTER_MEAN_PROB && longest_run < LOW_CLUSTER_MIN_WORDS {
            continue;
        }
        match spans.last_mut() {
            Some(last) if cue.start - last.1 <= 1.0 => last.1 = last.1.max(cue.end),
            _ => spans.push((cue.start, cue.end)),
        }
    }
    spans.truncate(max_spans);
    spans
}

fn latin_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|token| token.trim_matches('\'').to_lowercase())
        .filter(|token| !token.is_empty() && token.chars().all(|c| c.is_ascii_alphanumeric()))
        .collect()
}

/// Compares cues with OCR'd on-screen text (as cues) inside `within` spans. When an
/// overlapping English OCR line disagrees with the cue, appends
/// `on-screen text reads "…"` to the cue's `review_issue`.
///
/// Ignored: ALL-CAPS cards (titles, places, dates), non-Latin OCR lines, OCR with
/// fewer than 2 words, duplicate OCR lines, and long cues (≥ 4 words) that share no
/// word at all with the OCR (an unrelated card). Agreement is measured as recall of
/// the cue's tokens so a caption split over two cues still agrees.
pub fn flag_ocr_disagreements(cues: &mut [Cue], ocr: &[Cue], within: &[(f64, f64)]) -> usize {
    let mut flagged = 0;
    for cue in cues.iter_mut() {
        if !within
            .iter()
            .any(|(start, end)| cue.start < *end && cue.end > *start)
        {
            continue;
        }
        let mut overlapping: Vec<&str> = Vec::new();
        for line in ocr {
            let overlap = line.end.min(cue.end) - line.start.max(cue.start);
            let text = line.text.trim();
            let all_caps = text.chars().any(|c| c.is_ascii_alphabetic())
                && !text.chars().any(|c| c.is_ascii_lowercase());
            if overlap > 0.3 * (cue.end - cue.start).min(line.end - line.start)
                && !all_caps
                && !overlapping.contains(&text)
            {
                overlapping.push(text);
            }
        }
        let seen = overlapping.join(" ");
        let ocr_tokens = latin_tokens(&seen);
        let letters = seen.chars().filter(char::is_ascii_alphabetic).count();
        let non_space = seen.chars().filter(|c| !c.is_whitespace()).count();
        if ocr_tokens.len() < 2 || letters * 2 < non_space {
            continue;
        }
        let cue_tokens = latin_tokens(&cue.text);
        let common = lcs(&cue_tokens, &ocr_tokens);
        let recall = common as f64 / cue_tokens.len().max(1) as f64;
        let unrelated_card = common == 0 && cue_tokens.len() >= 4;
        if unrelated_card || recall >= OCR_AGREE_RECALL {
            continue;
        }
        append_issue(cue, format!("{OCR_DISAGREE_PREFIX}\"{seen}\""));
        flagged += 1;
    }
    flagged
}
