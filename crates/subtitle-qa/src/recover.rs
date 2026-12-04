//! Recover lines that whole-film Whisper skipped.
//!
//! Long-form Whisper decoding works in 30 s windows and tends to drop short
//! utterances that sit between longer sentences (`No!`, `Run!`, a name shouted
//! across a room). The recipe here:
//!
//! 1. [`uncovered_voiced_gaps`]: find stretches where the vocal envelope is active,
//!    the transcript has no words, and the existing cues do not already cover it.
//! 2. [`redecode_gaps`]: cut a short window (gap ± [`REDECODE_PAD_S`]) and run ASR
//!    on just that window through any [`WindowTranscriber`].
//! 3. [`insert_gap_cues`]: turn the recovered words into new cues flagged for
//!    review, without moving or overlapping existing cues.

use crate::cue::{Cue, round2};
use crate::envelope::MonoPcm;
use crate::listening::{Envelope, HeardWord, ListeningKind, ListeningLimits, detect, voiced_gaps};

/// Context kept on each side of a gap when re-decoding. About 1.5 s is enough for
/// Whisper to hear a one- or two-word exclamation in context.
pub const REDECODE_PAD_S: f64 = 1.5;
/// Minimum probability of a re-decoded word. Short-window noise tends to decode
/// to very low-probability words; real speech is usually well above this.
pub const REDECODE_MIN_PROB: f64 = 0.35;
/// `review_issue` set on cues created by [`insert_gap_cues`].
pub const GAP_RECOVERED_ISSUE: &str =
    "recovered by short-window re-decode (whole-film ASR skipped it); needs review";
/// Default cap on gaps re-decoded per file, so a noisy file cannot take forever.
pub const MAX_GAPS: usize = 40;

const MIN_CUE_GAP_S: f64 = 0.05;
const MIN_RECOVERED_S: f64 = 0.3;
const TAIL_PAD_S: f64 = 0.25;
const HEAD_PAD_S: f64 = 0.05;

/// Re-decoded words for one gap, already in source-media time.
#[derive(Debug, Clone, PartialEq)]
pub struct RedecodedGap {
    pub start: f64,
    pub end: f64,
    pub words: Vec<HeardWord>,
}

/// Anything that can transcribe a short mono window with word timestamps
/// (times relative to the window start).
pub trait WindowTranscriber {
    type Error: std::fmt::Display;

    fn transcribe_window(
        &mut self,
        samples: &[f32],
        sample_rate: usize,
    ) -> Result<Vec<HeardWord>, Self::Error>;
}

/// D6 gaps that the existing cues cover by less than half. A previous cue's tail
/// padding often overlaps the start of a gap; that must not hide the gap.
/// The envelope must start at t = 0.
#[must_use]
pub fn uncovered_voiced_gaps(
    cues: &[Cue],
    words: &[HeardWord],
    envelope_db: &[f64],
    limits: &ListeningLimits,
) -> Vec<(f64, f64)> {
    voiced_gaps(
        words,
        Envelope {
            db: envelope_db,
            offset_s: 0.0,
        },
        limits,
    )
    .into_iter()
    .filter(|gap| {
        let covered: f64 = cues
            .iter()
            .map(|cue| (gap.end.min(cue.end) - gap.start.max(cue.start)).max(0.0))
            .sum();
        covered < 0.5 * (gap.end - gap.start)
    })
    .map(|gap| (gap.start, gap.end))
    .collect()
}

/// Keeps window words whose midpoint falls inside the gap (± 0.1 s), that contain
/// letters and have probability ≥ [`REDECODE_MIN_PROB`], shifted to source time.
#[must_use]
pub fn words_in_gap(
    window_words: &[HeardWord],
    clip_start: f64,
    gap: (f64, f64),
) -> Vec<HeardWord> {
    window_words
        .iter()
        .filter_map(|word| {
            let start = word.start + clip_start;
            let end = word.end + clip_start;
            let mid = (start + end) / 2.0;
            let inside = mid >= gap.0 - 0.1 && mid <= gap.1 + 0.1;
            let has_letters = word.text.chars().any(char::is_alphabetic);
            (inside && has_letters && word.probability >= REDECODE_MIN_PROB).then(|| HeardWord {
                start: round2(start),
                end: round2(end),
                text: word.text.trim().to_string(),
                probability: word.probability,
                segment: word.segment,
            })
        })
        .collect()
}

/// Re-decodes up to `limit` gaps from `audio` with `asr`. Windows that fail to
/// transcribe are skipped (the error is reported through `on_error`).
pub fn redecode_gaps<T: WindowTranscriber>(
    asr: &mut T,
    audio: &MonoPcm,
    gaps: &[(f64, f64)],
    limit: usize,
    mut on_error: impl FnMut((f64, f64), &T::Error),
) -> Vec<RedecodedGap> {
    let rate = audio.sample_rate;
    let total = audio.samples.len();
    let mut out = Vec::new();
    for &(start, end) in gaps.iter().take(limit) {
        let clip_start = (start - REDECODE_PAD_S).max(0.0);
        let clip_end = end + REDECODE_PAD_S;
        let lo = ((clip_start * rate as f64) as usize).min(total);
        let hi = ((clip_end * rate as f64).ceil() as usize).min(total);
        if lo >= hi {
            continue;
        }
        let window: Vec<f32> = audio.samples[lo..hi]
            .iter()
            .map(|&s| f32::from(s) / 32_768.0)
            .collect();
        match asr.transcribe_window(&window, rate) {
            Ok(words) => out.push(RedecodedGap {
                start,
                end,
                words: words_in_gap(&words, lo as f64 / rate as f64, (start, end)),
            }),
            Err(error) => on_error((start, end), &error),
        }
    }
    out
}

/// Turns re-decoded words into new cues flagged with `issue`. New cues are fitted
/// between their neighbours (never squeezing or overlapping an existing cue);
/// gaps that do not leave at least 0.3 s are dropped. Output is sorted.
#[must_use]
pub fn insert_gap_cues(
    mut cues: Vec<Cue>,
    redecoded: &[RedecodedGap],
    duration: Option<f64>,
    issue: &str,
) -> Vec<Cue> {
    for gap in redecoded {
        let (Some(first), Some(last)) = (gap.words.first(), gap.words.last()) else {
            continue;
        };
        let prev_end = cues
            .iter()
            .filter(|cue| cue.start < first.start)
            .map(|cue| cue.end)
            .fold(f64::NEG_INFINITY, f64::max);
        let next_start = cues
            .iter()
            .filter(|cue| cue.start >= first.start)
            .map(|cue| cue.start)
            .fold(f64::INFINITY, f64::min);
        let mut start = (first.start - HEAD_PAD_S)
            .max(prev_end + MIN_CUE_GAP_S)
            .max(0.0);
        let mut end = (last.end + TAIL_PAD_S).min(next_start - MIN_CUE_GAP_S);
        if let Some(duration) = duration {
            end = end.min(duration);
        }
        start = round2(start);
        end = round2(end);
        let overlaps = cues.iter().any(|cue| start < cue.end && end > cue.start);
        if end - start < MIN_RECOVERED_S || overlaps {
            continue;
        }
        let text = gap
            .words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut cue = Cue::new(start, end, text);
        cue.review_issue = Some(issue.to_string());
        cues.push(cue);
    }
    cues.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.end.total_cmp(&b.end)));
    cues
}

/// One-shot: find gaps → re-decode → insert cues flagged with
/// [`GAP_RECOVERED_ISSUE`].
pub fn recover_gap_cues<T: WindowTranscriber>(
    cues: Vec<Cue>,
    words: &[HeardWord],
    envelope_db: &[f64],
    audio: &MonoPcm,
    asr: &mut T,
    duration: Option<f64>,
    on_error: impl FnMut((f64, f64), &T::Error),
) -> Vec<Cue> {
    let gaps = uncovered_voiced_gaps(&cues, words, envelope_db, &ListeningLimits::default());
    if gaps.is_empty() {
        return cues;
    }
    let redecoded = redecode_gaps(asr, audio, &gaps, MAX_GAPS, on_error);
    insert_gap_cues(cues, &redecoded, duration, GAP_RECOVERED_ISSUE)
}

/// Fill in dialogue that a partial subtitle track (for example one OCR'd from
/// burned-in captions that only covers on-screen text) is missing, using D1
/// uncovered transcript runs. New cues get `issue` as their `review_issue`.
#[must_use]
pub fn complement_cues(
    cues: Vec<Cue>,
    words: &[HeardWord],
    duration: Option<f64>,
    issue: &str,
) -> Vec<Cue> {
    let hits = detect(&cues, words, None, &ListeningLimits::default());
    let gaps: Vec<RedecodedGap> = hits
        .iter()
        .filter(|hit| hit.kind == ListeningKind::Uncovered)
        .map(|hit| RedecodedGap {
            start: hit.start,
            end: hit.end,
            words: words
                .iter()
                .filter(|word| word.start >= hit.start - 0.01 && word.end <= hit.end + 0.01)
                .cloned()
                .collect(),
        })
        .collect();
    insert_gap_cues(cues, &gaps, duration, issue)
}
