//! # subtitle-qa
//!
//! Listening QA for subtitles. Cross-check subtitle cues against ASR word
//! timestamps (for example Whisper with `word_timestamps`) and a vocal-stem
//! loudness envelope, report per-line problems, and recover lines that
//! whole-film decoding skipped.
//!
//! The core crate is pure Rust with `serde` as its only dependency: it runs no
//! inference. Bring your own transcript and (optionally) a 10 ms dB envelope of
//! the separated vocal track.
//!
//! ```
//! use subtitle_qa::{Cue, HeardWord, ListeningLimits, detect};
//!
//! let cues = vec![Cue::new(0.0, 1.2, "Fetch the kettle.")];
//! let words = vec![
//!     HeardWord { start: 0.1, end: 0.4, text: "Fetch".into(), probability: 0.97, segment: 0 },
//!     HeardWord { start: 0.4, end: 0.6, text: "the".into(), probability: 0.99, segment: 0 },
//!     HeardWord { start: 0.6, end: 1.0, text: "kettle.".into(), probability: 0.95, segment: 0 },
//!     HeardWord { start: 4.0, end: 4.3, text: "Mind".into(), probability: 0.92, segment: 1 },
//!     HeardWord { start: 4.3, end: 4.7, text: "the".into(), probability: 0.98, segment: 1 },
//!     HeardWord { start: 4.7, end: 5.1, text: "step.".into(), probability: 0.94, segment: 1 },
//! ];
//! let hits = detect(&cues, &words, None, &ListeningLimits::default());
//! assert_eq!(hits.len(), 1);
//! assert_eq!(hits[0].kind.id(), "D1"); // "Mind the step." has no cue
//! ```

pub mod cue;
pub mod envelope;
pub mod listening;
pub mod recover;
pub mod review;
pub mod snap;

pub use cue::{Cue, CueKind, SrtError, parse_srt, round2, write_srt};
pub use envelope::{MonoPcm, read_wav_mono_i16, rms_envelope_db_from_pcm_i16};
pub use listening::{
    Envelope, HeardWord, ListeningHit, ListeningKind, ListeningLimits, detect,
    mid_sentence_proper_nouns, name_suspects, voiced_gaps,
};
pub use recover::{
    GAP_RECOVERED_ISSUE, RedecodedGap, WindowTranscriber, complement_cues, insert_gap_cues,
    recover_gap_cues, redecode_gaps, uncovered_voiced_gaps, words_in_gap,
};
pub use review::{flag_ocr_disagreements, flag_transcript_mismatches, low_confidence_spans};
pub use snap::snap_asr_cues_to_voice_envelope;
