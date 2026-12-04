//! Snap ASR-timed cue starts to the measured vocal onset and trim trailing
//! silence, using a 10 ms dB envelope (see [`crate::envelope`]).
//!
//! Whisper word timestamps tend to start early (they absorb breaths, music hits
//! and the previous word's tail). A vocal-stem envelope gives a sharper onset.

use crate::cue::{Cue, round2};

const FRAME_S: f64 = 0.01;
/// Minimum on-screen time a moved cue is extended to.
pub const READ_MIN_S: f64 = 0.7;
/// Pad kept after the last voiced frame.
pub const SPEECH_TAIL_PAD_S: f64 = 0.25;
/// Cues never end closer than this to the media end.
pub const CLAMP_MARGIN_S: f64 = 0.5;

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    ordered[ordered.len() / 2]
}

/// Finds a speech onset in `envelope[search_start..search_end]` (10 ms frames).
/// Rejects brief (< 50 ms) transients and falls back to a sustained level-crossing
/// detector for gradual breathy or whispered fade-ins.
#[must_use]
pub fn find_voice_onset(
    envelope: &[f64],
    search_start: usize,
    search_end: usize,
    rise_db: f64,
    frame_s: f64,
) -> Option<f64> {
    let bound = search_end.min(envelope.len().saturating_sub(6));
    if search_start >= bound {
        return None;
    }
    for frame in search_start..bound {
        let before = median(&envelope[frame.saturating_sub(25)..frame]);
        let after = median(&envelope[frame..frame + 6]);
        let current = envelope[frame];
        if current - before >= rise_db - 2.0 && after - before >= rise_db {
            // Require energy sustained over 120 ms when available so a short
            // percussion/SFX bleed does not steal the onset.
            let sustained = if frame + 12 <= envelope.len() {
                median(&envelope[frame..frame + 12]) - before >= rise_db - 3.0
            } else {
                true
            };
            if sustained {
                return Some(frame as f64 * frame_s);
            }
        }
    }

    // Gradual fade-ins that rise over > 250 ms without a single +8 dB step.
    let window_peak = envelope[search_start..bound]
        .iter()
        .copied()
        .filter(|db| db.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if window_peak >= -38.0 && envelope[search_start] <= -48.0 {
        let thresh = (window_peak - 24.0).max(-45.0);
        for frame in search_start..bound {
            if envelope[frame..frame + 6].iter().all(|&db| db >= thresh) {
                return Some(frame as f64 * frame_s);
            }
        }
    }
    None
}

/// Trims trailing silence from cue ends. Returns the indices of trimmed cues.
pub fn snap_ends_to_voice_offset(
    cues: &mut [Cue],
    envelope_db: &[f64],
    duration: Option<f64>,
) -> Vec<usize> {
    const MIN_TRIM_TAIL_S: f64 = 0.40;
    const MIN_REDUCTION_S: f64 = 0.15;
    const ACTIVE_FLOOR_DB: f64 = -50.0;
    const GLOBAL_MARGIN_DB: f64 = 25.0;
    const LOCAL_MARGIN_DB: f64 = 22.0;
    const FLOOR_MIN_DB: f64 = -55.0;
    const FLOOR_MAX_DB: f64 = -35.0;

    if cues.is_empty() || envelope_db.is_empty() {
        return Vec::new();
    }
    let mut active: Vec<f64> = envelope_db
        .iter()
        .copied()
        .filter(|db| db.is_finite() && *db > ACTIVE_FLOOR_DB)
        .collect();
    if active.is_empty() {
        return Vec::new();
    }
    active.sort_by(f64::total_cmp);
    let p90 = active[(active.len() - 1) * 9 / 10];
    let global_floor = (p90 - GLOBAL_MARGIN_DB).clamp(FLOOR_MIN_DB, FLOOR_MAX_DB);
    let clip_limit = duration.map(|d| (d - CLAMP_MARGIN_S).max(0.0));

    let mut trimmed = Vec::new();
    for (index, cue) in cues.iter_mut().enumerate() {
        if cue.end - cue.start <= READ_MIN_S + 0.30 {
            continue;
        }
        let start_frame = (cue.start.max(0.0) / FRAME_S).floor() as usize;
        let end_frame = (cue.end.max(0.0) / FRAME_S)
            .ceil()
            .min(envelope_db.len() as f64) as usize;
        if start_frame >= end_frame || end_frame > envelope_db.len() {
            continue;
        }
        let peak_of = |from: usize| {
            envelope_db[from..end_frame]
                .iter()
                .copied()
                .filter(|db| db.is_finite())
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let cue_peak = peak_of(start_frame);
        if cue_peak < global_floor {
            continue;
        }
        // Reference the last 1 s when it is active so an earlier shout cannot raise
        // the local floor and chop off a quiet trailing word.
        let tail_peak = peak_of(end_frame.saturating_sub(100).max(start_frame));
        let ref_peak = if tail_peak >= global_floor {
            tail_peak
        } else {
            cue_peak
        };
        let local_floor = (ref_peak - LOCAL_MARGIN_DB).max(global_floor);
        let Some(last_active) = (start_frame..end_frame)
            .rev()
            .find(|&frame| envelope_db[frame] >= local_floor)
        else {
            continue;
        };
        let last_active_s = (last_active + 1) as f64 * FRAME_S;
        if cue.end - last_active_s >= MIN_TRIM_TAIL_S {
            let mut new_end = (last_active_s + SPEECH_TAIL_PAD_S).max(cue.start + READ_MIN_S);
            if let Some(limit) = clip_limit {
                new_end = new_end.min(limit.max(cue.start + 0.3));
            }
            new_end = round2(new_end);
            if cue.end - new_end >= MIN_REDUCTION_S {
                cue.end = new_end;
                trimmed.push(index);
            }
        }
    }
    trimmed
}

/// Moves ASR-timed cue starts forward to the vocal onset (never backward, at most
/// 0.9 s) and then trims trailing silence. The envelope must start at t = 0.
/// Returns `(onset_moved, offset_trimmed)` cue indices.
pub fn snap_asr_cues_to_voice_envelope(
    cues: &mut [Cue],
    envelope_db: &[f64],
    duration: Option<f64>,
) -> (Vec<usize>, Vec<usize>) {
    const RISE_DB: f64 = 8.0;
    const MAX_SHIFT_S: f64 = 0.9;
    const LEAD_S: f64 = 0.05;

    if cues.is_empty() || envelope_db.len() < 8 {
        return (Vec::new(), Vec::new());
    }

    let mut onset_moved = Vec::new();
    for (index, cue) in cues.iter_mut().enumerate() {
        let search_start = 1.max(((cue.start - 0.10).max(0.0) / FRAME_S) as usize);
        let search_end =
            ((cue.start + MAX_SHIFT_S).min(cue.end - 0.35).max(0.0) / FRAME_S) as usize;
        if let Some(onset) =
            find_voice_onset(envelope_db, search_start, search_end, RISE_DB, FRAME_S)
            && onset > cue.start + 0.08
        {
            let new_start = round2(onset - LEAD_S);
            if new_start > cue.start && cue.end - new_start >= 0.35 {
                cue.start = new_start;
                onset_moved.push(index);
            }
        }
    }

    for &index in &onset_moved {
        if cues[index].end - cues[index].start < READ_MIN_S {
            let next_limit = if index + 1 < cues.len() {
                cues[index + 1].start - 0.05
            } else {
                f64::INFINITY
            };
            let dur_limit = duration.map_or(f64::INFINITY, |d| {
                (d - CLAMP_MARGIN_S).max(cues[index].start + 0.3)
            });
            let limit = next_limit.min(dur_limit);
            cues[index].end = round2(
                cues[index]
                    .end
                    .max((cues[index].start + READ_MIN_S).min(limit)),
            );
        }
    }

    let offset_trimmed = snap_ends_to_voice_offset(cues, envelope_db, duration);
    (onset_moved, offset_trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advances_early_start_and_trims_tail() {
        let mut env = vec![-70.0; 400];
        env[150..240].fill(-15.0);
        let mut cues = vec![Cue::new(1.0, 3.5, "Keep the lantern lit")];
        let (onset, offset) = snap_asr_cues_to_voice_envelope(&mut cues, &env, Some(10.0));
        assert_eq!(onset, vec![0]);
        assert_eq!(offset, vec![0]);
        assert!((cues[0].start - 1.45).abs() < 1e-6, "got {}", cues[0].start);
        assert!((cues[0].end - 2.65).abs() < 1e-6, "got {}", cues[0].end);
    }

    #[test]
    fn ignores_transient_spike_and_handles_gradual_fade_in() {
        // 30 ms transient at 1.10 s before real speech at 1.45 s.
        let mut env = vec![-55.0; 400];
        env[110..113].fill(-20.0);
        env[145..230].fill(-18.0);
        let mut cues = vec![Cue::new(1.0, 2.5, "Over the ridge")];
        let (moved, _) = snap_asr_cues_to_voice_envelope(&mut cues, &env, Some(10.0));
        assert_eq!(moved, vec![0]);
        assert!((cues[0].start - 1.40).abs() < 1e-6, "got {}", cues[0].start);

        // Breathy fade-in over 300 ms without a +8 dB step.
        let mut fade = vec![-55.0; 400];
        for i in 0..30 {
            fade[125 + i] = -55.0 + (i as f64) * 1.1;
        }
        fade[155..240].fill(-22.0);
        let mut cues = vec![Cue::new(1.0, 2.5, "Quietly now")];
        let (moved, _) = snap_asr_cues_to_voice_envelope(&mut cues, &fade, Some(10.0));
        assert_eq!(moved, vec![0]);
        assert!(
            cues[0].start >= 1.25 && cues[0].start <= 1.50,
            "got {}",
            cues[0].start
        );
    }

    #[test]
    fn silent_envelope_moves_nothing() {
        let env = vec![-55.0; 400];
        let mut cues = vec![Cue::new(1.0, 2.5, "Nothing here")];
        let before = cues.clone();
        assert_eq!(
            snap_asr_cues_to_voice_envelope(&mut cues, &env, None),
            (vec![], vec![])
        );
        assert_eq!(cues, before);
    }
}
