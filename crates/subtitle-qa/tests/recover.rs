//! Gap recovery and review helpers on synthetic data.

use subtitle_qa::envelope::MonoPcm;
use subtitle_qa::{
    Cue, GAP_RECOVERED_ISSUE, HeardWord, ListeningLimits, RedecodedGap, WindowTranscriber,
    complement_cues, flag_ocr_disagreements, flag_transcript_mismatches, insert_gap_cues,
    low_confidence_spans, recover_gap_cues, uncovered_voiced_gaps, words_in_gap,
};

fn word(text: &str, start: f64, end: f64, probability: f64) -> HeardWord {
    HeardWord {
        start,
        end,
        text: text.to_string(),
        probability,
        segment: 0,
    }
}

/// 10 ms envelope that is voiced inside `voiced` and silent elsewhere.
fn envelope(frames: usize, voiced: std::ops::Range<f64>) -> Vec<f64> {
    (0..frames)
        .map(|i| {
            if voiced.contains(&(i as f64 / 100.0)) {
                -20.0
            } else {
                -60.0
            }
        })
        .collect()
}

#[test]
fn gap_partly_under_previous_cue_tail_is_still_uncovered() {
    // The previous cue's tail reaches 29.59 s; the voiced gap 29.4–30.0 is mostly
    // uncovered and must still be re-decoded.
    let cues = vec![
        Cue::new(27.03, 29.59, "I think the boat is ready."),
        Cue::new(30.38, 31.11, "It is."),
    ];
    let words = vec![
        word("ready.", 29.1, 29.35, 1.0),
        word("It", 30.1, 30.5, 0.54),
    ];
    let env = envelope(3200, 29.4..30.0);
    let limits = ListeningLimits::default();
    let gaps = uncovered_voiced_gaps(&cues, &words, &env, &limits);
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    let covering = vec![Cue::new(29.0, 30.2, "covered")];
    assert!(uncovered_voiced_gaps(&covering, &words, &env, &limits).is_empty());
}

#[test]
fn gap_words_are_offset_and_filtered() {
    // Window starts at 27.99 s; gap is 29.49–29.95 s.
    let window = vec![
        word("ready.", 1.1, 1.4, 0.99),
        word("Not", 1.47, 1.7, 0.41),
        word("yet!", 1.7, 1.96, 0.94),
        word("It", 2.45, 2.6, 0.93),
        word("uh", 1.5, 1.6, 0.1),
    ];
    let words = words_in_gap(&window, 27.99, (29.49, 29.95));
    let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(texts, vec!["Not", "yet!"]);
    assert!((words[0].start - 29.46).abs() < 0.01);
}

#[test]
fn recovered_cue_fits_between_neighbours_and_is_flagged() {
    let cues = vec![
        Cue::new(27.03, 29.59, "I think the boat is ready."),
        Cue::new(30.38, 31.11, "It is."),
    ];
    let gap = RedecodedGap {
        start: 29.49,
        end: 29.95,
        words: vec![
            word("Not", 29.46, 29.69, 0.41),
            word("yet!", 29.69, 29.95, 0.94),
        ],
    };
    let out = insert_gap_cues(cues, &[gap], Some(60.0), GAP_RECOVERED_ISSUE);
    assert_eq!(out.len(), 3);
    assert_eq!(out[1].text, "Not yet!");
    assert!((out[1].start - 29.64).abs() < 0.011, "{:?}", out[1]);
    assert!(out[1].end <= 30.33 + 1e-9, "{:?}", out[1]);
    assert_eq!(out[1].review_issue.as_deref(), Some(GAP_RECOVERED_ISSUE));
}

#[test]
fn squeezed_or_empty_gaps_add_nothing() {
    let cues = vec![Cue::new(0.0, 1.0, "A."), Cue::new(1.2, 2.0, "B.")];
    let squeezed = RedecodedGap {
        start: 1.0,
        end: 1.2,
        words: vec![word("Hey", 1.05, 1.15, 0.9)],
    };
    let empty = RedecodedGap {
        start: 5.0,
        end: 6.0,
        words: Vec::new(),
    };
    assert_eq!(
        insert_gap_cues(cues.clone(), &[squeezed, empty], None, "x"),
        cues
    );
}

/// Fake ASR: "hears" a fixed exclamation 1.5 s into every window.
struct Scripted {
    calls: Vec<(usize, usize)>,
}

impl WindowTranscriber for Scripted {
    type Error = String;

    fn transcribe_window(
        &mut self,
        samples: &[f32],
        sample_rate: usize,
    ) -> Result<Vec<HeardWord>, String> {
        self.calls.push((samples.len(), sample_rate));
        Ok(vec![
            word("Duck!", 1.5, 1.9, 0.88),
            word("noise", 0.1, 0.3, 0.05),
        ])
    }
}

#[test]
fn end_to_end_recovery_with_a_scripted_transcriber() {
    let cues = vec![
        Cue::new(0.5, 2.0, "Hold the line."),
        Cue::new(5.0, 6.5, "Steady now."),
    ];
    let words = vec![
        word("Hold", 0.6, 0.9, 0.95),
        word("the", 0.9, 1.0, 0.99),
        word("line.", 1.0, 1.6, 0.97),
        word("Steady", 5.1, 5.6, 0.96),
        word("now.", 5.6, 6.0, 0.94),
    ];
    let env = envelope(800, 3.0..3.4);
    let audio = MonoPcm {
        samples: vec![0; 8 * 16_000],
        sample_rate: 16_000,
    };
    let mut asr = Scripted { calls: Vec::new() };
    let out = recover_gap_cues(cues, &words, &env, &audio, &mut asr, Some(8.0), |_, _| {});
    assert_eq!(asr.calls.len(), 1);
    assert_eq!(asr.calls[0].1, 16_000);
    let texts: Vec<&str> = out.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, vec!["Hold the line.", "Duck!", "Steady now."]);
    assert_eq!(out[1].review_issue.as_deref(), Some(GAP_RECOVERED_ISSUE));
    // Window starts at 3.0 - 1.5 = 1.5 s, so the word lands at 3.0–3.4 s.
    assert!((out[1].start - 2.95).abs() < 0.011, "{:?}", out[1]);
}

#[test]
fn complement_fills_dialogue_missing_from_a_partial_track() {
    let cues = vec![Cue::new(0.0, 1.0, "NORTH SHORE, 1911")];
    let words = vec![
        word("Where", 3.0, 3.3, 0.94),
        word("are", 3.3, 3.4, 0.97),
        word("the", 3.4, 3.5, 0.98),
        word("nets?", 3.5, 3.9, 0.92),
    ];
    let out = complement_cues(cues, &words, Some(10.0), "added from ASR");
    assert_eq!(out.len(), 2);
    assert_eq!(out[1].text, "Where are the nets?");
    assert_eq!(out[1].review_issue.as_deref(), Some("added from ASR"));
}

#[test]
fn mismatch_is_flagged_without_touching_text() {
    let mut cues = vec![Cue::new(1.0, 3.0, "Bring the blue crate inside.")];
    let words = vec![
        word("Bring", 1.1, 1.3, 0.97),
        word("the", 1.3, 1.4, 0.99),
        word("glue", 1.4, 1.7, 0.95),
        word("straight", 1.7, 2.1, 0.93),
        word("inside.", 2.1, 2.6, 0.96),
    ];
    assert_eq!(flag_transcript_mismatches(&mut cues, &words), 1);
    assert_eq!(cues[0].text, "Bring the blue crate inside.");
    let issue = cues[0].review_issue.as_deref().unwrap();
    assert!(issue.contains("glue"), "{issue}");
}

#[test]
fn low_confidence_cues_become_spans() {
    let cues = vec![
        Cue::new(0.0, 2.0, "Clear line here."),
        Cue::new(50.0, 52.0, "Mumbled words here."),
        Cue::new(52.5, 54.0, "More mumbling now."),
    ];
    let words = vec![
        word("Clear", 0.1, 0.5, 0.9),
        word("line", 0.5, 0.9, 0.9),
        word("here.", 0.9, 1.3, 0.9),
        word("Mumbled", 50.1, 50.5, 0.2),
        word("words", 50.5, 51.0, 0.3),
        word("here.", 51.0, 51.5, 0.4),
        word("More", 52.6, 53.0, 0.1),
        word("mumbling", 53.0, 53.4, 0.3),
        word("now.", 53.4, 53.8, 0.2),
    ];
    assert_eq!(low_confidence_spans(&cues, &words, 8), vec![(50.0, 54.0)]);

    // Mean above the bar but with a run of three weak words at the end.
    let cues = vec![Cue::new(
        10.0,
        13.0,
        "Friends, this is the end of our voyage.",
    )];
    let probs = [0.79, 0.98, 0.98, 0.94, 0.98, 0.97, 0.40, 0.30, 0.29];
    let words: Vec<HeardWord> = probs
        .iter()
        .enumerate()
        .map(|(i, p)| word("w", 10.0 + i as f64 * 0.3, 10.2 + i as f64 * 0.3, *p))
        .collect();
    assert_eq!(low_confidence_spans(&cues, &words, 8), vec![(10.0, 13.0)]);
    assert!(low_confidence_spans(&cues, &words, 0).is_empty());
}

#[test]
fn ocr_disagreement_is_appended_not_replacing() {
    let mut cues = vec![
        Cue::new(0.0, 2.0, "Both."),
        Cue::new(2.0, 4.0, "We sail now."),
        Cue::new(4.0, 6.0, "Bonjour."),
    ];
    cues[0].review_issue = Some("low confidence".into());
    let ocr = vec![
        Cue::new(0.1, 1.9, "Bram, wait for me."),
        Cue::new(2.1, 3.9, "We sail now!"),
        Cue::new(4.1, 5.9, "你好啊朋友们"),
    ];
    assert_eq!(flag_ocr_disagreements(&mut cues, &ocr, &[(0.0, 6.0)]), 1);
    assert_eq!(
        cues[0].review_issue.as_deref(),
        Some("low confidence; on-screen text reads \"Bram, wait for me.\"")
    );
    assert!(cues[1].review_issue.is_none());
    assert!(cues[2].review_issue.is_none());

    // Caption split over two cues, duplicated OCR, ALL-CAPS card, unrelated card,
    // outside the probe span: none are flagged.
    let mut cues = vec![
        Cue::new(0.0, 1.0, "We sail"),
        Cue::new(1.0, 2.0, "now, Bram."),
        Cue::new(2.0, 3.0, "Mumbled words."),
        Cue::new(3.0, 4.0, "Something else entirely here."),
        Cue::new(9.0, 10.0, "Outside span."),
    ];
    let ocr = vec![
        Cue::new(0.0, 2.0, "We sail now, Bram."),
        Cue::new(0.0, 2.0, "We sail now, Bram."),
        Cue::new(2.0, 3.0, "NORTH SHORE, 1911"),
        Cue::new(3.0, 4.0, "Coming this spring"),
        Cue::new(9.0, 10.0, "Inside a different card"),
    ];
    assert_eq!(flag_ocr_disagreements(&mut cues, &ocr, &[(0.0, 4.0)]), 0);
}
