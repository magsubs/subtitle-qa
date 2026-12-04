//! Detector behaviour on small synthetic scenes (all dialogue is invented).

use subtitle_qa::{
    Cue, Envelope, HeardWord, ListeningHit, ListeningKind, ListeningLimits, detect, name_suspects,
    voiced_gaps,
};

fn word(start: f64, end: f64, text: &str, probability: f64, segment: usize) -> HeardWord {
    HeardWord {
        start,
        end,
        text: text.to_string(),
        probability,
        segment,
    }
}

fn kinds(hits: &[ListeningHit]) -> Vec<ListeningKind> {
    hits.iter().map(|hit| hit.kind).collect()
}

fn run(cues: &[Cue], words: &[HeardWord]) -> Vec<ListeningHit> {
    detect(cues, words, None, &ListeningLimits::default())
}

#[test]
fn d1_uncovered_words_without_cue_are_reported() {
    let cues = vec![Cue::new(0.0, 1.0, "Over here.")];
    let words = vec![
        word(0.1, 0.5, "Over", 0.9, 0),
        word(0.5, 0.9, "here.", 0.9, 0),
        word(3.0, 3.3, "Bring", 0.95, 1),
        word(3.3, 3.5, "the", 0.95, 1),
        word(3.5, 3.8, "copper", 0.95, 1),
        word(3.8, 4.1, "kettle.", 0.95, 1),
    ];
    let hits = run(&cues, &words);
    assert_eq!(kinds(&hits), vec![ListeningKind::Uncovered]);
    assert_eq!(hits[0].line, None);
    assert!(hits[0].evidence.contains("copper kettle"));
}

#[test]
fn d1_filler_only_or_weak_runs_are_ignored() {
    let cues = vec![Cue::new(0.0, 1.0, "Go.")];
    let words = vec![
        word(0.2, 0.6, "Go.", 0.9, 0),
        word(3.0, 3.2, "Whoa,", 0.9, 1),
        word(3.2, 3.4, "whoa.", 0.9, 1),
        word(5.0, 5.3, "something", 0.2, 2),
        word(5.3, 5.6, "garbled", 0.2, 2),
    ];
    assert!(run(&cues, &words).is_empty());
}

#[test]
fn d2_confident_transcript_disagreeing_with_cue_is_mismatch() {
    // The cue wrote "and" where the speaker clearly said "end", and dropped "Will".
    let cues = vec![Cue::new(
        10.7,
        13.8,
        "Captain Orla and the Gulls and the harbour.",
    )];
    let words: Vec<HeardWord> = [
        (10.36, "Will", 0.71),
        (10.76, "Captain", 1.0),
        (11.02, "Orla", 0.98),
        (11.48, "and", 1.0),
        (11.7, "the", 1.0),
        (11.86, "Gulls", 1.0),
        (12.36, "end", 1.0),
        (12.6, "the", 1.0),
        (12.9, "harbour?", 0.97),
    ]
    .iter()
    .map(|(start, text, prob)| word(*start, start + 0.2, text, *prob, 0))
    .collect();
    let hits = run(&cues, &words);
    assert_eq!(kinds(&hits), vec![ListeningKind::Mismatch]);
    assert!(hits[0].evidence.contains("end"), "{}", hits[0].evidence);
}

#[test]
fn matching_cue_is_silent() {
    let cues = vec![Cue::new(0.0, 2.0, "We plant them.")];
    let words = vec![
        word(0.1, 0.4, "We", 0.97, 0),
        word(0.4, 0.8, "plant", 0.97, 0),
        word(0.8, 1.2, "them.", 1.0, 0),
    ];
    assert!(run(&cues, &words).is_empty());
}

#[test]
fn d3_cue_without_any_heard_word_is_ghost() {
    let cues = vec![Cue::new(23.4, 24.08, "Listen.")];
    let words = vec![
        word(21.96, 22.3, "lighthouse.", 0.97, 0),
        word(24.6, 24.9, "We'd", 0.96, 1),
    ];
    let hits = run(&cues, &words);
    assert_eq!(kinds(&hits), vec![ListeningKind::Ghost]);
    assert_eq!(hits[0].line, Some(1));
}

#[test]
fn d3_evidence_reports_vocal_level_and_music_cues_are_skipped() {
    let cues = vec![Cue::new(1.0, 2.0, "Listen."), Cue::new(3.0, 4.0, "♪ ♪")];
    let mut db = vec![-55.0; 500];
    db[110..150].fill(-21.0);
    let hits = detect(
        &cues,
        &[],
        Some(Envelope {
            db: &db,
            offset_s: 0.0,
        }),
        &ListeningLimits::default(),
    );
    assert_eq!(kinds(&hits), vec![ListeningKind::Ghost]);
    assert!(hits[0].evidence.contains("-21 dB"), "{}", hits[0].evidence);
}

#[test]
fn d4_low_probability_name_is_flagged_without_mismatch() {
    let cues = vec![Cue::new(40.6, 42.9, "Leave it to me, Mr. Vane.")];
    let words = vec![
        word(40.6, 40.8, "Leave", 0.98, 0),
        word(40.8, 40.9, "it", 0.99, 0),
        word(40.9, 41.0, "to", 0.99, 0),
        word(41.0, 41.2, "me,", 0.44, 0),
        word(41.42, 41.6, "Mr.", 0.8, 0),
        word(41.64, 41.9, "Wayne.", 0.10, 0),
    ];
    let hits = run(&cues, &words);
    assert!(kinds(&hits).contains(&ListeningKind::LowConfidence));
    assert!(!kinds(&hits).contains(&ListeningKind::Mismatch));
}

#[test]
fn d5_one_transcript_sentence_split_over_two_cues_suggests_merge() {
    let cues = vec![
        Cue::new(50.63, 51.34, "We have to row for that."),
        Cue::new(51.39, 52.09, "Right."),
    ];
    let words = vec![
        word(50.68, 50.8, "we", 0.99, 7),
        word(50.8, 50.92, "have", 0.9, 7),
        word(50.92, 50.94, "to", 0.92, 7),
        word(50.94, 51.06, "row", 1.0, 7),
        word(51.06, 51.22, "for", 0.99, 7),
        word(51.22, 51.3, "that,", 0.96, 7),
        word(51.44, 51.7, "right?", 0.85, 7),
    ];
    let hits = run(&cues, &words);
    assert!(
        kinds(&hits).contains(&ListeningKind::SplitSentence),
        "{hits:?}"
    );
}

#[test]
fn d5_separate_sentences_are_not_merged() {
    let cues = vec![
        Cue::new(0.0, 1.5, "Those are odd socks."),
        Cue::new(1.6, 2.8, "You're an odd duck."),
    ];
    let words = vec![
        word(0.1, 0.4, "Those", 0.99, 0),
        word(0.4, 0.6, "are", 1.0, 0),
        word(0.6, 0.9, "odd", 1.0, 0),
        word(0.9, 1.4, "socks.", 1.0, 0),
        word(1.7, 2.0, "You're", 1.0, 0),
        word(2.0, 2.1, "an", 1.0, 0),
        word(2.1, 2.4, "odd", 1.0, 0),
        word(2.4, 2.7, "duck.", 1.0, 0),
    ];
    assert!(run(&cues, &words).is_empty());
}

#[test]
fn d5s_pause_after_sentence_end_inside_one_cue_suggests_split() {
    let cues = vec![Cue::new(25.1, 28.3, "Pim! Tova! Tell me it worked.")];
    let words = vec![
        word(25.16, 25.6, "Pim.", 0.64, 0),
        word(25.92, 26.3, "Tova.", 0.95, 0),
        word(27.06, 27.3, "Tell", 0.88, 1),
        word(27.32, 27.4, "me", 1.0, 1),
        word(27.42, 27.5, "it", 1.0, 1),
        word(27.52, 28.1, "worked.", 1.0, 1),
    ];
    let hits = run(&cues, &words);
    assert!(
        kinds(&hits).contains(&ListeningKind::MultiSentence),
        "{hits:?}"
    );
}

#[test]
fn d6_voiced_gap_needs_energy_and_no_words() {
    // 0–1 s has words; 1.2–1.8 s is voiced with no words; the rest is quiet.
    let mut db = vec![-60.0; 300];
    db[0..100].fill(-20.0);
    db[120..180].fill(-18.0);
    let words = vec![word(0.0, 1.0, "Morning", 0.9, 0)];
    let gaps = voiced_gaps(
        &words,
        Envelope {
            db: &db,
            offset_s: 0.0,
        },
        &ListeningLimits::default(),
    );
    assert_eq!(gaps.len(), 1, "{gaps:?}");
    assert!((gaps[0].start - 1.2).abs() < 0.02 && (gaps[0].end - 1.8).abs() < 0.02);
}

#[test]
fn d4n_near_names_mid_sentence_are_suspect() {
    let lexicon = vec![
        "Juno".to_string(),
        "Lucienne".to_string(),
        "Odin".to_string(),
    ];
    let cues = vec![
        Cue::new(0.0, 1.0, "Hello, Jono."),
        Cue::new(1.0, 2.0, "Look at Odin's boat."),
        Cue::new(2.0, 3.0, "Odan, come here. Thank you, Lucianna."),
        Cue::new(3.0, 4.0, "We met Bertram."),
    ];
    let hits = name_suspects(&cues, &lexicon);
    let lines: Vec<Option<usize>> = hits.iter().map(|hit| hit.line).collect();
    // Jono→Juno (1 letter); Odin's is in the lexicon; sentence-initial Odan is
    // skipped; Lucianna→Lucienne differs by 2 (allowed for long names); Bertram
    // is not near any name.
    assert_eq!(lines, vec![Some(1), Some(3)]);
    assert!(hits[1].evidence.contains("Lucienne"));

    // After an honorific the name is still mid-sentence; ALL-CAPS cards are ignored;
    // one report per word per line.
    let cues = vec![
        Cue::new(0.0, 1.0, "Leave it to me, Mr. Jono. Thanks, Jono."),
        Cue::new(1.0, 2.0, "THIS WINTER JUNO RETURNS"),
    ];
    let hits = name_suspects(&cues, &lexicon);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].line, Some(1));
}

#[test]
fn ids_and_labels_are_stable() {
    assert_eq!(ListeningKind::Uncovered.id(), "D1");
    assert_eq!(ListeningKind::MultiSentence.id(), "D5s");
    assert_eq!(ListeningKind::NameSuspect.id(), "D4n");
    assert_eq!(ListeningKind::VoicedGap.label(), "voiced gap");
}

#[test]
fn synthetic_fixture_scene() {
    let srt = include_str!("fixtures/scene.srt");
    let words: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/scene_words.json")).unwrap();
    let words: Vec<HeardWord> = words["segments"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .flat_map(|(segment, seg)| {
            seg["words"].as_array().unwrap().iter().map(move |w| {
                let mut word: HeardWord = serde_json::from_value(w.clone()).unwrap();
                word.segment = segment;
                word
            })
        })
        .collect();
    let cues = subtitle_qa::parse_srt(srt).unwrap();
    let hits = run(&cues, &words);
    let got: Vec<(&str, Option<usize>)> = hits.iter().map(|h| (h.kind.id(), h.line)).collect();
    assert_eq!(
        got,
        vec![
            ("D2", Some(2)),
            ("D1", None),
            ("D3", Some(3)),
            ("D4", Some(4)),
        ],
        "{hits:#?}"
    );
}
