# subtitle-qa

Listening QA for subtitles. `subtitle-qa` cross-checks subtitle cues against ASR
word timestamps and a vocal-stem loudness envelope, prints a per-line report of
likely problems, and can recover lines that whole-file Whisper decoding skipped by
re-decoding short windows around them.

It answers the reviewer's question "which lines should I go back and listen to?"
It does not rewrite text and it does not decide for you.

## The problem

- **Whisper long-form decoding skips short lines.** Decoding a whole film in 30 s
  windows regularly drops short utterances sitting between longer sentences
  (`No!`, `Run!`, a shouted name). The vocal stem is clearly loud there, but the
  transcript has no words.
- **Auto captions and ASR drafts mis-hear.** Homophones (`and` / `end`), dropped
  leading words, and invented names that are one letter away from the real
  character name.
- **Timing and segmentation drift.** ASR word timestamps often start early (a
  breath or music hit), one sentence ends up split across two cues, or one cue
  carries two sentences with a long pause between them.

## Detectors

Every finding has a stable id, the 1-based cue line (when there is one), a time
span, and a human-readable evidence string.

| id  | name                | fires when                                                                                           |
|-----|---------------------|------------------------------------------------------------------------------------------------------|
| D1  | missed line         | a run of confident transcript words (with at least one content word) is not covered by any cue        |
| D2  | possible mishearing | the transcript under a cue is confident but its tokens disagree with the cue text, or a confident content word is missing from the cue |
| D3  | no transcript       | a dialogue cue has no transcript words at all: either a hallucinated cue or a line the ASR skipped   |
| D4  | low confidence      | a word under the cue has very low probability (a stricter bar applies to capitalised, name-like words) |
| D4n | name suspect        | a mid-sentence capitalised word is 1 letter (≤ 6 letters) or 2 letters (≥ 7) away from a name in your lexicon |
| D5  | suggest merge       | two adjacent cues are one transcript sentence (same ASR segment, no sentence end) or two tiny touching cues |
| D5s | suggest split       | inside one cue, a sentence-ending word is followed by a pause of ≥ 0.4 s                              |
| D6  | voiced gap          | the vocal envelope is active for ≥ 0.3 s, the transcript has no words, and no cue covers it           |

All thresholds live in `ListeningLimits` (serde-serialisable) so you can re-tune
them against your own material.

Besides detection, the library has:

- `snap_asr_cues_to_voice_envelope`: move early ASR cue starts forward to the
  measured vocal onset (rejecting short transients, handling breathy fade-ins) and
  trim trailing silence.
- `recover_gap_cues`: D6 gaps → short-window re-decode through any
  `WindowTranscriber` → new cues inserted between neighbours, flagged in
  `review_issue` for a human to confirm. Existing cues are never moved.
- `complement_cues`: fill dialogue that a partial track (e.g. OCR of burned-in
  captions) is missing, from D1 runs.
- `flag_transcript_mismatches`, `flag_ocr_disagreements`, `low_confidence_spans`:
  annotate cues for review without touching their text.
- A 10 ms RMS dB envelope and a minimal 16-bit PCM WAV reader.

## Layout

| path                          | what                                                                    |
|-------------------------------|-------------------------------------------------------------------------|
| `crates/subtitle-qa`          | the library. Pure Rust, `serde` only, no inference                        |
| `crates/subtitle-qa-cli`      | the `subtitle-qa` binary. `whisper` / `metal` features add `recover`      |
| `vendor/whisper-candle-core`  | vendored pure-Rust Whisper (MIT), used only by the `whisper` feature     |

## Usage

### Inputs

1. Subtitles as SRT.
2. A transcript with word timestamps and probabilities, for example from
   openai-whisper (`--word_timestamps True --output_format json`) or any tool that
   writes `{"segments":[{"words":[{"word","start","end","probability"}]}]}`. A flat
   array of word objects also works.
3. Optional: the separated vocal stem (any source-separation model) as a 16-bit PCM
   WAV, or a JSON array of dB values per 10 ms frame. With a raw mix instead of a
   vocal stem, music and effects will make D3/D6 noisier.

### CLI

```sh
cargo install --path crates/subtitle-qa-cli

subtitle-qa check --srt examples/scene.srt --words examples/scene_words.json
```

```text
L2       3.00-5.00     D2   possible mishearing  cue "Pack the lamps and the rope." vs transcript "Pack the lamps, not the rope." (cue lacks "not", similarity 0.83, mean probability 0.97)
  -     6.10-6.90     D1   missed line          transcript has "Keep moving." but no cue covers it
L3       8.00-9.20     D3   no transcript        no transcript words under "Did you hear that?": either a hallucinated cue or a line the ASR skipped; listen again
L4      10.00-12.00    D4   low confidence       "Ask Brannagh where she went." has low-confidence words: Branna(0.22)
4 finding(s) in 4 cues
```

Other commands:

```sh
# also run D6 (voiced gaps) and D4n (names); --json for machine-readable output
subtitle-qa check --srt cues.srt --words words.json --wav vocals.wav --lexicon names.txt --json

# snap cue starts/ends to the vocal envelope
subtitle-qa snap --srt cues.srt --wav vocals.wav -o snapped.srt

# dump the 10 ms dB envelope as JSON
subtitle-qa envelope --wav vocals.wav > env.json

# recover skipped lines with the bundled Whisper (16 kHz mono vocal stem)
cargo install --path crates/subtitle-qa-cli --features whisper   # or --features metal on Apple silicon
subtitle-qa recover --srt cues.srt --words words.json --wav vocals16k.wav --model base.en -o recovered.srt
```

`check` exits with 0 when there are no findings, 1 when there are, and 2 on errors.

### Library

```rust
use subtitle_qa::{Envelope, ListeningLimits, detect, parse_srt, voiced_gaps};

let cues = parse_srt(&std::fs::read_to_string("cues.srt")?)?;
let words = /* Vec<HeardWord> from your ASR */;
let env_db: Vec<f64> = /* 10 ms dB frames from t = 0 */;
let env = Envelope { db: &env_db, offset_s: 0.0 };

let limits = ListeningLimits::default();
let mut hits = detect(&cues, &words, Some(env), &limits);
hits.extend(voiced_gaps(&words, env, &limits));
for hit in hits {
    println!("{} {:?} {:.2}-{:.2} {}", hit.kind.id(), hit.line, hit.start, hit.end, hit.evidence);
}
```

To plug in your own ASR for gap recovery, implement `WindowTranscriber` (one
method: transcribe a short `f32` window and return words relative to the window
start) and call `recover_gap_cues`.

## Method, briefly

Transcript words are assigned to the cue that contains their midpoint (or the
nearest cue within 0.2 s). Text comparison is a token-level longest common
subsequence after lower-casing and stripping punctuation, with a small filler list
(`uh`, `the`, `you`, …) excluded from "content word" checks. The envelope is RMS
over 10 ms frames, floored at -55 dBFS. Onset snapping looks for a sustained
+8 dB rise relative to the preceding 250 ms median, with a slower level-crossing
fallback. Re-decoding takes the gap ± 1.5 s, keeps words whose midpoint lies in the
gap with probability ≥ 0.35, and fits the new cue between its neighbours.

The default thresholds were tuned on English film and trailer dialogue reviewed by
hand. No benchmark numbers are published here; treat the defaults as a starting
point and measure on your own material.

## Limitations

- **Findings are prompts to listen, not verdicts.** Each detector has false
  positives: D3 fires on real lines the ASR skipped as well as on hallucinated cues;
  D2 fires when the subtitle intentionally condenses speech.
- **English-oriented.** Tokenisation, the filler list, capitalisation-based name
  heuristics and sentence-end punctuation assume Latin-script languages, and the
  defaults were tuned on English. CJK text is not tokenised meaningfully.
- **Garbage in, garbage out.** Results depend on the ASR's word timestamps and
  probabilities. Whisper word timing is approximate; the envelope only helps when it
  comes from a reasonably clean vocal stem.
- **Very short utterances can slip through D6.** Stretches with less than about
  0.3 s of voiced energy (a single short shout such as `Duck!`) fall below the
  default `gap_min_s` and are not reported or re-decoded. Lower it in
  `ListeningLimits` if you need them, at the cost of more noise hits.
- **No decoding of compressed audio.** The WAV reader takes 16-bit PCM only; convert
  with e.g. `ffmpeg -i in.mkv -ac 1 -ar 16000 -c:a pcm_s16le vocals16k.wav`.
- **`recover` downloads model weights** from the Hugging Face Hub on first use and is
  slow on CPU. `metal` is macOS-only and is not part of the default build or CI.

## 中文简介

`subtitle-qa` 是字幕「听写自查」工具：拿字幕 cue 对照 ASR 的词级时间戳与概率、以及人声分离后的响度包络，逐行报出可能的问题，提示人工去重听。

- 全片 Whisper 长音频解码经常跳过两句之间的短句（`No!`、`Run!`）。D6 找出「人声有能量、转写无词」的空洞，`recover` 对空洞前后各 1.5 秒的短窗重解码，把找回的词插成新 cue，并在 `review_issue` 里标成待核。已有 cue 不移动、不覆盖。
- 自动字幕和 ASR 初稿会误听。D2 报转写与字幕不符，D4 报低置信词，D4n 报与专名词表只差一两个字母的大写词。
- 断句问题：D5 建议合并被拆开的同一句话，D5s 建议拆开一条里的两句。
- `snap` 把偏早的 ASR 起点对齐到人声起音，并裁掉句尾静音。

核心库只依赖 `serde`，不跑推理；Whisper 短窗重解码在 CLI 的 `whisper` feature 后面（`metal` 仅限 macOS）。检测结果只是重听提示，不是结论；默认阈值面向英文对白。

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. This applies to the code written for this project
(`crates/`, `examples/`, and the repository tooling).

**Third-party code is not relicensed.** `vendor/whisper-candle-core` is a copy of
third-party code under its own MIT license; its copyright belongs to its original
authors, not to magsubs contributors. Parts of it derived from
[openai/whisper](https://github.com/openai/whisper) (MIT) or
[candle](https://github.com/huggingface/candle) (Apache-2.0 / MIT) keep those
original licenses. See [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) and
[vendor/README.md](vendor/README.md).

Unless you explicitly state otherwise, any contribution intentionally submitted for
inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual
licensed as above, without any additional terms or conditions.
