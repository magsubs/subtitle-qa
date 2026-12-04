//! `subtitle-qa` command-line tool.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde::Deserialize;
use subtitle_qa::{
    Cue, Envelope, HeardWord, ListeningHit, ListeningLimits, detect, name_suspects, parse_srt,
    read_wav_mono_i16, rms_envelope_db_from_pcm_i16, snap_asr_cues_to_voice_envelope, voiced_gaps,
    write_srt,
};

#[cfg(feature = "whisper")]
mod whisper;

const USAGE: &str = "\
subtitle-qa: listening QA for subtitles

USAGE:
  subtitle-qa check   --srt <cues.srt> --words <words.json>
                      [--envelope <env.json> | --wav <vocals.wav>]
                      [--lexicon <names.txt>] [--json]
  subtitle-qa snap    --srt <cues.srt> (--envelope <env.json> | --wav <vocals.wav>)
                      [--duration <seconds>] [-o <out.srt>]
  subtitle-qa envelope --wav <vocals.wav>
  subtitle-qa recover --srt <cues.srt> --words <words.json> --wav <vocals.wav>
                      [--model <tiny.en|base.en|small.en|...>] [--language <en>]
                      [--device <cpu|metal|cuda>] [-o <out.srt>]   (needs --features whisper)

INPUTS:
  words.json   Whisper-style JSON ({\"segments\":[{\"words\":[...]}]}) or a flat array of
               {\"start\",\"end\",\"word\",\"probability\"} objects.
  env.json     JSON array of dB values, one per 10 ms frame, starting at t = 0.
  vocals.wav   16-bit PCM WAV, ideally the separated vocal stem (16 kHz mono for recover).
  names.txt    One known name per line (enables D4n name-suspect checks).
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::from(2)
        }
    }
}

struct Flags {
    values: BTreeMap<String, String>,
    switches: Vec<String>,
}

impl Flags {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut values = BTreeMap::new();
        let mut switches = Vec::new();
        let mut iter = args.iter();
        while let Some(arg) = iter.next() {
            match arg.as_str() {
                "--json" | "-h" | "--help" => switches.push(arg.clone()),
                flag if flag.starts_with('-') => {
                    let value = iter.next().ok_or_else(|| format!("{flag} needs a value"))?;
                    values.insert(flag.trim_start_matches('-').to_string(), value.clone());
                }
                other => return Err(format!("unexpected argument `{other}`")),
            }
        }
        Ok(Self { values, switches })
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    fn path(&self, name: &str) -> Option<PathBuf> {
        self.get(name).map(PathBuf::from)
    }

    fn require(&self, name: &str) -> Result<PathBuf, String> {
        self.path(name)
            .ok_or_else(|| format!("--{name} is required"))
    }

    fn has(&self, name: &str) -> bool {
        self.switches.iter().any(|s| s == name)
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let Some((command, rest)) = args.split_first() else {
        print!("{USAGE}");
        return Ok(ExitCode::from(2));
    };
    let flags = Flags::parse(rest)?;
    if flags.has("-h") || flags.has("--help") || command == "help" || command == "--help" {
        print!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    match command.as_str() {
        "check" => check(&flags),
        "snap" => snap(&flags),
        "envelope" => {
            let env = envelope_from_wav(&flags.require("wav")?)?;
            println!(
                "{}",
                serde_json::to_string(&env).map_err(|e| e.to_string())?
            );
            Ok(ExitCode::SUCCESS)
        }
        "recover" => recover(&flags),
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn load_cues(path: &Path) -> Result<Vec<Cue>, String> {
    parse_srt(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WordsFile {
    Flat(Vec<HeardWord>),
    Segmented { segments: Vec<SegmentWords> },
    Words { words: Vec<HeardWord> },
}

#[derive(Deserialize)]
struct SegmentWords {
    #[serde(default)]
    words: Vec<HeardWord>,
}

fn load_words(path: &Path) -> Result<Vec<HeardWord>, String> {
    let parsed: WordsFile = serde_json::from_str(&read(path)?)
        .map_err(|e| format!("{}: not a recognised words file ({e})", path.display()))?;
    let mut words = match parsed {
        WordsFile::Flat(words) | WordsFile::Words { words } => words,
        WordsFile::Segmented { segments } => segments
            .into_iter()
            .enumerate()
            .flat_map(|(index, segment)| {
                segment.words.into_iter().map(move |mut word| {
                    word.segment = index;
                    word
                })
            })
            .collect(),
    };
    for word in &mut words {
        word.text = word.text.trim().to_string();
    }
    words.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(words)
}

fn envelope_from_wav(path: &Path) -> Result<Vec<f64>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pcm = read_wav_mono_i16(&bytes)
        .ok_or_else(|| format!("{}: expected a 16-bit PCM WAV", path.display()))?;
    Ok(rms_envelope_db_from_pcm_i16(&pcm.samples, pcm.sample_rate))
}

fn load_envelope(flags: &Flags) -> Result<Option<Vec<f64>>, String> {
    if let Some(path) = flags.path("envelope") {
        let values: Vec<f64> = serde_json::from_str(&read(&path)?).map_err(|e| {
            format!(
                "{}: expected a JSON array of dB values ({e})",
                path.display()
            )
        })?;
        return Ok(Some(values));
    }
    flags.path("wav").map(|p| envelope_from_wav(&p)).transpose()
}

fn check(flags: &Flags) -> Result<ExitCode, String> {
    let cues = load_cues(&flags.require("srt")?)?;
    let words = load_words(&flags.require("words")?)?;
    let envelope = load_envelope(flags)?;
    let limits = ListeningLimits::default();
    let env = envelope.as_deref().map(|db| Envelope { db, offset_s: 0.0 });
    let mut hits = detect(&cues, &words, env, &limits);
    if let Some(env) = env {
        let covered_by_cue = |hit: &ListeningHit| {
            cues.iter().any(|cue| {
                (hit.end.min(cue.end) - hit.start.max(cue.start)).max(0.0)
                    >= 0.5 * (hit.end - hit.start)
            })
        };
        hits.extend(
            voiced_gaps(&words, env, &limits)
                .into_iter()
                .filter(|hit| !covered_by_cue(hit)),
        );
    }
    if let Some(path) = flags.path("lexicon") {
        let lexicon: Vec<String> = read(&path)?
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .map(str::to_string)
            .collect();
        hits.extend(name_suspects(&cues, &lexicon));
    }
    hits.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.line.cmp(&b.line)));

    if flags.has("--json") {
        println!(
            "{}",
            serde_json::to_string_pretty(&hits).map_err(|e| e.to_string())?
        );
    } else if hits.is_empty() {
        println!("no findings ({} cues, {} words)", cues.len(), words.len());
    } else {
        for hit in &hits {
            let line = hit
                .line
                .map_or_else(|| "  -".to_string(), |n| format!("L{n:<3}"));
            println!(
                "{line} {:>8.2}-{:<8.2} {:<4} {:<20} {}",
                hit.start,
                hit.end,
                hit.kind.id(),
                hit.kind.label(),
                hit.evidence
            );
        }
        println!("{} finding(s) in {} cues", hits.len(), cues.len());
    }
    Ok(if hits.is_empty() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    })
}

fn write_out(flags: &Flags, cues: &[Cue]) -> Result<(), String> {
    let srt = write_srt(cues);
    match flags.path("o").or_else(|| flags.path("out")) {
        Some(path) => std::fs::write(&path, srt).map_err(|e| format!("{}: {e}", path.display())),
        None => {
            print!("{srt}");
            Ok(())
        }
    }
}

fn snap(flags: &Flags) -> Result<ExitCode, String> {
    let mut cues = load_cues(&flags.require("srt")?)?;
    let envelope = load_envelope(flags)?.ok_or("--envelope or --wav is required")?;
    let duration = flags
        .get("duration")
        .map(|d| d.parse::<f64>().map_err(|e| format!("--duration: {e}")))
        .transpose()?;
    let (onset, offset) = snap_asr_cues_to_voice_envelope(&mut cues, &envelope, duration);
    eprintln!(
        "moved {} start(s), trimmed {} end(s)",
        onset.len(),
        offset.len()
    );
    write_out(flags, &cues)?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(feature = "whisper")]
fn recover(flags: &Flags) -> Result<ExitCode, String> {
    let cues = load_cues(&flags.require("srt")?)?;
    let words = load_words(&flags.require("words")?)?;
    let wav = flags.require("wav")?;
    let bytes = std::fs::read(&wav).map_err(|e| format!("{}: {e}", wav.display()))?;
    let pcm = read_wav_mono_i16(&bytes)
        .ok_or_else(|| format!("{}: expected a 16-bit PCM WAV", wav.display()))?;
    if pcm.sample_rate != 16_000 {
        return Err(format!(
            "{}: recover needs 16 kHz audio (got {} Hz); resample first",
            wav.display(),
            pcm.sample_rate
        ));
    }
    let envelope = rms_envelope_db_from_pcm_i16(&pcm.samples, pcm.sample_rate);
    let duration = pcm.samples.len() as f64 / pcm.sample_rate as f64;
    let mut asr = whisper::WhisperWindow::load(
        flags.get("model").unwrap_or("base.en"),
        flags.get("device").unwrap_or("cpu"),
        flags.get("language").map(str::to_string),
    )?;
    let before = cues.len();
    let out = subtitle_qa::recover_gap_cues(
        cues,
        &words,
        &envelope,
        &pcm,
        &mut asr,
        Some(duration),
        |(start, end), error| eprintln!("warning: re-decode {start:.2}-{end:.2}s failed: {error}"),
    );
    for cue in out.iter().filter(|cue| cue.review_issue.is_some()) {
        eprintln!(
            "recovered {:.2}-{:.2}s \"{}\"",
            cue.start, cue.end, cue.text
        );
    }
    eprintln!("{} cue(s) recovered", out.len() - before);
    write_out(flags, &out)?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(not(feature = "whisper"))]
fn recover(_flags: &Flags) -> Result<ExitCode, String> {
    Err("`recover` needs Whisper: rebuild with `--features whisper` (or `metal` on macOS)".into())
}
