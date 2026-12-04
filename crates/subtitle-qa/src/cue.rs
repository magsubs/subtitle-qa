//! Minimal subtitle cue model plus a small SRT reader/writer.

use serde::{Deserialize, Serialize};

/// What a cue carries. Only dialogue is checked against the transcript.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum CueKind {
    #[default]
    Dialogue,
    Lyric,
}

/// One subtitle cue, times in seconds of the source media.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    #[serde(alias = "from")]
    pub start: f64,
    #[serde(alias = "to")]
    pub end: f64,
    pub text: String,
    #[serde(default)]
    pub kind: CueKind,
    /// `♪`-style music markers are never "spoken" and are skipped by the detectors.
    #[serde(default)]
    pub music_marker: bool,
    /// Free-form reviewer note. Helpers in this crate append to it; they never edit `text`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub review_issue: Option<String>,
}

impl Cue {
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Self {
        let text = text.into();
        let music_marker = is_music_marker(&text);
        Self {
            start,
            end,
            text,
            kind: CueKind::Dialogue,
            music_marker,
            review_issue: None,
        }
    }
}

fn is_music_marker(text: &str) -> bool {
    let trimmed = text.trim();
    !trimmed.is_empty()
        && trimmed
            .chars()
            .all(|c| c == '♪' || c == '♫' || c.is_whitespace())
}

/// Rounds to 2 decimals through the decimal formatter (stable, half-to-even on the
/// exact binary value).
#[must_use]
pub fn round2(value: f64) -> f64 {
    format!("{value:.2}").parse().unwrap_or(value)
}

/// Error from [`parse_srt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SrtError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for SrtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SRT line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for SrtError {}

fn parse_timestamp(raw: &str) -> Option<f64> {
    let raw = raw.trim().replace('.', ",");
    let (hms, millis) = raw.split_once(',').unwrap_or((raw.as_str(), "0"));
    let parts: Vec<&str> = hms.split(':').collect();
    let [h, m, s] = parts.as_slice() else {
        return None;
    };
    let h: f64 = h.trim().parse().ok()?;
    let m: f64 = m.trim().parse().ok()?;
    let s: f64 = s.trim().parse().ok()?;
    let digits = millis.trim();
    let frac: f64 = format!("0.{digits}").parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + s + frac)
}

/// Parses SubRip text. Formatting tags such as `<i>` are stripped; multi-line cues are
/// joined with `\n`.
pub fn parse_srt(input: &str) -> Result<Vec<Cue>, SrtError> {
    let input = input.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut cues = Vec::new();
    let mut lines = input.lines().enumerate().peekable();
    while let Some((number, line)) = lines.next() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        // Optional numeric index line.
        let timing = if line.contains("-->") {
            (number, line.to_string())
        } else {
            match lines.next() {
                Some((n, next)) if next.contains("-->") => (n, next.trim().to_string()),
                _ => {
                    return Err(SrtError {
                        line: number + 1,
                        message: "expected a `start --> end` timing line".into(),
                    });
                }
            }
        };
        let (from, to) = timing.1.split_once("-->").ok_or(SrtError {
            line: timing.0 + 1,
            message: "missing `-->`".into(),
        })?;
        let to = to.split_whitespace().next().unwrap_or_default();
        let (Some(start), Some(end)) = (parse_timestamp(from), parse_timestamp(to)) else {
            return Err(SrtError {
                line: timing.0 + 1,
                message: format!("bad timestamp `{}`", timing.1),
            });
        };
        let mut text_lines = Vec::new();
        while let Some((_, next)) = lines.peek() {
            if next.trim().is_empty() {
                break;
            }
            text_lines.push(strip_tags(next.trim()));
            lines.next();
        }
        cues.push(Cue::new(round3(start), round3(end), text_lines.join("\n")));
    }
    Ok(cues)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn strip_tags(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut depth = 0usize;
    for ch in line.chars() {
        match ch {
            '<' | '{' => depth += 1,
            '>' | '}' if depth > 0 => depth -= 1,
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

fn format_timestamp(seconds: f64) -> String {
    let millis = (seconds.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        millis / 3_600_000,
        millis / 60_000 % 60,
        millis / 1000 % 60,
        millis % 1000
    )
}

/// Writes cues as SubRip. `review_issue` is not written.
#[must_use]
pub fn write_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (index, cue) in cues.iter().enumerate() {
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            index + 1,
            format_timestamp(cue.start),
            format_timestamp(cue.end),
            cue.text
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srt_round_trip() {
        let srt = "\u{feff}1\r\n00:00:01,500 --> 00:00:03,250\r\n<i>Hold the door.</i>\r\nPlease!\r\n\r\n2\n00:01:02,000 --> 00:01:04,000 X1:0\n♪ ♪\n";
        let cues = parse_srt(srt).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].text, "Hold the door.\nPlease!");
        assert!((cues[0].start - 1.5).abs() < 1e-9 && (cues[0].end - 3.25).abs() < 1e-9);
        assert!((cues[1].start - 62.0).abs() < 1e-9);
        assert!(cues[1].music_marker);
        let again = parse_srt(&write_srt(&cues)).unwrap();
        assert_eq!(again, cues);
    }

    #[test]
    fn bad_timing_is_an_error() {
        assert!(parse_srt("1\nnot a timing\nhello\n").is_err());
    }

    #[test]
    fn rounds_to_two_decimals() {
        assert_eq!(round2(1.005), 1.0);
        assert_eq!(round2(2.675), 2.67);
    }
}
