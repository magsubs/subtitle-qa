//! 10 ms RMS dB envelope of a (vocal-stem) signal, plus a minimal WAV reader.
//!
//! Run a source separator first (any vocal/accompaniment model) so music and
//! effects do not register as speech; the detectors work on whatever signal you
//! feed them, but a raw mix makes D3/D6 much noisier.

/// Sample rate expected by [`read_wav_mono_i16`] callers that feed Whisper.
pub const ENVELOPE_SAMPLE_RATE: usize = 16_000;
/// Frame step in milliseconds.
pub const ENVELOPE_FRAME_MS: usize = 10;
/// Silence floor in dBFS. Keeps every value finite and lifts near-inaudible
/// separation residue (≈ -90 dB) out of the range where a +8 dB onset rule fires.
pub const ENVELOPE_FLOOR_DB: f64 = -55.0;
const ENVELOPE_FLOOR_RMS: f64 = 1.778_279_410_038_923e-3;

/// 10 ms RMS dBFS envelope from signed 16-bit mono PCM.
#[must_use]
pub fn rms_envelope_db_from_pcm_i16(samples: &[i16], sample_rate: usize) -> Vec<f64> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let frame_samples = (sample_rate * ENVELOPE_FRAME_MS / 1000).max(1);
    let mut envelope = Vec::with_capacity(samples.len().div_ceil(frame_samples));
    for chunk in samples.chunks(frame_samples) {
        let sum_sq: f64 = chunk
            .iter()
            .map(|&sample| {
                let normalized = f64::from(sample) / 32_768.0;
                normalized * normalized
            })
            .sum();
        let rms = (sum_sq / chunk.len() as f64).sqrt().max(ENVELOPE_FLOOR_RMS);
        envelope.push(20.0 * rms.log10());
    }
    envelope
}

/// Decoded PCM WAV: mono 16-bit samples and their rate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonoPcm {
    pub samples: Vec<i16>,
    pub sample_rate: usize,
}

impl MonoPcm {
    /// Samples as `f32` in `[-1, 1)` (the format Whisper implementations take).
    #[must_use]
    pub fn to_f32(&self) -> Vec<f32> {
        self.samples
            .iter()
            .map(|&s| f32::from(s) / 32_768.0)
            .collect()
    }
}

/// Parses an uncompressed 16-bit PCM WAV. Multi-channel input is down-mixed by
/// averaging. Returns `None` for anything else (convert with e.g.
/// `ffmpeg -i in -ac 1 -ar 16000 -c:a pcm_s16le out.wav`).
#[must_use]
pub fn read_wav_mono_i16(bytes: &[u8]) -> Option<MonoPcm> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut offset = 12usize;
    let mut format: Option<(u16, u32)> = None;
    let mut data: Option<&[u8]> = None;
    while offset + 8 <= bytes.len() {
        let id = &bytes[offset..offset + 4];
        let size = u32::from_le_bytes(bytes[offset + 4..offset + 8].try_into().ok()?) as usize;
        let start = offset + 8;
        let end = start.checked_add(size)?.min(bytes.len());
        let payload = &bytes[start..end];
        if id == b"fmt " && payload.len() >= 16 {
            let audio_format = u16::from_le_bytes([payload[0], payload[1]]);
            let channels = u16::from_le_bytes([payload[2], payload[3]]);
            let rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bits = u16::from_le_bytes([payload[14], payload[15]]);
            // 0xFFFE = WAVE_FORMAT_EXTENSIBLE; accept it when the sample size is 16-bit.
            if (audio_format == 1 || audio_format == 0xFFFE) && bits == 16 && channels > 0 {
                format = Some((channels, rate));
            }
        } else if id == b"data" {
            data = Some(payload);
        }
        // RIFF chunks are padded to even sizes.
        offset = start.checked_add(size)? + (size & 1);
    }
    let (channels, rate) = format?;
    let data = data?;
    let channels = usize::from(channels);
    let interleaved: Vec<i16> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect();
    let samples = if channels == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(channels)
            .map(|frame| {
                let sum: i32 = frame.iter().map(|&s| i32::from(s)).sum();
                (sum / channels as i32) as i16
            })
            .collect()
    };
    Some(MonoPcm {
        samples,
        sample_rate: rate as usize,
    })
}

/// Serialises mono 16-bit samples as a WAV byte buffer (handy for tests and for
/// handing short windows to external ASR tools).
#[must_use]
pub fn write_wav_mono_i16(samples: &[i16], sample_rate: usize) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(sample_rate as u32).to_le_bytes());
    out.extend_from_slice(&(sample_rate as u32 * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_floors_and_tone_is_loud() {
        let mut samples = vec![0i16; 1600];
        // 50 ms of a loud square wave.
        for (i, s) in samples.iter_mut().enumerate().skip(800).take(800) {
            *s = if i % 20 < 10 { 16_000 } else { -16_000 };
        }
        let env = rms_envelope_db_from_pcm_i16(&samples, 16_000);
        assert_eq!(env.len(), 10);
        assert!((env[0] - ENVELOPE_FLOOR_DB).abs() < 1e-6);
        assert!(env[9] > -7.0, "{}", env[9]);
    }

    #[test]
    fn wav_round_trip_and_stereo_downmix() {
        let samples = [0i16, 1000, -1000, 32_000];
        let wav = write_wav_mono_i16(&samples, 16_000);
        let pcm = read_wav_mono_i16(&wav).unwrap();
        assert_eq!(pcm.samples, samples);
        assert_eq!(pcm.sample_rate, 16_000);

        let mut stereo = write_wav_mono_i16(&[100, 300, -50, -150], 8_000);
        stereo[22] = 2; // channels
        let pcm = read_wav_mono_i16(&stereo).unwrap();
        assert_eq!(pcm.samples, vec![200, -100]);
        assert!(read_wav_mono_i16(b"not a wav file at all, definitely not RIFF data").is_none());
    }
}
