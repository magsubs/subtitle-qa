//! [`WindowTranscriber`] backed by the vendored pure-Rust Whisper (candle).

use subtitle_qa::{HeardWord, WindowTranscriber};

pub struct WhisperWindow {
    model: whisper_core::WhisperModel,
    language: Option<String>,
}

impl WhisperWindow {
    /// Loads (downloading from the Hugging Face Hub on first use) a Whisper model.
    pub fn load(model: &str, device: &str, language: Option<String>) -> Result<Self, String> {
        let device = whisper_core::device(device).map_err(|e| e.to_string())?;
        let model = whisper_core::load_model(model, &device).map_err(|e| e.to_string())?;
        Ok(Self { model, language })
    }
}

impl WindowTranscriber for WhisperWindow {
    type Error = String;

    fn transcribe_window(
        &mut self,
        samples: &[f32],
        sample_rate: usize,
    ) -> Result<Vec<HeardWord>, String> {
        if sample_rate != 16_000 {
            return Err(format!("Whisper needs 16 kHz audio, got {sample_rate} Hz"));
        }
        let options = whisper_core::TranscribeOptions {
            // Greedy only: temperature fallback sampling is not reproducible.
            temperatures: vec![0.0],
            condition_on_previous_text: false,
            word_timestamps: true,
            verbose: Some(false),
            decode_options: whisper_core::DecodingOptions {
                language: self.language.clone(),
                ..Default::default()
            },
            ..Default::default()
        };
        let result = whisper_core::transcribe(&mut self.model, samples, &options)
            .map_err(|e| e.to_string())?;
        Ok(result
            .segments
            .into_iter()
            .enumerate()
            .flat_map(|(segment, seg)| {
                seg.words
                    .unwrap_or_default()
                    .into_iter()
                    .map(move |w| HeardWord {
                        start: w.start,
                        end: w.end,
                        text: w.word.trim().to_string(),
                        probability: w.probability,
                        segment,
                    })
            })
            .collect())
    }
}
