# Third-party notices

The magsubs-authored code in this repository (`crates/`, `examples/`, CI and
repository tooling) is licensed under MIT OR Apache-2.0. The third-party code
listed below is **not** covered by that grant: it remains under its own license,
and its copyright belongs to its original authors, not to magsubs contributors.

## vendor/whisper-candle-core

- Origin: [`whisper-candle-core` 0.1.2](https://crates.io/crates/whisper-candle-core),
  <https://github.com/security-union/whisper-candle>
- License: MIT (see `vendor/whisper-candle-core/LICENSE-MIT`)
- Copyright: the whisper-candle authors
- Local changes: one fix in `src/timing.rs::dtw()`, described in
  `vendor/whisper-candle-core/VENDOR-NOTES.md`. The fix is distributed under the
  same MIT license as the file it modifies.

Material inside it that derives from other projects keeps those projects'
original licenses (per the upstream README):

- `src/nn.rs` derives from
  [candle-transformers](https://github.com/huggingface/candle):
  Apache-2.0 / MIT, copyright the candle authors.
- Tokenizer vocabularies and mel filterbanks under `assets/`, and the model
  architecture and decoding logic it ports, come from
  [openai/whisper](https://github.com/openai/whisper): MIT, copyright OpenAI.

It is compiled only when the `whisper` (or `metal`) feature of
`subtitle-qa-cli` is enabled. The default build does not include it.

Whisper model weights are not part of this repository. `subtitle-qa recover`
downloads them from the Hugging Face Hub at run time under their own licenses.
