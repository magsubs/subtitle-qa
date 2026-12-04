# Third-party notices

## vendor/whisper-candle-core

A copy of [`whisper-candle-core` 0.1.2](https://crates.io/crates/whisper-candle-core)
(<https://github.com/security-union/whisper-candle>), licensed under the MIT
License (see `vendor/whisper-candle-core/LICENSE-MIT`). It carries one local fix
described in `vendor/whisper-candle-core/VENDOR-NOTES.md`.

Per its README: `src/nn.rs` derives from
[candle-transformers](https://github.com/huggingface/candle) (Apache-2.0 / MIT);
the tokenizer vocabularies and mel filterbanks under `assets/` come from
[openai/whisper](https://github.com/openai/whisper) (MIT).

It is compiled only when the `whisper` (or `metal`) feature of
`subtitle-qa-cli` is enabled. The default build does not include it.
