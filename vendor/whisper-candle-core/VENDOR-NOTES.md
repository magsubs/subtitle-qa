# Vendored `whisper-candle-core 0.1.2`

Copy of `whisper-candle-core 0.1.2` (crates.io, MIT,
https://github.com/security-union/whisper-candle) with one local fix.
Used only by the optional `whisper` feature of `subtitle-qa-cli`.

## Why

`src/timing.rs::dtw()` underflows `usize` during backtrace whenever the path
reaches `i == 0`:

```rust
while i > 0 || j > 0 {
    text_indices.push(i - 1); // i - 1 panics when i == 0
    time_indices.push(j - 1);
```

Reproduced on a real 30 s audio clip:

```text
thread 'main' panicked at whisper-candle-core-0.1.2/src/timing.rs:76:27:
attempt to subtract with overflow
```

Upstream `main` (2026-11-24) still has the same code.

## Fix

Push a `(text, time)` pair only when both indices are positive. This matches
the intent documented in `find_alignment`: `jump_times[k]` is the first frame
where the path enters text row `k`; an edge row with no text token has no pair.

## Scope

Only `src/timing.rs::dtw()` differs from the published 0.1.2 crate.
Drop this copy once upstream ships an equivalent fix.
