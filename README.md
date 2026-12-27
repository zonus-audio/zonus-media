# zonus-media

Media for Zonus.

| crate | licence | what |
|---|---|---|
| `zonus-wav` | MIT OR Apache-2.0 | WAV, BWF and RF64 read and write, streaming-friendly; devices may use it (impulse responses) |
| `zonus-media` | GPL-3.0-only | decoding (symphonia), peaks, resampling (rubato), time-stretch (Rubber Band, GPL), tempo detection |

**Licence:** per crate, see the table. `deny-permissive.toml` checks that `zonus-wav` stays free of copyleft.

**Part of:** [Zonus](https://github.com/zonus-audio/zonus), a digital audio workstation.

Rubber Band is reached through its C API with our own bindgen binding, never from a crate that would pull it into a permissive crate. Its source (4.0.0, GPL-2.0-or-later) is vendored in `third_party/rubberband-4.0.0/` and compiled by `crates/zonus-media/build.rs` from its single-file build; see `VENDORED.md` there.

## Working here

```bash
cargo test
cargo deny check licenses bans sources
```

- Everything in the repository is English: code, comments, commit messages, documentation.
- Commit subjects follow `type(scope): sentence` with types `feat|fix|refactor|docs|chore`.
- Source files stay under 1000 lines (600 is the target); split a type across modules along a
  named seam rather than letting a file grow.
- Code contributions are not accepted yet; see [CONTRIBUTING.md](CONTRIBUTING.md).
