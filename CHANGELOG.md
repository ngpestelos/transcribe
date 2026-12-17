# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Reduce repeated prompt words during opening silence by enabling Whisper's silence filter for nonempty `--prompt` values (#20).
- Reject incomplete transcripts before publishing or skipping, even when an older completion record matches the files (#9).
- Prevent `--force` and concurrent runs from replacing another recording's transcript with a completion record or vice versa (#10).
- Report symlink loops per recording and continue with the remaining files in the batch (#12).

## [0.1.6] - 20261218

### Changed

- Clamp final-segment 30-second Whisper window overshoots (when `start <= duration + 0.1s` and `end <= duration + 30.1s`) to the normalized audio duration across JSON, SRT, VTT, TSV, and Markdown; keep rejecting non-final, late-start, and >30.1 s overruns (#21).

## [0.1.5] - 20261205

### Fixed

- Reject generated timestamps beyond normalized audio duration plus a documented 100 ms allowance before publishing outputs or completion (#16).

## [0.1.4] - 20261011

### Changed

- Skip only unchanged completed sets that match the source. Legacy and incomplete outputs require `--force`.
- Retain normalized audio at `<base>.audio.m4a`; preserve original recordings.

### Fixed

- Reject source/output aliases and path components in names. Refuse a basename whose completion record names another source (#8, #10).
- Preserve dotted output basenames through fixed backend staging names (#10).
- Validate fresh outputs before publication. Restore previous outputs on detected publication errors; retain recovery backups if restoration fails (#9).
- Probe the resolved backend with `--help` during `--check` (#11).
- Report malformed transcripts and filesystem failures per source while continuing batches (#12).
- Build package metadata from the CLI's version declaration (#13).

## [0.1.3] — 2026-08-12

### Added

- GitHub Actions CI: unit tests on Python 3.11–3.13 (without installing mlx/torch), package build, `ci-success` gate.
- Dependabot for `pip` and `github-actions` (weekly), with squash auto-merge after CI green.
- `mlx-smoke` CI job (macOS arm64): installs and imports `mlx-whisper` for real on every PR/push, gating `ci-success`. Closes the gap where CI never installed the repo's only dependency (#6).

### Changed

- Dependabot auto-merge no longer applies to `mlx-whisper` bumps — they always need a human look now, since it's the one dependency executing untrusted native/model-loading code (#6).

## [0.1.2] — 2026-08-11

### Fixed

- Find `mlx_whisper` beside the venv `python` without `Path.resolve()` on `sys.executable` (uv/venv pythons symlink into Homebrew/system; resolve jumped out of the tool env). Prefer the real sibling console script over the `-c` fallback.

## [0.1.1] — 2026-08-11

### Fixed

- Resolve `mlx_whisper` from the same environment as the `transcribe` binary (sibling of `sys.executable`). `uv tool install` only links `transcribe` onto `PATH`, so the previous PATH/`python -m` fallback failed on a clean tool install.

## [0.1.0] — 2026-08-11

### Added

- Initial public release of the `transcribe` CLI for Apple Silicon.
- Pipeline: disk gate → ffmpeg mono 16 kHz AAC extract → mlx-whisper → custom `[HH:MM:SS]` markdown, plus mlx SRT/VTT/JSON/TXT/TSV outputs.
- Default model: `mlx-community/whisper-large-v3-turbo`.
- Idempotent skip when both `.md` and `.srt` already exist for the basename (`--force` to rebuild).
- `transcribe --check` environment probe (arch, ffmpeg/ffprobe, disk, mlx_whisper).
- Optional `--prompt` (`initial_prompt`), `--model`, `--language`, `--out`, `--name`, `--keep-audio`, `--min-free-gb`.
- Multi-file invocation: `transcribe a.mp4 b.mp4`.
- Install via `uv tool install` / editable install; console script entry point `transcribe`.

[Unreleased]: https://github.com/ngpestelos/transcribe/compare/v0.1.6...HEAD
[0.1.6]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.6
[0.1.5]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.5
[0.1.4]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.4
[0.1.3]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.3
[0.1.2]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.2
[0.1.1]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.1
[0.1.0]: https://github.com/ngpestelos/transcribe/releases/tag/v0.1.0
