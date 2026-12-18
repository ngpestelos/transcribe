from pathlib import Path
import json
import subprocess
import threading

import pytest
from transcribe import pipeline

from transcribe.pipeline import (
    TranscribeError,
    outputs_exist,
    resolve_base,
    require_apple_silicon,
)


@pytest.mark.parametrize("prompt", [None, "", "Lecture: ergodicity economics."])
def test_prompt_enables_silence_filter_with_word_timing(tmp_path, monkeypatch, prompt):
    monkeypatch.setattr(pipeline, "resolve_mlx_whisper", lambda: ["mlx_whisper"])
    calls = []
    monkeypatch.setattr(pipeline.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    pipeline.run_mlx_whisper(
        tmp_path / "audio.m4a", out_dir=tmp_path, base="result",
        model=pipeline.DEFAULT_MODEL, language="en", initial_prompt=prompt,
    )
    cmd, = calls
    if prompt:
        assert cmd[cmd.index("--initial-prompt") + 1] == prompt
        assert cmd[cmd.index("--word-timestamps") + 1] == "True"
        assert cmd[cmd.index("--hallucination-silence-threshold") + 1] == "2"
    else:
        assert "--initial-prompt" not in cmd
        assert "--word-timestamps" not in cmd
        assert "--hallucination-silence-threshold" not in cmd


def test_resolve_base():
    assert resolve_base(Path("/tmp/Foo Bar.mp4"), None) == "Foo Bar"
    assert resolve_base(Path("/tmp/Foo Bar.mp4"), "custom") == "custom"


def test_outputs_exist(tmp_path: Path):
    base = "talk"
    assert not outputs_exist(tmp_path, base)
    (tmp_path / f"{base}.md").write_text("x")
    assert not outputs_exist(tmp_path, base)
    (tmp_path / f"{base}.srt").write_text("y")
    assert not outputs_exist(tmp_path, base)  # legacy existence is not completion


def test_require_apple_silicon_on_this_host():
    # CI on non-Mac should skip; this host is expected to be arm64 macOS.
    try:
        require_apple_silicon()
    except TranscribeError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setattr(pipeline, "require_apple_silicon", lambda: None)
    monkeypatch.setattr(pipeline, "require_bin", lambda name: name)
    monkeypatch.setattr(pipeline, "disk_gate", lambda **kwargs: 10)
    monkeypatch.setattr(pipeline, "probe_audio_duration", lambda audio: 612.661)
    monkeypatch.setattr(
        pipeline, "extract_audio", lambda source, target: target.write_bytes(b"normalized")
    )
    calls = []

    def run(audio, *, out_dir, base, **kwargs):
        calls.append((audio, out_dir, base))
        data = {"segments": [{"start": 0, "end": 1, "text": "hello"}]}
        contents = {
            "json": json.dumps(data),
            "txt": "hello\n",
            "srt": "1\n00:00:00,000 --> 00:00:01,000\nhello\n\n",
            "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\nhello\n\n",
            "tsv": "start\tend\ttext\n0\t1000\thello\n",
        }
        # Match the backend writer's suffix replacement behavior.
        for suffix, content in contents.items():
            (out_dir / base).with_suffix(f".{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    return run, calls


def source_file(tmp_path, name="talk.mp4"):
    source = tmp_path / name
    source.write_bytes(b"original recording")
    return source


def output_bytes(dest):
    return {p.name: p.read_bytes() for p in dest.iterdir() if p.is_file()}


@pytest.mark.parametrize("fails", [False, True])
def test_kept_audio_preserves_source(tmp_path, backend, monkeypatch, fails):
    source = source_file(tmp_path, "lecture.m4a")
    if fails:
        def fail(*args, **kwargs):
            raise TranscribeError("backend failed")
        monkeypatch.setattr(pipeline, "run_mlx_whisper", fail)
        with pytest.raises(TranscribeError):
            pipeline.transcribe_file(source, keep_audio=True, force=True)
        assert not (tmp_path / "lecture.audio.m4a").exists()
    else:
        pipeline.transcribe_file(source, keep_audio=True)
        assert (tmp_path / "lecture.audio.m4a").read_bytes() == b"normalized"
    assert source.read_bytes() == b"original recording"


@pytest.mark.parametrize("name", ["/tmp/escape", "../escape", "a/b", "a\\b", ".", "..", ""])
def test_invalid_name_rejected_before_writes(tmp_path, backend, name):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    with pytest.raises(TranscribeError, match="basename"):
        pipeline.transcribe_file(source, name=name, out_dir=dest)
    assert not dest.exists()


@pytest.mark.parametrize("name", [None, "Lecture 会议.02"])
def test_complete_dotted_unicode_names(tmp_path, backend, name):
    source = source_file(tmp_path, "Lecture 会议.01.mp4")
    result = pipeline.transcribe_file(source, name=name)
    base = name or source.stem
    for suffix in ("md", "srt", "vtt", "txt", "tsv", "json"):
        assert (tmp_path / f"{base}.{suffix}").is_file()
    assert result.base == base
    audio, staged, internal_base = backend[1][0]
    assert audio.parent == staged
    assert "." not in internal_base
    assert staged.parent == tmp_path


@pytest.mark.parametrize("force", [False, True])
def test_shared_output_stem_refuses_different_sources(tmp_path, backend, force):
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = source_file(first_dir)
    second = source_file(second_dir)
    dest = tmp_path / "out"
    pipeline.transcribe_file(first, out_dir=dest)
    before = output_bytes(dest)
    with pytest.raises(TranscribeError, match="different source"):
        pipeline.transcribe_file(second, out_dir=dest, force=force)
    assert output_bytes(dest) == before


@pytest.mark.parametrize("suffix", ["md", "srt", "vtt", "txt", "tsv", "json", "audio.m4a", "complete.json", "lock"])
def test_direct_source_alias_rejected(tmp_path, backend, suffix):
    source = source_file(tmp_path, f"talk.{suffix}")
    with pytest.raises(TranscribeError, match="source"):
        pipeline.transcribe_file(source, name="talk", keep_audio=True, force=True)
    assert source.read_bytes() == b"original recording"
    assert backend[1] == []


@pytest.mark.parametrize("suffix", ["md", "complete.json", "lock"])
@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_link_source_alias_rejected_before_sidecar_open(tmp_path, backend, suffix, link):
    source = source_file(tmp_path)
    alias = tmp_path / f"talk.{suffix}"
    if link == "symlink":
        alias.symlink_to(source)
    else:
        alias.hardlink_to(source)
    with pytest.raises(TranscribeError, match="source"):
        pipeline.transcribe_file(source, keep_audio=True, force=True)
    assert source.read_bytes() == b"original recording"
    assert backend[1] == []


def test_case_insensitive_source_alias_rejected(tmp_path, backend):
    source = source_file(tmp_path, "TALK.MD")
    with pytest.raises(TranscribeError, match="source"):
        pipeline.transcribe_file(source, name="talk", force=True)
    assert source.read_bytes() == b"original recording"


@pytest.mark.parametrize("suffix", ["srt", "vtt", "txt", "tsv", "json"])
def test_truncated_output_never_replaces_or_skips(tmp_path, backend, monkeypatch, suffix):
    source = source_file(tmp_path)
    segments = [{"start": i, "end": i + 1, "text": word} for i, word in enumerate(("one", "two"))]
    full = {
        "srt": "1\n00:00:00,000 --> 00:00:01,000\none\n\n2\n00:00:01,000 --> 00:00:02,000\ntwo\n\n",
        "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\none\n\n00:01.000 --> 00:02.000\ntwo\n\n",
        "txt": "one\ntwo\n",
        "tsv": "start\tend\ttext\n0\t1000\tone\n1000\t2000\ttwo\n",
        "json": json.dumps({"segments": segments}),
    }

    def run(audio, *, out_dir, base, **kwargs):
        for ext, text in full.items():
            (out_dir / f"{base}.{ext}").write_text(text)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    pipeline.transcribe_file(source)
    before = output_bytes(tmp_path)
    if suffix == "json":
        full[suffix] = json.dumps({"segments": segments[:1]})
    else:
        full[suffix] = full[suffix].split("one\n")[0] + "one\n"
    with pytest.raises(TranscribeError, match="Incomplete"):
        pipeline.transcribe_file(source, force=True)
    assert output_bytes(tmp_path) == before

    # Older versions could record matching hashes for an incomplete set.
    partial = tmp_path / f"talk.{suffix}"
    partial.write_text(full[suffix])
    marker = tmp_path / "talk.complete.json"
    record = json.loads(marker.read_text())
    record["artifacts"][suffix] = pipeline.file_digest(partial)
    marker.write_text(json.dumps(record))
    before = output_bytes(tmp_path)
    with pytest.raises(TranscribeError, match="--force"):
        pipeline.transcribe_file(source)
    assert output_bytes(tmp_path) == before


@pytest.mark.parametrize("reverse", [False, True])
def test_completion_cannot_replace_another_transcript(tmp_path, backend, reverse):
    sources = [source_file(tmp_path, name) for name in ("talk.mp4", "talk.complete.mp4")]
    first, second = reversed(sources) if reverse else sources
    pipeline.transcribe_file(first)
    assert pipeline.transcribe_file(first, force=True).base == first.stem
    before = output_bytes(tmp_path)
    with pytest.raises(TranscribeError, match="collision"):
        pipeline.transcribe_file(second, force=True)
    assert output_bytes(tmp_path) == before
    assert pipeline.transcribe_file(first).skipped


@pytest.mark.parametrize("suffix", ["srt", "vtt", "tsv"])
def test_partial_cue_text_fails_even_when_count_matches(tmp_path, backend, monkeypatch, suffix):
    source = source_file(tmp_path)

    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        path = out_dir / f"{base}.{suffix}"
        path.write_text(path.read_text().replace("hello", "hell"))

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    with pytest.raises(TranscribeError, match="Incomplete"):
        pipeline.transcribe_file(source)
    assert not (tmp_path / "talk.complete.json").exists()


@pytest.mark.parametrize("bad_output", [False, True])
def test_symlink_loop_does_not_abort_batch(tmp_path, backend, capsys, bad_output):
    from transcribe import cli

    bad = source_file(tmp_path, "loop.mp4") if bad_output else tmp_path / "loop.mp4"
    loop = tmp_path / "loop.md" if bad_output else bad
    loop.symlink_to(loop)
    good = source_file(tmp_path)
    assert cli.main([str(bad), str(good)]) == 1
    captured = capsys.readouterr()
    assert "loop.mp4" in captured.err and "Traceback" not in captured.err
    assert "done: talk.mp4" in captured.out
    assert outputs_exist(tmp_path, "talk")


def test_deeply_nested_completion_does_not_abort_batch(tmp_path, backend, capsys):
    from transcribe import cli

    bad = source_file(tmp_path, "bad.mp4")
    good = source_file(tmp_path)
    marker = tmp_path / "bad.complete.json"
    marker.write_text("[" * 2000)
    assert cli.main([str(bad), str(good)]) == 1
    captured = capsys.readouterr()
    assert "bad.mp4" in captured.err and "--force" in captured.err
    assert marker.read_text() == "[" * 2000
    assert "done: talk.mp4" in captured.out
    assert outputs_exist(tmp_path, "talk")


def test_failed_forced_rerun_preserves_completed_outputs(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    pipeline.transcribe_file(source, out_dir=dest)
    before = output_bytes(dest)
    def fail(audio, *, out_dir, base, **kwargs):
        (out_dir / f"{base}.srt").write_text("partial")
        raise TranscribeError("backend failed")
    monkeypatch.setattr(pipeline, "run_mlx_whisper", fail)
    with pytest.raises(TranscribeError):
        pipeline.transcribe_file(source, out_dir=dest, force=True)
    assert output_bytes(dest) == before
    assert pipeline.transcribe_file(source, out_dir=dest).skipped


@pytest.mark.parametrize("missing", ["json", "srt", "vtt", "txt", "tsv", "all"])
def test_missing_new_output_cannot_reuse_old_outputs(tmp_path, backend, monkeypatch, missing):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    pipeline.transcribe_file(source, out_dir=dest)
    before = output_bytes(dest)
    def incomplete(audio, *, out_dir, base, **kwargs):
        if missing != "all":
            backend[0](audio, out_dir=out_dir, base=base, **kwargs)
            (out_dir / base).with_suffix(f".{missing}").unlink()
    monkeypatch.setattr(pipeline, "run_mlx_whisper", incomplete)
    with pytest.raises(TranscribeError, match="missing"):
        pipeline.transcribe_file(source, out_dir=dest, force=True, model="new-model")
    assert output_bytes(dest) == before


def test_legacy_and_tampered_outputs_require_force(tmp_path, backend):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    dest.mkdir()
    (dest / "talk.md").write_text("legacy")
    (dest / "talk.srt").write_text("legacy")
    with pytest.raises(TranscribeError, match="--force"):
        pipeline.transcribe_file(source, out_dir=dest)
    pipeline.transcribe_file(source, out_dir=dest, force=True)
    assert outputs_exist(dest, "talk")
    assert pipeline.transcribe_file(source, out_dir=dest).skipped
    (dest / "talk.txt").write_text("changed")
    with pytest.raises(TranscribeError, match="--force"):
        pipeline.transcribe_file(source, out_dir=dest)


def test_changed_source_needs_a_fresh_forced_attempt(tmp_path, backend):
    source = source_file(tmp_path)
    pipeline.transcribe_file(source)
    source.write_bytes(b"revised recording")
    with pytest.raises(TranscribeError, match="--force"):
        pipeline.transcribe_file(source)
    pipeline.transcribe_file(source, force=True)
    assert pipeline.transcribe_file(source).skipped


def test_check_probes_failing_fallback(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(pipeline.sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(pipeline.shutil, "which", lambda name: None)
    attempted = []
    def fail(cmd, **kwargs):
        attempted.append(cmd)
        raise subprocess.CalledProcessError(1, cmd, stderr="No module named mlx_whisper")
    monkeypatch.setattr(pipeline.subprocess, "run", fail)
    with pytest.raises(TranscribeError, match="mlx_whisper"):
        pipeline.check_environment()
    assert attempted[0][0] == str(tmp_path / "python")
    assert attempted[0][-1] == "--help"


@pytest.mark.parametrize("fails", [False, True])
def test_check_probes_sibling(tmp_path, backend, monkeypatch, fails):
    monkeypatch.setattr(pipeline.sys, "executable", str(tmp_path / "python"))
    sibling = tmp_path / "mlx_whisper"
    sibling.write_text("script")
    attempted = []
    def run(cmd, **kwargs):
        attempted.append(cmd)
        assert kwargs["check"]
        if fails:
            raise OSError("cannot start")
        return subprocess.CompletedProcess(cmd, 0)
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    if fails:
        with pytest.raises(TranscribeError, match="mlx_whisper"):
            pipeline.check_environment()
    else:
        assert any("mlx_whisper" in line for line in pipeline.check_environment())
    assert attempted == [[str(sibling), "--help"]]


@pytest.mark.parametrize("interrupt", [False, True])
def test_publication_failure_restores_previous_set(tmp_path, backend, monkeypatch, interrupt):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    pipeline.transcribe_file(source, out_dir=dest, keep_audio=True)
    before = output_bytes(dest)
    original = Path.replace
    def replace(path, target):
        if Path(target) == dest / "talk.srt" and path.name == "result.srt":
            if interrupt:
                raise KeyboardInterrupt()
            raise PermissionError("publish denied")
        return original(path, target)
    monkeypatch.setattr(Path, "replace", replace)
    expected = KeyboardInterrupt if interrupt else TranscribeError
    with pytest.raises(expected):
        pipeline.transcribe_file(source, out_dir=dest, force=True, model="new-model")
    assert output_bytes(dest) == before
    assert pipeline.transcribe_file(source, out_dir=dest, keep_audio=True).skipped


def test_failed_rollback_retains_backups_and_invalidates_completion(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    pipeline.transcribe_file(source, out_dir=dest)
    before = output_bytes(dest)
    original_replace, original_copy = Path.replace, pipeline.shutil.copy2
    def replace(path, target):
        if Path(target) == dest / "talk.srt" and path.name == "result.srt":
            raise PermissionError("publish denied")
        return original_replace(path, target)
    def copy(source, target, **kwargs):
        if Path(source).parent.name.startswith(".transcribe-recovery-"):
            raise PermissionError("restore denied")
        return original_copy(source, target, **kwargs)
    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(pipeline.shutil, "copy2", copy)
    with pytest.raises(TranscribeError, match="recover") as exc:
        pipeline.transcribe_file(source, out_dir=dest, force=True, model="new-model")
    backups = list(dest.glob(".transcribe-recovery-*"))
    assert len(backups) == 1
    assert str(backups[0]) in str(exc.value)
    assert (backups[0] / "talk.md").read_bytes() == before["talk.md"]
    assert (backups[0] / "talk.complete.json").read_bytes() == before["talk.complete.json"]
    assert not (dest / "talk.complete.json").exists()
    with pytest.raises(TranscribeError, match="--force"):
        pipeline.transcribe_file(source, out_dir=dest)


def test_source_alias_created_during_inference_is_rejected(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)
    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (tmp_path / "talk.md").hardlink_to(source)
    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    with pytest.raises(TranscribeError, match="source"):
        pipeline.transcribe_file(source, force=True)
    assert source.read_bytes() == b"original recording"
    assert not (tmp_path / "talk.complete.json").exists()


@pytest.mark.parametrize("suffix,content", [
    ("srt", "not subtitles"), ("vtt", "not subtitles"),
    ("tsv", "wrong\theader\n"), ("txt", b"\xff"),
    ("srt", ""), ("vtt", "WEBVTT\n\n"), ("txt", ""),
    ("tsv", "start\tend\ttext\n"),
])
def test_invalid_backend_formats_fail_before_publication(tmp_path, backend, monkeypatch, suffix, content):
    source = source_file(tmp_path)
    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (out_dir / f"{base}.{suffix}").write_bytes(content if isinstance(content, bytes) else content.encode())
    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    with pytest.raises(TranscribeError):
        pipeline.transcribe_file(source)
    assert not (tmp_path / "talk.md").exists()


def test_word_timed_captions_omit_only_empty_segments(tmp_path):
    segments = [
        {"start": 0, "end": 0, "text": "", "words": []},
        {"start": 1, "end": 2, "text": " A --> B",
         "words": [{"start": 1, "end": 2, "word": " A --> B"}]},
    ]
    contents = {
        "json": json.dumps({"segments": segments}), "txt": "\nA --> B\n",
        "tsv": "start\tend\ttext\n0\t0\t\n1000\t2000\tA --> B\n",
        "srt": "1\n00:00:01,000 --> 00:00:02,000\nA --> B\n\n",
        "vtt": "WEBVTT\n\n00:01.000 --> 00:02.000\nA --> B\n\n",
    }
    for suffix, text in contents.items():
        (tmp_path / f"result.{suffix}").write_text(text)
    vtt = tmp_path / "result.vtt"
    with pytest.raises(TranscribeError, match="Incomplete VTT"):
        pipeline.validate_backend_outputs(tmp_path, None)
    assert vtt.read_text() == contents["vtt"]
    pipeline.validate_backend_outputs(tmp_path, 2.0)
    assert vtt.read_text().splitlines() == [
        "WEBVTT", "", "00:01.000 --> 00:02.000", "A --&gt; B",
    ]
    for suffix in ("srt", "json", "txt", "tsv"):
        assert (tmp_path / f"result.{suffix}").read_text() == contents[suffix]
    pipeline.validate_backend_outputs(tmp_path, None)

    segments[1]["words"] = []
    (tmp_path / "result.json").write_text(json.dumps({"segments": segments}))
    (tmp_path / "result.srt").write_text("")
    (tmp_path / "result.vtt").write_text("WEBVTT\n\n")
    with pytest.raises(TranscribeError, match="Incomplete SRT"):
        pipeline.validate_backend_outputs(tmp_path, 2.0)


def test_empty_text_segments_remain_valid_silence(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)
    def run(audio, *, out_dir, base, **kwargs):
        contents = {
            "json": json.dumps({"segments": [{"start": 0, "end": 1, "text": ""}]}),
            "srt": "1\n00:00:00,000 --> 00:00:01,000\n\n\n",
            "vtt": "WEBVTT\n\n00:00.000 --> 00:01.000\n\n\n",
            "txt": "\n", "tsv": "start\tend\ttext\n0\t1000\t\n",
        }
        for suffix, text in contents.items():
            (out_dir / f"{base}.{suffix}").write_text(text)
    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    assert not pipeline.transcribe_file(source).skipped


@pytest.mark.parametrize("collision", [False, True])
def test_overlapping_writers_serialize(tmp_path, backend, monkeypatch, collision):
    source = source_file(tmp_path)
    other = source_file(tmp_path, "talk.complete.mp4") if collision else source
    started, release = threading.Event(), threading.Event()
    results, errors = [], []
    def run(*args, **kwargs):
        started.set()
        assert release.wait(5)
        backend[0](*args, **kwargs)
    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    def transcribe(recording):
        try:
            results.append(pipeline.transcribe_file(recording))
        except BaseException as exc:
            errors.append(exc)
    first = threading.Thread(target=transcribe, args=(source,))
    second = threading.Thread(target=transcribe, args=(other,))
    first.start()
    try:
        assert started.wait(5)
        second.start()
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert len(backend[1]) == 1
    if collision:
        assert len(errors) == 1 and isinstance(errors[0], TranscribeError)
        assert "collision" in str(errors[0])
        assert outputs_exist(tmp_path, "talk")
    else:
        assert not errors
        assert sorted(result.skipped for result in results) == [False, True]


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("suffix,content", [
    ("srt", "1\n00:00:00,000 --> 00:00:01,000\n\n"),
    ("vtt", "WEBVTT\n\n00:00.000 --> 00:01.000\n\n"),
    ("tsv", "start\tend\ttext\n0\t1000\t \n"),
    ("srt", "1\n00:99:00,000 --> 00:99:01,000\nhello\n\n"),
    ("srt", "1\n00:00:99,000 --> 00:01:00,000\nhello\n\n"),
    ("srt", "1\n00:00:02,000 --> 00:00:01,000\nhello\n\n"),
    ("vtt", "WEBVTT\n\n99:00.000 --> 99:01.000\nhello\n\n"),
    ("vtt", "WEBVTT\n\n00:99.000 --> 01:00.000\nhello\n\n"),
    ("vtt", "WEBVTT\n\n00:02.000 --> 00:01.000\nhello\n\n"),
])
def test_caption_review_blockers_cannot_publish(tmp_path, backend, monkeypatch, suffix, content, prior):
    source = source_file(tmp_path)
    dest = tmp_path / "out"
    if prior:
        pipeline.transcribe_file(source, out_dir=dest)
        before = output_bytes(dest)

    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (out_dir / f"{base}.{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    with pytest.raises(TranscribeError):
        pipeline.transcribe_file(source, out_dir=dest, force=prior)
    if prior:
        assert output_bytes(dest) == before
        assert pipeline.transcribe_file(source, out_dir=dest).skipped
    else:
        for extension in (*pipeline.OUTPUT_SUFFIXES, "complete.json"):
            assert not (dest / f"talk.{extension}").exists()


def test_writer_multiline_quotes_blank_cues_long_hours_and_equal_times(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)
    monkeypatch.setattr(pipeline, "probe_audio_duration", lambda audio: 360001.0)
    text = '"Hello 世界"\nSecond line\n\nEnd'
    data = {"segments": [
        {"start": 0, "end": 0, "text": ""},
        {"start": 360001, "end": 360001, "text": text},
    ]}

    def run(audio, *, out_dir, base, **kwargs):
        contents = {
            "json": json.dumps(data), "txt": text + "\n",
            "srt": "1\n00:00:00,000 --> 00:00:00,000\n\n\n2\n100:00:01,000 --> 100:00:01,000\n" + text + "\n\n",
            "vtt": "WEBVTT\n\n00:00.000 --> 00:00.000\n\n\n100:00:01.000 --> 100:00:01.000\n" + text + "\n\n",
            "tsv": "start\tend\ttext\n0\t0\t\n360001000\t360001000\t" + text + "\n",
        }
        for suffix, content in contents.items():
            (out_dir / f"{base}.{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    assert not pipeline.transcribe_file(source).skipped
    assert text in (tmp_path / "talk.md").read_text()


def test_null_duration_uses_segment_fallback_in_pipeline(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)

    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        path = out_dir / f"{base}.json"
        data = json.loads(path.read_text())
        data["duration"] = None
        path.write_text(json.dumps(data))

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    assert not pipeline.transcribe_file(source).skipped
    assert "00:00:01" in (tmp_path / "talk.md").read_text()


@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("suffix,content,label", [
    ("json", json.dumps({"segments": [{"start": 611.740, "end": 643.000, "text": "Thank you."}]}), "JSON segment 0"),
    ("srt", "1\n00:10:11,740 --> 00:10:43,000\nThank you.\n\n", "SRT cue 1"),
    ("vtt", "WEBVTT\n\n10:11.740 --> 10:43.000\nThank you.\n\n", "VTT cue 1"),
    ("tsv", "start\tend\ttext\n611740\t643000\tThank you.\n", "TSV row 2"),
])
def test_overrun_never_publishes(tmp_path, backend, monkeypatch, capsys, prior, suffix, content, label):
    from transcribe import cli
    source = source_file(tmp_path)
    if prior:
        pipeline.transcribe_file(source, keep_audio=True)
    (tmp_path / "talk.lock").touch(exist_ok=True)
    before = output_bytes(tmp_path)

    def run(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (out_dir / f"{base}.{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    assert cli.main([str(source), *(["--force"] if prior else [])]) == 1
    captured = capsys.readouterr()
    assert "done:" not in captured.out
    for expected in (label, "643.000s", "612.661s", "0.100s"):
        assert expected in captured.err
    assert source.read_bytes() == b"original recording"
    assert output_bytes(tmp_path) == before


def test_non_final_or_post_duration_start_never_clamps(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)

    def run_non_final(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (out_dir / f"{base}.json").write_text(json.dumps({"segments": [
            {"start": 610.0, "end": 620.0, "text": "First."},
            {"start": 611.0, "end": 612.0, "text": "Second."},
        ]}))

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run_non_final)
    with pytest.raises(TranscribeError, match="JSON segment 0 endpoint 620.000s"):
        pipeline.transcribe_file(source)

    def run_late_start(audio, *, out_dir, base, **kwargs):
        backend[0](audio, out_dir=out_dir, base=base, **kwargs)
        (out_dir / f"{base}.json").write_text(json.dumps({"segments": [
            {"start": 613.0, "end": 620.0, "text": "Late."},
        ]}))

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run_late_start)
    with pytest.raises(TranscribeError, match="JSON segment 0 endpoint 620.000s"):
        pipeline.transcribe_file(source)


def test_tail_window_overshoot_clamped_all_formats(tmp_path, backend, monkeypatch):
    source = source_file(tmp_path)

    def run(audio, *, out_dir, base, **kwargs):
        for suffix, content in {
            "json": json.dumps({"segments": [{"start": 611.740, "end": 641.720, "text": "Thank you."}]}),
            "srt": "1\n00:10:11,740 --> 00:10:41,720\nThank you.\n\n",
            "vtt": "WEBVTT\n\n10:11.740 --> 10:41.720\nThank you.\n\n",
            "txt": "Thank you.\n",
            "tsv": "start\tend\ttext\n611740\t641720\tThank you.\n",
        }.items():
            (out_dir / f"{base}.{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    pipeline.transcribe_file(source)
    assert outputs_exist(tmp_path, "talk")
    assert json.loads((tmp_path / "talk.json").read_text())["segments"][0]["end"] == 612.661
    assert "00:10:11,740 --> 00:10:12,661" in (tmp_path / "talk.srt").read_text()
    assert "10:11.740 --> 10:12.661" in (tmp_path / "talk.vtt").read_text()
    assert "611740\t612661\tThank you." in (tmp_path / "talk.tsv").read_text()


@pytest.mark.parametrize(
    "endpoint,expected_end",
    [(611.040, 611.040), (612.661, 612.661), (612.761, 612.761), (612.762, 612.661), (642.761, 612.661), (642.762, None)],
)
def test_duration_boundary_all_formats(tmp_path, backend, monkeypatch, endpoint, expected_end):
    source = source_file(tmp_path)
    milliseconds = round(endpoint * 1000)
    minutes, remainder = divmod(milliseconds, 60000)
    seconds, millis = divmod(remainder, 1000)
    stamp = f"00:{minutes:02}:{seconds:02}.{millis:03}"

    def run(audio, *, out_dir, base, **kwargs):
        for suffix, content in {
            "json": json.dumps({"segments": [{"start": 611, "end": endpoint, "text": "Thank you."}]}),
            "srt": f"1\n00:10:11,000 --> {stamp.replace('.', ',')}\nThank you.\n\n",
            "vtt": f"WEBVTT\n\n00:10:11.000 --> {stamp}\nThank you.\n\n",
            "txt": "Thank you.\n", "tsv": f"start\tend\ttext\n611000\t{milliseconds}\tThank you.\n",
        }.items():
            (out_dir / f"{base}.{suffix}").write_text(content)

    monkeypatch.setattr(pipeline, "run_mlx_whisper", run)
    if expected_end is not None:
        pipeline.transcribe_file(source)
        assert outputs_exist(tmp_path, "talk")
        assert json.loads((tmp_path / "talk.json").read_text())["segments"][0]["end"] == expected_end
    else:
        with pytest.raises(TranscribeError, match="endpoint"):
            pipeline.transcribe_file(source)
        assert not (tmp_path / "talk.complete.json").exists()


@pytest.mark.parametrize("output", ["", "N/A", "nan", "inf", "0", "-1", "612.661\n"])
def test_probe_audio_duration(tmp_path, monkeypatch, output):
    monkeypatch.setattr(pipeline, "require_bin", lambda name: name)
    def run(cmd, **kwargs):
        assert cmd[-1] == str(tmp_path / "audio.m4a")
        assert cmd[cmd.index("-select_streams") + 1] == "a:0"
        return subprocess.CompletedProcess(cmd, 0, stdout=output)
    monkeypatch.setattr(pipeline.subprocess, "run", run)
    if output == "612.661\n":
        assert pipeline.probe_audio_duration(tmp_path / "audio.m4a") == 612.661
    else:
        with pytest.raises(TranscribeError, match="duration"):
            pipeline.probe_audio_duration(tmp_path / "audio.m4a")


@pytest.mark.parametrize("prior", [False, True])
def test_probe_failure_preserves_outputs_before_inference(tmp_path, backend, monkeypatch, prior):
    source = source_file(tmp_path)
    if prior:
        pipeline.transcribe_file(source, keep_audio=True)
    (tmp_path / "talk.lock").touch(exist_ok=True)
    before = output_bytes(tmp_path)
    calls_before = len(backend[1])
    # Restore the real probe despite the fake-backend fixture.
    monkeypatch.undo()
    monkeypatch.setattr(pipeline, "require_apple_silicon", lambda: None)
    monkeypatch.setattr(pipeline, "require_bin", lambda name: name)
    monkeypatch.setattr(pipeline, "disk_gate", lambda **kwargs: 10)
    monkeypatch.setattr(pipeline, "extract_audio", lambda source, target: target.write_bytes(b"audio"))
    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="invalid audio")
    monkeypatch.setattr(pipeline.subprocess, "run", fail)
    monkeypatch.setattr(pipeline, "run_mlx_whisper", backend[0])
    with pytest.raises(TranscribeError, match="duration"):
        pipeline.transcribe_file(source, force=prior)
    assert len(backend[1]) == calls_before
    assert output_bytes(tmp_path) == before
