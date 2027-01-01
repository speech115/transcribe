import json
import os
from pathlib import Path

import pytest

from transcribe import RunError, fluid, gigaam, media
from transcribe import run as run_module
from transcribe.artifacts import ARTIFACT_NAMES, OutDir, publish
from transcribe.fluid import parse_speakers
from transcribe.run import OutRoot, RunOptions, run
from transcribe.vocab import VocabEntry
from transcribe.voices import Voice


def _words(*items):
    return tuple({"start": start, "end": end, "text": text} for start, end, text in items)


def _segment(speaker, start=0.0, end=1.0, embedding=()):
    return {
        "speakerId": speaker,
        "startTimeSeconds": start,
        "endTimeSeconds": end,
        "embedding": list(embedding),
    }


class Engines:
    """Recognized words by track name and the diarizer's reply, without the real models."""

    def __init__(self):
        self.words = {"audio_16k": _words((0.0, 1.0, "hello"))}
        self.segments = [_segment("a")]
        self.diarizer_args = []


@pytest.fixture
def engines(monkeypatch, write_wav):
    state = Engines()
    reply = media.Path(os.environ["TRANSCRIBE_VOICES"]).with_name("reply.json")
    sound = write_wav("sound.wav")

    def fake_ffmpeg(cmd):
        cmd[-1].write_bytes(sound.read_bytes())

    real_spawn = media.spawn

    def fake_spawn(cmd):
        state.diarizer_args = [str(part) for part in cmd[2:-1]]
        if state.segments is None:
            return real_spawn(["sh", "-c", "echo 'CoreML boom' >&2; exit 1"])
        reply.write_text(json.dumps({"segments": state.segments}))
        return real_spawn(["cp", reply, cmd[-1]])

    monkeypatch.setattr(media, "run_cmd", fake_ffmpeg)
    monkeypatch.setattr(fluid, "spawn", fake_spawn)
    monkeypatch.setattr(gigaam, "transcribe", lambda wav, lang: state.words[wav.stem])
    return state


@pytest.fixture
def call(tmp_path):
    source = tmp_path / "call.m4a"
    source.write_bytes(b"audio")
    return str(source)


def _load(folder, name="manifest.json"):
    return json.loads((folder / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(("value", "flags"), [("auto", []), ("3", ["--num-speakers", "3"])])
def test_speaker_count_reaches_the_diarizer(engines, call, tmp_path, value, flags):
    run(call, OutDir(tmp_path / "out"), RunOptions(lang="ru", speakers=parse_speakers(value)))
    after_units = engines.diarizer_args.index("ane") + 1
    assert engines.diarizer_args[after_units:-1] == flags


@pytest.mark.parametrize("value", ["autp", "0", "-1", "²", "2.5", "", "1" * 5000, "2-4", "2+"])
def test_invalid_speakers(value):
    with pytest.raises(RunError, match="--speakers"):
        parse_speakers(value)


@pytest.mark.parametrize(("heard", "lang"), [("en", "en"), ("mixed", "ru")])
def test_language_is_probed_when_not_given(engines, call, tmp_path, monkeypatch, heard, lang):
    monkeypatch.setattr(gigaam, "probe_language", lambda wav: heard)
    result = run(call, OutDir(tmp_path / "out"), RunOptions())
    assert result.transcript.language == lang


def test_diarization_failure_keeps_the_transcript(engines, call, tmp_path):
    engines.segments = None
    result = run(call, OutDir(tmp_path / "out"), RunOptions(lang="ru"))
    assert (
        "hello" in result.files[0].read_text()
        and "CoreML boom" in result.transcript.diarization.error
    )
    info = _load(tmp_path / "out")["diarization"]
    assert (info["requested"], info["status"]) == (True, "failed")
    assert info["fallback"] == "single-speaker" and "CoreML boom" in info["error"]


def test_empty_recognition_is_an_error(engines, call, tmp_path):
    engines.words["audio_16k"] = ()
    with pytest.raises(RunError, match="пустой результат"):
        run(call, OutDir(tmp_path / "out"), RunOptions(lang="ru"))


@pytest.mark.parametrize("raw", ["{}", '{"segments": [{"startTimeSeconds": null}]}', "[]", "{"])
def test_malformed_diarizer_reply_is_a_run_error(tmp_path, raw):
    (tmp_path / "reply.json").write_text(raw)
    with pytest.raises(RunError, match="segments"):
        fluid._parse_diarization(tmp_path / "reply.json", merge=True)


def test_vocabulary_and_saved_voices_are_applied(engines, call, tmp_path):
    engines.words["audio_16k"] = _words((0.0, 0.2, "джи"), (0.2, 0.4, "брейн,"), (0.5, 0.9, "да"))
    engines.segments = [_segment("x", embedding=[0.99, 0.05])]
    opts = RunOptions(
        lang="ru",
        vocab=(VocabEntry("GBrain", ("джи брейн",)),),
        voices={"Серёжа": Voice((1.0, 0.0), 1)},
    )
    run(call, OutDir(tmp_path / "out"), opts)
    manifest = _load(tmp_path / "out")
    assert manifest["vocab_terms"] == 1 and list(manifest["speaker_embeddings"]) == ["Серёжа"]
    data = _load(tmp_path / "out", "transcript.json")
    assert [w["text"] for w in data["words"]] == ["GBrain,", "да"]


def test_new_folder_is_named_after_the_source(engines, tmp_path):
    source = tmp_path / "A: C.m4a"
    source.touch()
    opts = RunOptions(lang="ru", speakers="off")
    names = [run(str(source), OutRoot(tmp_path), opts).files[0].parent.name for _ in range(2)]
    assert names == ["A - C", "A - C (2)"]
    assert run_module._resolve(OutRoot(tmp_path), "///").path.name == "transcript"


@pytest.mark.parametrize("artifact", ARTIFACT_NAMES)
def test_existing_artifact_is_replaced_only_on_request(engines, call, tmp_path, artifact):
    out, opts = tmp_path / "out", RunOptions(lang="ru", speakers="off")
    out.mkdir()
    (out / artifact).write_text("old")
    with pytest.raises(RunError, match="output already exists; use --overwrite"):
        run(call, OutDir(out), opts)
    assert (out / artifact).read_text() == "old"
    result = run(call, OutDir(out, overwrite=True), opts)
    assert set(out.iterdir()) == set(result.files)


def test_source_is_never_overwritten(tmp_path):
    source = tmp_path / "transcript.md"
    source.write_bytes(b"synthetic media")
    with pytest.raises(RunError, match="overwrite the source"):
        run(str(source), OutDir(tmp_path, overwrite=True), RunOptions())
    assert source.read_bytes() == b"synthetic media"


def test_source_name_is_quoted_in_frontmatter(engines, tmp_path):
    source = tmp_path / 'Созвон: "итоги" #1.mp4'
    source.touch()
    result = run(str(source), OutDir(tmp_path / "out"), RunOptions(lang="ru", speakers="off"))
    line = result.files[0].read_text().splitlines()[1]
    assert json.loads(line.removeprefix("source: ")) == source.name


def test_publishing_leaves_everything_else_in_the_folder_alone(monkeypatch, tmp_path):
    parent = tmp_path / "ro-parent"
    out = parent / "out"
    out.mkdir(parents=True)
    for name in ("transcript.md", "manifest.json", "transcript.srt"):
        (out / name).write_text("old")
    (out / "notes").mkdir()
    (out / "notes/transcript.md").write_text("unrelated")
    os.mkfifo(out / "pipe")
    original = tmp_path / "orig.txt"
    original.write_text("original")
    (out / "link").symlink_to(original)
    inodes = out.stat().st_ino, (out / "pipe").stat().st_ino
    monkeypatch.chdir(out)
    parent.chmod(0o555)
    try:
        publish(OutDir(out, overwrite=True), {"transcript.md": "new", "manifest.json": "{}"})
        assert (out / "transcript.md").read_text() == "new"
        assert not (out / "transcript.srt").exists()
        assert (out / "notes/transcript.md").read_text() == "unrelated"
        assert (out / "link").is_symlink() and original.read_text() == "original"
        assert Path.cwd() == out
        assert inodes == (out.stat().st_ino, (out / "pipe").stat().st_ino)
        assert not list(out.glob(".transcribe-*"))
    finally:
        parent.chmod(0o755)
