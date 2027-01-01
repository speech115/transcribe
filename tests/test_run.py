import json
from pathlib import Path

import pytest
from conftest import words

from transcribe import RunError, fluid, gigaam, media
from transcribe import run as run_module
from transcribe.artifacts import ARTIFACT_NAMES, OutDir, Transcript, publish
from transcribe.fluid import parse_speakers
from transcribe.run import OutRoot, RunOptions, run
from transcribe.vocab import VocabEntry
from transcribe.voices import Voice


def _segment(speaker, start=0.0, end=1.0, embedding=()):
    return {
        "speakerId": speaker,
        "startTimeSeconds": start,
        "endTimeSeconds": end,
        "qualityScore": 1.0,
        "embedding": list(embedding),
    }


class Engines:
    """Recognized words by track name and the diarizer's reply, without the real models."""

    def __init__(self):
        self.words = {"audio_16k": words((0.0, 1.0, "hello"))}
        self.segments = [_segment("a")]
        self.diarizer_args = []


@pytest.fixture
def engines(monkeypatch, tmp_path, write_wav):
    state = Engines()
    reply = tmp_path / "engine-reply.json"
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


@pytest.mark.parametrize(
    ("value", "flags", "speakers"), [("auto", [], 1), ("2", ["--num-speakers", "2"], 2)]
)
def test_same_voice_is_one_speaker_unless_their_number_is_given(
    engines, call, tmp_path, value, flags, speakers
):
    engines.segments = [_segment("a", 0, 1, [1.0, 0.0]), _segment("b", 1, 2, [1.0, 0.1])]
    opts = RunOptions(lang="ru", speakers=parse_speakers(value))
    assert run(call, OutDir(tmp_path / "out"), opts).transcript.speakers == speakers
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
    assert "hello" in result.files[0].read_text()
    info = _load(tmp_path / "out")["diarization"]
    assert "CoreML boom" in info.pop("error")
    assert info == {"requested": True, "status": "failed", "fallback": "single-speaker"}


def test_empty_recognition_is_an_error(engines, call, tmp_path):
    engines.words["audio_16k"] = ()
    with pytest.raises(RunError, match="пустой результат"):
        run(call, OutDir(tmp_path / "out"), RunOptions(lang="ru"))


@pytest.mark.parametrize("segments", ["junk", [{"startTimeSeconds": None}], [_segment("a", 2, 1)]])
def test_malformed_diarizer_reply_is_reported(engines, call, tmp_path, segments):
    engines.segments = segments
    result = run(call, OutDir(tmp_path / "out"), RunOptions(lang="ru"))
    assert "некорректные segments" in result.transcript.diarization.error


def test_vocabulary_and_saved_voices_are_applied(engines, call, tmp_path):
    engines.words["audio_16k"] = words((0.0, 0.2, "джи"), (0.2, 0.4, "брейн,"), (0.5, 0.9, "да"))
    engines.segments = [_segment("x", embedding=[0.99, 0.05])]
    opts = RunOptions(
        lang="ru",
        vocab=(VocabEntry("GBrain", ("джи брейн",)),),
        voices={"Серёжа": Voice((1.0, 0.0), 1)},
    )
    run(call, OutDir(tmp_path / "out"), opts)
    manifest, data = _load(tmp_path / "out"), _load(tmp_path / "out", "transcript.json")
    meta = {
        "source": "call.m4a",
        "source_path": str(Path(call).resolve()),
        "duration": 1.0,
        "speakers": 1,
        "language": "ru",
        "engine": "gigaam-mlx-multilingual_v2",
        "generated": manifest["generated"],
        "subtitle_formats": [],
    }
    assert data == meta | {
        "turns": [{"speaker": "Серёжа", "start": 0.0, "end": 0.9, "text": "GBrain, да"}],
        "words": list(words((0.0, 0.4, "GBrain,"), (0.5, 0.9, "да"))),
    }
    assert manifest == meta | {
        "words": 2,
        "turns": 1,
        "diarization": {"requested": True, "status": "success", "fallback": None, "error": None},
        "speaker_embeddings": {"Серёжа": [0.99873, 0.05044]},
        "vocab_terms": 1,
    }


def test_new_folder_and_frontmatter_are_named_after_the_source(engines, tmp_path):
    source = tmp_path / 'Созвон: "итоги" #1.mp4'
    source.touch()
    opts = RunOptions(lang="ru", speakers="off")
    files = [run(str(source), OutRoot(tmp_path), opts).files[0] for _ in range(2)]
    name = 'Созвон - "итоги" #1'
    assert [path.parent.name for path in files] == [name, f"{name} (2)"]
    line = files[0].read_text().splitlines()[1]
    assert json.loads(line.removeprefix("source: ")) == source.name
    assert run_module._resolve(OutRoot(tmp_path), "///").name == "transcript"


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


def test_output_that_is_a_file_is_refused_before_the_work(call):
    with pytest.raises(RunError, match="not a directory"):
        run(call, OutDir(Path(call)), RunOptions())


def test_files_that_appeared_during_the_run_are_kept(engines, call, tmp_path, monkeypatch):
    def transcribe(audio, opts):
        (tmp_path / "transcript.md").write_text("other run")
        return Transcript(words((0.0, 1.0, "да")), "ru", None)

    monkeypatch.setattr(run_module, "_transcribe", transcribe)
    with pytest.raises(RunError, match="already exists"):
        run(call, OutDir(tmp_path), RunOptions())
    assert (tmp_path / "transcript.md").read_text() == "other run"


def test_source_is_never_overwritten(tmp_path):
    source = tmp_path / "transcript.md"
    source.write_bytes(b"synthetic media")
    with pytest.raises(RunError, match="overwrite the source"):
        run(str(source), OutDir(tmp_path, overwrite=True), RunOptions())
    assert source.read_bytes() == b"synthetic media"


def test_publishing_leaves_everything_else_in_the_folder_alone(tmp_path):
    out, original = tmp_path / "out", tmp_path / "original.txt"
    (out / "notes").mkdir(parents=True)
    (out / "notes/transcript.md").write_text("unrelated")
    (out / "transcript.srt").write_text("old")
    original.write_text("original")
    (out / "transcript.md").symlink_to(original)
    publish(out, {"transcript.md": "new", "manifest.json": "{}"})
    assert (out / "transcript.md").read_text() == "new" and original.read_text() == "original"
    assert (out / "notes/transcript.md").read_text() == "unrelated"
    assert {path.name for path in out.iterdir()} == {"transcript.md", "manifest.json", "notes"}
