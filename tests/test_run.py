import json
import shutil
from pathlib import Path

import pytest
from conftest import words

from transcribe import RunError, fluid, gigaam, media
from transcribe import run as run_module
from transcribe.fluid import Diarization
from transcribe.run import ARTIFACT_NAMES, Options, run
from transcribe.vocab import Vocab
from transcribe.voices import Segment

OPTIONS = Options("auto", "ru", srt=False, vocab=Vocab({}, {}), voices={})


@pytest.fixture
def engines(monkeypatch, write_wav):
    """Recognized words and the diarizer's outcome, without the real models."""
    sound = write_wav("sound.wav")
    state = type("Engines", (), {"words": words((0.0, 1.0, "hello")), "diar": Diarization([], {})})

    def diarize(wav, speakers, voices):
        if isinstance(state.diar, Exception):
            raise state.diar
        return state.diar

    monkeypatch.setattr(media, "run_cmd", lambda cmd: shutil.copy(sound, cmd[-1]))
    monkeypatch.setattr(fluid, "diarize", diarize)
    monkeypatch.setattr(gigaam, "transcribe", lambda wav, lang: (state.words, lang))
    return state


@pytest.fixture
def call(tmp_path):
    source = tmp_path / "call.m4a"
    source.write_bytes(b"audio")
    return str(source)


def _load(folder, name="manifest.json"):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_diarization_failure_keeps_the_transcript(engines, call, tmp_path):
    engines.diar = RunError("CoreML\n boom")
    files, summary = run(call, tmp_path / "out", tmp_path, OPTIONS)
    assert "**[00:00]** hello" in files[0].read_text()
    assert _load(tmp_path / "out")["diarization_error"] == "CoreML boom"
    assert summary == "✓ 1 спикер(ов) · 00:01 · ru\n  ⚠ diarization failed: CoreML boom"
    _, summary = run(call, tmp_path / "off", tmp_path, OPTIONS._replace(speakers="off"))
    assert "boom" not in summary


def test_recognition_errors_are_run_errors(engines, call, tmp_path, monkeypatch):
    def broken(wav, lang):
        raise ValueError("Metal OOM")

    engines.words = []
    with pytest.raises(RunError, match="пустой результат"):
        run(call, tmp_path / "out", tmp_path, OPTIONS)
    monkeypatch.setattr(gigaam, "transcribe", broken)
    with pytest.raises(RunError, match="Metal OOM"):
        run(call, tmp_path / "out", tmp_path, OPTIONS)


def test_finished_files(engines, call, tmp_path):
    engines.words = words((0.0, 0.2, "джи"), (0.2, 0.4, "брейн,"), (3725.0, 3725.9, "да"))
    spans = (0.0, 1.0, "S1"), (0.1, 0.4, "Аня"), (3725.0, 3726.0, "Аня")
    vectors = {"S1": (1.0, 0.0), "Аня": (0.0, 0.123456)}
    engines.diar = Diarization([Segment(*span) for span in spans], vectors)
    opts = OPTIONS._replace(srt=True, vocab=Vocab({("джи", "брейн"): "GBrain"}, {}))
    run(call, tmp_path / "out", tmp_path, opts)
    manifest, data = _load(tmp_path / "out"), _load(tmp_path / "out", "transcript.json")
    info = {
        "source": "call.m4a",
        "source_path": str(Path(call).resolve()),
        "duration": 1.0,
        "speakers": 2,
        "language": "ru",
        "engine": "gigaam-mlx-multilingual_v2 + fluidaudio-offline",
        "generated": manifest["generated"],
    }
    said = words((0.0, 0.4, "GBrain,"), (3725.0, 3725.9, "да"))
    turns = [{"speaker": who, **word} for who, word in zip(("S1", "Аня"), said, strict=True)]
    turns[0]["overlap"] = ["Аня"]
    assert data == info | {"turns": turns, "words": said}
    embeddings = {"S1": [1.0, 0.0], "Аня": [0.0, 0.12346]}
    assert manifest == info | {"diarization_error": None, "speaker_embeddings": embeddings}
    text = (tmp_path / "out/transcript.md").read_text()
    assert text.startswith('---\nsource: "call.m4a"\nduration: 00:01\nspeakers: 2\n')
    assert text.endswith("---\n\n**[00:00 · S1 (+Аня)]** GBrain,\n\n**[1:02:05 · Аня]** да\n")
    assert (tmp_path / "out/transcript.srt").read_text() == (
        "1\n00:00:00,000 --> 00:00:00,400\nS1: GBrain,\n\n"
        "2\n01:02:05,000 --> 01:02:05,900\nАня: да\n"
    )


@pytest.mark.parametrize("artifact", ARTIFACT_NAMES)
def test_existing_transcript_is_never_replaced(engines, call, tmp_path, monkeypatch, artifact):
    out = tmp_path / "out"

    def appears_meanwhile(wav, lang):
        (out / artifact).write_text("other run")
        return engines.words, lang

    monkeypatch.setattr(gigaam, "transcribe", appears_meanwhile)
    for _ in range(2):  # the second time it is there from the start
        with pytest.raises(RunError, match="уже есть"):
            run(call, out, tmp_path, OPTIONS)
    assert [(path.name, path.read_text()) for path in out.iterdir()] == [(artifact, "other run")]


def test_new_folder_is_named_after_the_source(engines, tmp_path):
    source = tmp_path / 'Созвон: "итоги" #1.mp4'
    source.touch()
    files = [run(str(source), None, tmp_path, OPTIONS)[0][0] for _ in range(2)]
    name = 'Созвон - "итоги" #1'
    assert [path.parent.name for path in files] == [name, f"{name} (2)"]
    line = files[0].read_text().splitlines()[1]
    assert json.loads(line.removeprefix("source: ")) == source.name
    assert run_module._new_folder(tmp_path, "///").name == "transcript"


def test_link_is_the_source(engines, tmp_path, monkeypatch, write_wav):
    monkeypatch.setattr(media, "_download", lambda url, workdir: write_wav("Title.webm"))
    run("https://youtu.be/id", tmp_path / "out", tmp_path, OPTIONS)
    manifest = _load(tmp_path / "out")
    assert (manifest["source"], manifest["source_path"]) == ("https://youtu.be/id", None)


def test_steps_are_shown_only_in_a_terminal(engines, call, tmp_path, monkeypatch, capsys):
    run(call, None, tmp_path, OPTIONS)
    assert capsys.readouterr().err == ""
    monkeypatch.setattr("sys.stderr.isatty", lambda: True)
    engines.words = []
    with pytest.raises(RunError):
        run(call, None, tmp_path, OPTIONS)
    steps = capsys.readouterr().err.split("\r\033[K")
    assert steps == ["", "Готовлю звук…", "Распознаю речь…", ""]
