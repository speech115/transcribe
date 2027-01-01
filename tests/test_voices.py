import json
from types import SimpleNamespace

import pytest

from transcribe import RunError, fluid
from transcribe.fluid import diarize, enroll_voice, scan_voices
from transcribe.voices import Voice, add_voice, load_voices, match_speakers


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """FluidAudio and ffmpeg: `reply` is what the diarizer writes, or the error it fails with."""
    state = type("Engine", (), {"reply": {"segments": []}, "flags": []})

    def run_cmd(cmd):
        if isinstance(state.reply, Exception):
            raise state.reply
        state.flags = cmd[cmd.index("ane") + 1 : -2]
        cmd[-1].write_text(json.dumps(state.reply))

    monkeypatch.setattr(fluid, "run_cmd", run_cmd)
    monkeypatch.setattr(fluid, "prepare", lambda *_: SimpleNamespace(audio="a.wav"))
    return state


def _found(*items):
    keys = "startTimeSeconds", "endTimeSeconds", "speakerId", "embedding"
    return {"segments": [dict(zip(keys, item, strict=True)) for item in items]}


@pytest.mark.parametrize(
    ("embeddings", "count", "speakers"),
    [
        ({"b": (1, 0), "a": (0.9, 0.1)}, "2", ["S1", "S2"]),
        ({"b": (1, 0), "a": (0.9, 0.1)}, "auto", ["S1", "S1"]),
        ({"c": (0.75, 0.66), "b": (0, 1), "a": (1, 0)}, "auto", ["S1", "S2", "S1"]),
        ({"b": (0.66, 0.75), "a": (1, 0)}, "auto", ["S1", "S2"]),
    ],
)
def test_speakers_are_numbered_by_first_appearance_and_near_identical_ones_merged(
    engine, embeddings, count, speakers
):
    found = [(i, i + 1, name, vector) for i, (name, vector) in enumerate(embeddings.items())]
    engine.reply = _found(*reversed(found))
    assert [seg.speaker for seg in diarize("a.wav", count, {}).segments] == speakers
    assert engine.flags == ([] if count == "auto" else ["--num-speakers", "2"])


def test_long_segments_weigh_more_and_known_voices_get_names(engine):
    engine.reply = _found((0, 9, "a", (1, 0)), (9, 10, "a", (0, 1)), (10, 11, "b", (-1, 0)))
    segments, vectors = diarize("a.wav", "auto", {"Серёжа": Voice((1.0, 0.0), 1)})
    assert [seg.speaker for seg in segments] == ["Серёжа", "Серёжа", "S2"]
    assert vectors["Серёжа"] == pytest.approx((0.9939, 0.1104), abs=1e-3)


@pytest.mark.parametrize("reply", [{}, {"segments": "junk"}, _found((None, 1, "a", ()))])
def test_malformed_reply_and_engine_failure_are_run_errors(engine, reply):
    engine.reply = reply
    with pytest.raises(RunError, match="некорректные segments"):
        diarize("a.wav", "auto", {})
    engine.reply = RunError("CoreML boom")
    with pytest.raises(RunError, match="boom"):
        scan_voices("a.wav")


def test_names_match_one_to_one_and_skip_voices_of_another_engine():
    store = {"Аня": Voice((1.0, 0.0), 1), "Олег": Voice((0.8, 0.6), 1), "X": Voice((1.0,), 1)}
    vectors = {"S1": (1.0, 0.0), "S2": (0.96, 0.28), "S3": (-1.0, 0.0)}
    assert match_speakers(vectors, store) == {"S1": "Аня", "S2": "Олег"}


def test_voice_samples_are_averaged(config):
    assert load_voices() == {}
    assert [add_voice("Серёжа", vec) for vec in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.0))] == [1, 2, 3]
    assert load_voices()["Серёжа"].vector == pytest.approx((0.863, 0.505), abs=1e-3)
    assert add_voice("Серёжа", (1.0, 0.0, 0.0)) == 1  # another engine: start over
    assert (config / "voices.json").stat().st_mode & 0o777 == 0o600
    assert [path.name for path in config.iterdir()] == ["voices.json"]


@pytest.mark.parametrize("text", ["{not json", "[]", '{"voices": {"A": {}}}'])
def test_corrupt_voice_file_is_a_run_error(config, text):
    (config / "voices.json").write_text(text)
    with pytest.raises(RunError, match="некорректный файл голосов"):
        add_voice("Аня", (1.0,))
    assert (config / "voices.json").read_text() == text


def test_scan_names_known_voices_and_can_be_matched_and_enrolled_later(engine, tmp_path):
    add_voice("Серёжа", (1.0, 0.0))
    engine.reply = _found((0, 30, "a", (1, 0)), (30, 70, "b", (0, 1)), (70, 80, "a", (1, 0)))
    first = scan_voices("call.wav")
    assert first == {
        "speakers": {
            "S1": {"name": "Серёжа", "seconds": 40.0},
            "S2": {"name": None, "seconds": 40.0},
        },
        "segments": [[0.0, 30.0, "S1"], [30.0, 70.0, "S2"], [70.0, 80.0, "S1"]],
        "speaker_embeddings": {"S1": [1.0, 0.0], "S2": [0.0, 1.0]},
        "known_voices": ["Серёжа"],
    }
    saved = tmp_path / "scan.json"
    saved.write_text(json.dumps(first))
    with pytest.raises(RunError, match="--speaker, один из: S1, S2"):
        enroll_voice("Аня", str(saved))
    assert enroll_voice(" Аня ", str(saved), "S2") == ("S2", 1)
    assert scan_voices(str(saved))["speakers"]["S2"] == {"name": "Аня", "seconds": 40.0}


def test_transcript_folder_gives_a_voice_but_is_not_a_scan(tmp_path):
    (tmp_path / "manifest.json").write_text('{"speaker_embeddings": {"S1": [1.0, 0.0]}}')
    with pytest.raises(RunError, match="нет segments"):
        scan_voices(str(tmp_path))
    assert enroll_voice("Аня", str(tmp_path)) == ("S1", 1)


def test_scan_of_silence_has_no_speakers(engine):
    engine.reply = RunError("FluidAudio: noSpeechDetected")
    assert scan_voices("quiet.wav")["speakers"] == {}
