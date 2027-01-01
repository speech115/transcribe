import json
from pathlib import Path

import pytest
from conftest import words

from transcribe import RunError, enroll
from transcribe.artifacts import OutDir, Transcript, publish, render
from transcribe.enroll import enroll_voice, scan_voices
from transcribe.fluid import Diarization, _parse_diarization
from transcribe.media import LocalFile, Media
from transcribe.voices import (
    Segment,
    Voice,
    add_voice,
    load_voices,
    match_speakers,
    normalize,
    remove_voice,
    similarity,
    speaker_vectors,
    voices_path,
)


def test_only_a_usable_direction_is_kept():
    assert normalize([]) == normalize([0.0, 0.0]) == normalize([float("nan")]) == ()
    assert similarity((1.0,), (1.0, 2.0)) == 0.0


def test_long_segments_weigh_more_and_names_match_one_to_one():
    vectors = speaker_vectors(
        [
            Segment(0.0, 1.0, "S1", embedding=(0.0, 1.0)),
            Segment(1.0, 10.0, "S1", embedding=(1.0, 0.0)),
            Segment(10.0, 12.0, "S2", embedding=(0.95, 0.31)),
            Segment(12.0, 13.0, "S3"),
        ]
    )
    assert set(vectors) == {"S1", "S2"} and vectors["S1"][0] > 0.99
    store = {"Серёжа": Voice((1.0, 0.0), 1), "Аня": Voice((0.0, 1.0), 1)}
    assert match_speakers(vectors, store) == {"S1": "Серёжа"}


def test_voice_samples_are_averaged_and_removed(tmp_path: Path):
    path = tmp_path / "voices.json"
    assert load_voices(path) == {}
    assert add_voice(path, "Серёжа", [1.0, 0.0]) == 1
    assert add_voice(path, "Серёжа", [0.0, 1.0]) == 2
    voice = load_voices(path)["Серёжа"]
    assert voice.samples == 2 and voice.vector == pytest.approx((0.707106, 0.707106), abs=1e-4)
    assert path.stat().st_mode & 0o777 == 0o600
    remove_voice(path, "Серёжа")
    with pytest.raises(RunError, match="голос не найден"):
        remove_voice(path, "Серёжа")


@pytest.mark.parametrize("text", ["{not json", "[]", '{"voices": {"A": {"embedding": []}}}'])
def test_corrupt_voice_file_is_a_run_error(tmp_path: Path, text: str):
    path = tmp_path / "bad.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(RunError, match="некорректный файл голосов"):
        load_voices(path)


@pytest.mark.parametrize(
    ("embeddings", "merge", "speakers"),
    [
        ({"b": (1, 0), "a": (0.9, 0.1)}, False, ["S1", "S2"]),
        ({"b": (1, 0), "a": (0.9, 0.1)}, True, ["S1", "S1"]),
        ({"c": (0.75, 0.66), "b": (0, 1), "a": (1, 0)}, True, ["S1", "S2", "S1"]),
        ({"b": (0.66, 0.75), "a": (1, 0)}, True, ["S1", "S2"]),
    ],
)
def test_speakers_are_numbered_by_first_appearance_and_near_identical_ones_merged(
    tmp_path, embeddings, merge, speakers
):
    found = [
        {"startTimeSeconds": -i, "endTimeSeconds": 1 - i, "speakerId": name, "embedding": vector}
        for i, (name, vector) in enumerate(embeddings.items(), 1 - len(embeddings))
    ]
    path = tmp_path / "reply.json"
    path.write_text(json.dumps({"segments": found}))
    assert [s.speaker for s in _parse_diarization(path, merge=merge).segments] == speakers


def _finished_transcript(folder):
    spoken = words((0.0, 0.9, "S1: привет"), (1.0, 1.9, "S2"), (5.0, 5.9, "ответ"))
    spans = (0.0, 2.0, "S1", 1.0), (1.4, 2.0, "S2", 0.5), (5.0, 6.0, "S2", 1.0)
    vectors = {"S1": (1.0, 0.0), "S2": (0.0, 1.0)}
    transcript = Transcript(spoken, "ru", Diarization(tuple(Segment(*s) for s in spans), vectors))
    media = Media("call", Path("a.wav"), 6.0)
    publish(OutDir(folder), render(LocalFile(Path("call.wav")), media, transcript, ("srt", "vtt")))


def test_finished_transcript_shows_overlaps_and_gives_its_voices(tmp_path: Path):
    out = tmp_path / "call"
    _finished_transcript(out)
    assert "· S1 (+S2)]** S1: привет S2" in (out / "transcript.md").read_text()
    assert (out / "transcript.srt").read_text().startswith("1\n00:00:00,000 --> 00:00:01,900\nS1: ")
    assert (out / "transcript.vtt").read_text().startswith("WEBVTT\n\n00:00:00.000 --> ")
    with pytest.raises(RunError, match="--speaker"):
        enroll_voice("Аня", str(out))
    assert enroll_voice("Аня", str(out), "S2") == ("S2", 1)
    assert enroll_voice(" Серёжа ", str(out), "S1") == ("S1", 1)
    assert set(load_voices(voices_path())) == {"Аня", "Серёжа"}


def test_scan_names_known_voices_and_saved_scan_can_be_enrolled(monkeypatch, tmp_path, voices_file):
    audio, saved = tmp_path / "call.wav", tmp_path / "scan.json"
    audio.write_bytes(b"audio")
    add_voice(voices_file, "Серёжа", [1.0, 0.0])
    segments = (Segment(0.0, 30.0, "S1"), Segment(30.0, 70.0, "S2"), Segment(70.0, 80.0, "S1"))
    diar = Diarization(segments=segments, vectors={"S1": (1.0, 0.0), "S2": (0.0, 1.0)})
    monkeypatch.setattr(enroll, "_diarize_media", lambda *_: diar)
    first = scan_voices(str(audio))
    assert first["speakers"] == {
        "S1": {"name": "Серёжа", "seconds": 40.0},
        "S2": {"name": None, "seconds": 40.0},
    }
    assert first["segments"] == [[0.0, 30.0, "S1"], [30.0, 70.0, "S2"], [70.0, 80.0, "S1"]]
    saved.write_text(json.dumps(first))
    enroll_voice("Аня", str(saved), "S2")
    audio.unlink()
    again = scan_voices(str(saved))
    assert again["speakers"]["S2"] == {"name": "Аня", "seconds": 40.0}
    assert again["known_voices"] == ["Аня", "Серёжа"]


def test_saved_scan_without_segments_is_rejected_but_can_be_enrolled(tmp_path: Path):
    saved = tmp_path / "scan.json"
    saved.write_text('{"speaker_embeddings": {"S1": [1.0, 0.0]}}')
    with pytest.raises(RunError, match="нет segments"):
        scan_voices(str(saved))
    assert enroll_voice("Аня", str(saved)) == ("S1", 1)


def test_scan_of_silence_has_no_speakers(monkeypatch, tmp_path: Path):
    def silent(*_):
        raise RunError("noSpeechDetected")

    (tmp_path / "quiet.wav").write_bytes(b"audio")
    monkeypatch.setattr(enroll, "_diarize_media", silent)
    assert scan_voices(str(tmp_path / "quiet.wav"))["speakers"] == {}
