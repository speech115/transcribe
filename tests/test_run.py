import json
import os
from pathlib import Path

import pytest

from transcribe import RunError, fluid, gigaam, media
from transcribe import run as run_module
from transcribe.artifacts import ARTIFACT_NAMES, OutDir, publish
from transcribe.fluid import SpeakerRange, parse_speakers
from transcribe.run import Asr, OutRoot, RunOptions, pick_asr, run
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
        self.tail = []


@pytest.fixture
def engines(monkeypatch, write_wav):
    state = Engines()
    reply = media.Path(os.environ["TRANSCRIBE_VOICES"]).with_name("reply.json")
    sound = write_wav("sound.wav")

    def fake_extract(src, out, filters):
        state.tail.append(list(filters))
        out.write_bytes(sound.read_bytes())
        return out

    real_spawn = media.spawn

    def fake_spawn(cmd):
        state.diarizer_args = [str(part) for part in cmd[2:-1]]
        if state.segments is None:
            return real_spawn(["sh", "-c", "echo 'CoreML boom' >&2; exit 1"])
        reply.write_text(json.dumps({"segments": state.segments}))
        return real_spawn(["cp", reply, cmd[-1]])

    monkeypatch.setattr(media, "_extract", fake_extract)
    monkeypatch.setattr(media, "_should_split", lambda src, channels, workdir: channels == "split")
    monkeypatch.setattr(fluid, "spawn", fake_spawn)
    monkeypatch.setattr(gigaam, "transcribe", lambda wav, lang: state.words[wav.stem])
    return state


@pytest.fixture
def call(tmp_path):
    source = tmp_path / "call.m4a"
    source.write_bytes(b"audio")
    return str(source)


RU = Asr("gigaam", "ru")


def _load(folder, name="manifest.json"):
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_engine_choice():
    assert pick_asr("auto", "auto") is None
    assert pick_asr("auto", "DE") == Asr("gigaam", "de")
    assert pick_asr("auto", "cs") == Asr("parakeet", "cs")
    assert pick_asr("parakeet", "ru") == Asr("parakeet", "ru")
    assert pick_asr("gigaam", "auto") == Asr("gigaam", "auto")


@pytest.mark.parametrize(
    ("value", "flags"),
    [
        ("auto", []),
        ("3-3", ["--num-speakers", "3"]),
        ("2-4", ["--min-speakers", "2", "--max-speakers", "4"]),
        ("2+", ["--min-speakers", "2"]),
    ],
)
def test_speaker_count_reaches_the_diarizer(engines, call, tmp_path, value, flags):
    run(call, OutDir(tmp_path / "out"), RunOptions(asr=RU, speakers=parse_speakers(value)))
    after_units = engines.diarizer_args.index("ane") + 1
    assert engines.diarizer_args[after_units:-1] == flags


@pytest.mark.parametrize(
    "value",
    ["autp", "0", "-1", "²", "2.5", "", "1" * 5000, "0-3", "5-2", "-4", "0+", "2-"],
)
def test_invalid_speakers(value):
    with pytest.raises(RunError, match="--speakers"):
        parse_speakers(value)
    assert parse_speakers("2-4") == SpeakerRange(2, 4)


@pytest.mark.parametrize(("heard", "lang"), [("en", "en"), ("mixed", "ru")])
def test_language_is_probed_when_not_given(engines, call, tmp_path, monkeypatch, heard, lang):
    monkeypatch.setattr(gigaam, "probe_language", lambda wav: heard)
    result = run(call, OutDir(tmp_path / "out"), RunOptions())
    assert result.language == lang and _load(tmp_path / "out")["asr_engine"] == "gigaam"


def test_diarization_failure_keeps_the_transcript(engines, call, tmp_path):
    engines.segments = None
    result = run(call, OutDir(tmp_path / "out"), RunOptions(asr=RU))
    assert "hello" in result.files[0].read_text() and "CoreML boom" in result.diar_error
    info = _load(tmp_path / "out")["diarization"]
    assert (info["requested"], info["status"]) == (True, "failed")
    assert info["fallback"] == "single-speaker" and info["error"] == result.diar_error


def test_empty_recognition_is_an_error(engines, call, tmp_path):
    engines.words["audio_16k"] = ()
    with pytest.raises(RunError, match="пустой результат"):
        run(call, OutDir(tmp_path / "out"), RunOptions(asr=RU))


@pytest.mark.parametrize("raw", [{}, {"segments": [{"startTimeSeconds": None}]}, []])
def test_malformed_diarizer_reply_is_a_run_error(raw):
    with pytest.raises(RunError, match="segments"):
        fluid._parse_diarization(raw, merge=True)


@pytest.mark.parametrize(
    "item", [(None, 1, "hi"), (2, 1, "hi"), (float("nan"), 1, "hi"), (0, 1, None), (0, 1, "  ")]
)
def test_malformed_parakeet_words_are_a_run_error(monkeypatch, tmp_path, item):
    _fake_parakeet(monkeypatch, tmp_path, [item])
    with pytest.raises(RunError, match="wordTimings"):
        fluid.transcribe(tmp_path / "a.wav", "auto")


def _fake_parakeet(monkeypatch, tmp_path, items):
    words = [{"startTime": start, "endTime": end, "word": text} for start, end, text in items]
    reply = tmp_path / "parakeet.json"
    reply.write_text(json.dumps({"wordTimings": words, "language": "de"}))
    monkeypatch.setattr(fluid, "spawn", lambda cmd: media.spawn(["cp", reply, cmd[-1]]))


def test_parakeet_words_are_ordered_and_keep_the_reported_language(monkeypatch, tmp_path):
    _fake_parakeet(monkeypatch, tmp_path, [(2, 3, "später"), (0, 1, "zuerst")])
    words, language = fluid.transcribe(tmp_path / "a.wav", "auto")
    assert [w["text"] for w in words] == ["zuerst", "später"] and language == "de"


def test_vocabulary_and_saved_voices_are_applied(engines, call, tmp_path):
    engines.words["audio_16k"] = _words((0.0, 0.2, "джи"), (0.2, 0.4, "брейн,"), (0.5, 0.9, "да"))
    engines.segments = [_segment("x", embedding=[0.99, 0.05])]
    opts = RunOptions(
        asr=RU,
        vocab=(VocabEntry("GBrain", ("джи брейн",)),),
        voices={"Серёжа": Voice((1.0, 0.0), 1)},
        denoise=True,
    )
    run(call, OutDir(tmp_path / "out"), opts)
    manifest = _load(tmp_path / "out")
    assert manifest["vocab_terms"] == 1 and list(manifest["speaker_embeddings"]) == ["Серёжа"]
    assert manifest["denoise"] is True and engines.tail == [[media.DENOISE_FILTER]]
    data = _load(tmp_path / "out", "transcript.json")
    assert [w["text"] for w in data["words"]] == ["GBrain,", "да"]


def test_call_channels_become_speakers_with_overlaps(engines, call, tmp_path):
    engines.words = {
        "ch0": _words((0.0, 0.8, "Левый"), (1.0, 1.5, "говорит"), (1.8, 2.4, "дальше.")),
        "ch1": _words((0.9, 1.3, "Правый"), (1.4, 2.8, "перебил.")),
    }
    opts = RunOptions(asr=RU, speakers="off", channels="split")
    result = run(call, OutDir(tmp_path / "off"), opts)
    text, manifest = result.files[0].read_text(), _load(tmp_path / "off")
    assert manifest["channels"] == "split" and manifest["speakers"] == 2
    assert "**[00:00 · CH1 (+CH2)]** Левый говорит дальше." in text
    assert "**[00:01 · CH2 (+CH1)]** Правый перебил." in text
    assert manifest["diarization"]["status"] == "success"

    engines.segments = None
    result = run(call, OutDir(tmp_path / "failed"), RunOptions(asr=RU, channels="split"))
    info = _load(tmp_path / "failed")["diarization"]
    assert info["status"] == "failed" and info["fallback"] == "channels"
    assert "CoreML boom" in info["error"]
    assert "· CH2 (+CH1)]** Правый перебил." in result.files[0].read_text()


def test_several_people_on_the_far_channel_and_a_known_owner(engines, call, tmp_path):
    engines.words = {
        "ch0": _words((0.0, 1.0, "Алло")),
        "ch1": _words((2.0, 3.0, "Привет"), (5.0, 6.0, "Здравствуйте")),
    }
    engines.segments = [_segment("x", 2, 3, [0.0, 1.0]), _segment("y", 5, 6, [-1.0, 0.0])]
    opts = RunOptions(asr=RU, speakers=3, channels="split")
    run(call, OutDir(tmp_path / "out"), opts)
    turns = _load(tmp_path / "out", "transcript.json")["turns"]
    assert [t["speaker"] for t in turns] == ["CH1", "CH2", "CH3"]
    assert engines.diarizer_args[-3:-1] == ["--num-speakers", "2"]

    engines.segments = [_segment("x", 0, 1, [1.0, 0.0])]
    voices = {"Серёжа": Voice((1.0, 0.0), 1)}
    engines.words["ch1"] = ()
    run(call, OutDir(tmp_path / "known"), RunOptions(asr=RU, channels="split", voices=voices))
    assert list(_load(tmp_path / "known")["speaker_embeddings"]) == ["Серёжа"]


def test_new_folder_is_named_after_the_source(engines, tmp_path):
    source = tmp_path / "A: C.m4a"
    source.touch()
    opts = RunOptions(asr=RU, speakers="off")
    names = [run(str(source), OutRoot(tmp_path), opts).files[0].parent.name for _ in range(2)]
    assert names == ["A - C", "A - C (2)"]
    assert run_module._resolve(OutRoot(tmp_path), "///").path.name == "transcript"


@pytest.mark.parametrize("artifact", ARTIFACT_NAMES)
def test_existing_artifact_is_replaced_only_on_request(engines, call, tmp_path, artifact):
    out, opts = tmp_path / "out", RunOptions(asr=RU, speakers="off")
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
    result = run(str(source), OutDir(tmp_path / "out"), RunOptions(asr=RU, speakers="off"))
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
