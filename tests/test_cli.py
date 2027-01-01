from pathlib import Path

import pytest

from transcribe import RunError, cli, enroll
from transcribe.artifacts import OutDir, Transcript, format_duration
from transcribe.fluid import Diarization
from transcribe.run import OutRoot, RunOptions, RunResult
from transcribe.voices import Voice, add_voice


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """Calls of `run`; "bad.wav" fails."""
    calls = []
    transcript = tmp_path / "transcript.md"
    transcript.write_text("hello\n")

    def fake_run(source, dest, opts):
        calls.append((source, dest, opts))
        if source == "bad.wav":
            raise RunError("файл не найден")
        done = Transcript((), "ru", Diarization(error="CoreML boom"))
        return RunResult((transcript, tmp_path / "manifest.json"), done, 754.0)

    monkeypatch.setattr(cli, "run", fake_run)
    return calls


def test_batch_continues_after_an_error(runs, capsys):
    assert cli.main(["bad.wav", "good.wav"]) == 1
    assert [source for source, _, _ in runs] == ["bad.wav", "good.wav"]
    out, err = capsys.readouterr()
    assert out == "hello\n"
    assert "bad.wav: файл не найден" in err and "manifest.json" in err
    assert "✓ 1 спикер(ов) · 12:34 · ru" in err and "CoreML boom" in err
    assert format_duration(3661) == "1:01:01"


def test_options_reach_the_run(runs, monkeypatch, tmp_path, voices_file):
    monkeypatch.setenv("TRANSCRIBE_OUT_ROOT", str(tmp_path / "root"))
    assert cli.main(["call.m4a"]) == 0
    assert runs[-1][1:] == (OutRoot(tmp_path / "root"), RunOptions())

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("GBrain\n")
    add_voice(voices_file, "Аня", [1.0])
    flags = f"--overwrite --lang EN --vocab {vocab}".split()
    assert cli.main(["call.m4a", "--out", str(tmp_path), "--formats", "vtt,srt,vtt", *flags]) == 0
    _, dest, opts = runs[-1]
    assert dest == OutDir(tmp_path, overwrite=True)
    assert (opts.lang, opts.formats) == ("en", ("srt", "vtt"))
    assert opts.vocab[0].canonical == "GBrain" and opts.voices == {"Аня": Voice((1.0,), 1)}

    monkeypatch.setenv("TRANSCRIBE_VOCAB", str(vocab))
    assert cli.main(["call.m4a", "--no-voices", "--no-vocab"]) == 0
    assert (runs[-1][2].voices, runs[-1][2].vocab) == ({}, ())


@pytest.mark.parametrize(
    "argv", [[], ["a", "--formats", "ass"], ["a", "b", "--out", "x"], ["a", "--lang", "cs"]]
)
def test_bad_usage_exits_before_any_run(runs, argv):
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert cli.main(["a", "--speakers", "0"]) == 2
    assert runs == []


def test_default_output_root(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TRANSCRIBE_OUT_ROOT", raising=False)
    assert cli.default_out_root() == tmp_path / "Downloads/transcripts"
    config = tmp_path / ".config/transcribe/out_root"
    config.parent.mkdir(parents=True)
    config.write_text("~/Custom/Transcripts\n")
    assert cli.default_out_root() == tmp_path / "Custom/Transcripts"
    monkeypatch.setenv("TRANSCRIBE_OUT_ROOT", "~/EnvRoot")
    assert cli.default_out_root() == tmp_path / "EnvRoot"


@pytest.fixture
def healthy(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: name)
    monkeypatch.setattr(cli, "run_cmd", lambda cmd: Path(cmd[-1]).touch())


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (None, 0),
        ("FluidAudio: Failed to process audio file (offline mode): noSpeechDetected", 0),
        ("CoreML: permission denied", 2),
    ],
)
def test_doctor_runs_the_diarizer(healthy, monkeypatch, capsys, error, code):
    def diarize(*args):
        if error:
            raise RunError(error)
        return Diarization()

    monkeypatch.setattr(enroll, "_diarize_media", diarize)
    assert cli.main(["doctor"]) == code
    out, err = capsys.readouterr()
    assert "gigaam_mlx=ok" in out and ("diarization=ok" in out) == (code == 0)
    assert code == 0 or error in err


def test_doctor_fails_when_gigaam_is_missing(healthy, monkeypatch, capsys):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    assert cli.main(["doctor"]) == 2
    assert "gigaam_mlx=missing" in capsys.readouterr().out


def test_voice_commands(monkeypatch, capsys, voices_file):
    monkeypatch.setattr(cli, "enroll_voice", lambda *args: ("S1", 1))
    assert cli.main(["voice", "add", "Серёжа", "call", "--speaker", "S1"]) == 0
    assert "Серёжа <- S1 (1 sample(s))" in capsys.readouterr().out
    add_voice(voices_file, "Серёжа", [1.0, 0.0])
    assert cli.main(["voice", "list"]) == 0
    assert "Серёжа\t1" in capsys.readouterr().out
    assert cli.main(["voice", "remove", "Серёжа"]) == 0
    assert "removed: Серёжа" in capsys.readouterr().out
    assert cli.main(["voice", "remove", "Серёжа"]) == 2
