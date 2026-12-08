import sys
import types
from contextlib import redirect_stderr
from io import StringIO

from transcribe import cli
from transcribe.run import RunError, RunOptions, RunResult


def test_cli_batch_continues_after_error(monkeypatch, tmp_path):
    calls = []

    def fake_run(source, **kwargs):
        calls.append(source)
        if source == "bad.wav":
            raise RunError("файл не найден")
        (tmp_path / "transcript.md").write_text("hello\n")
        return RunResult(
            tmp_path,
            tmp_path / "transcript.md",
            tmp_path / "transcript.json",
            tmp_path / "manifest.json",
            1,
            2,
            "en",
        )

    monkeypatch.setattr(cli, "run", fake_run)
    err = StringIO()
    with redirect_stderr(err):
        rc = cli.main(["good.wav", "bad.wav"])
    assert rc == 1
    assert calls == ["good.wav", "bad.wav"]
    assert "bad.wav" in err.getvalue()


def test_cli_transcript_stdout_and_summary_stderr(monkeypatch, tmp_path, capsys):
    md = tmp_path / "transcript.md"
    md.write_text("---\n\nhello\n")
    result = RunResult(
        tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 2, "ru"
    )
    monkeypatch.setattr(cli, "run", lambda *a, **k: result)
    assert cli.main(["call.m4a"]) == 0
    captured = capsys.readouterr()
    assert captured.out == md.read_text()
    assert "✓" in captured.err and str(md) in captured.err
    assert "Preparing" not in captured.out


def test_cli_passes_overwrite_and_defaults(monkeypatch, tmp_path):
    seen = {}
    md = tmp_path / "transcript.md"
    md.write_text("text")
    result = RunResult(
        tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 1, "ru"
    )

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return result

    monkeypatch.setattr(cli, "run", fake_run)
    assert cli.main(["call.m4a"]) == 0
    assert seen["opts"] == RunOptions()

    assert (
        cli.main(["call.m4a", "--out", str(tmp_path), "--overwrite", "--engine", "parakeet"]) == 0
    )
    assert seen["opts"].overwrite is True
    assert seen["opts"].asr_engine == "parakeet"


def test_skill_command_prints_bundled_resource(monkeypatch, capsys, tmp_path):
    skill = tmp_path / "share/transcribe/skills/transcribe/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("name: transcribe\n")
    monkeypatch.setattr(cli.sysconfig, "get_path", lambda name: str(tmp_path))
    assert cli.main(["skill"]) == 0
    assert "name: transcribe" in capsys.readouterr().out


def test_doctor_command_reports_preflight(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "engine"
    binary.write_text("engine")
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(cli, "FLUID", binary)
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (True, True))
    monkeypatch.setattr(cli, "run_diarization", lambda *a, **k: {"segments": []})
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "gigaam_mlx=ok" in out
    assert "mlx_metal=ok" in out
    assert "diarization=ok" in out


def test_doctor_fails_when_gigaam_missing(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "engine"
    binary.touch()
    monkeypatch.setattr(cli, "FLUID", binary)
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (False, False))
    assert cli.main(["doctor"]) == 2
    assert "gigaam_mlx=missing" in capsys.readouterr().out


def test_doctor_preserves_diarization_error(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "engine"
    binary.touch()
    monkeypatch.setattr(cli, "FLUID", binary)
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (True, True))

    def fail(*args, **kwargs):
        raise RunError("CoreML: permission denied")

    monkeypatch.setattr(cli, "run_diarization", fail)
    assert cli.main(["doctor"]) == 2
    captured = capsys.readouterr()
    assert "diarization=failed" in captured.out
    assert "CoreML: permission denied" in captured.err


def test_doctor_accepts_offline_nospeech_on_silence_probe(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "engine"
    binary.touch()
    monkeypatch.setattr(cli, "FLUID", binary)
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (True, True))

    def fail_no_speech(*args, **kwargs):
        raise RunError("FluidAudio: Failed to process audio file (offline mode): noSpeechDetected")

    monkeypatch.setattr(cli, "run_diarization", fail_no_speech)
    assert cli.main(["doctor"]) == 0
    assert "diarization=ok" in capsys.readouterr().out


def test_probe_gigaam_handles_missing_and_present_modules(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigaam_mlx", None)
    assert cli._probe_gigaam() == (False, False)

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.SimpleNamespace(metal=types.SimpleNamespace(is_available=lambda: True))
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "gigaam_mlx", types.ModuleType("gigaam_mlx"))
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    assert cli._probe_gigaam() == (True, True)


def test_voice_subcommands_and_vocab_flags(monkeypatch, capsys, tmp_path):
    store = tmp_path / "voices.json"
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("GBrain\n", encoding="utf-8")
    monkeypatch.setenv("TRANSCRIBE_VOICES", str(store))

    monkeypatch.setattr(cli, "enroll_voice", lambda *a, **k: ("S1", 1))
    assert cli.main(["voice", "add", "Серёжа", str(tmp_path), "--speaker", "S1"]) == 0
    assert "Серёжа <- S1 (1 sample(s))" in capsys.readouterr().out

    from transcribe.voices import upsert_voice

    upsert_voice(store, "Серёжа", [1.0, 0.0])
    assert cli.main(["voice", "list"]) == 0
    assert "Серёжа\t1" in capsys.readouterr().out

    assert cli.main(["voice", "remove", "Серёжа"]) == 0
    assert "removed: Серёжа" in capsys.readouterr().out
    assert cli.main(["voice", "remove", "Серёжа"]) == 2

    seen = {}
    md = tmp_path / "transcript.md"
    md.write_text("ok")
    res = RunResult(
        tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 1, "ru"
    )
    monkeypatch.setattr(cli, "run", lambda *a, **k: seen.update(k) or res)
    assert cli.main(["call.m4a", "--vocab", str(vocab), "--no-voices"]) == 0
    assert seen["opts"].vocab == vocab
    assert seen["opts"].voices is False

    assert cli.main(["call.m4a", "--channels", "split", "--denoise"]) == 0
    assert seen["opts"].channels == "split"
    assert seen["opts"].denoise is True
