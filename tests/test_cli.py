import sys
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import transcribe.cli as cli
from transcribe.run import RunError, RunResult


def test_cli_batch_continues_after_error(monkeypatch, tmp_path):
    calls = []

    def fake_run(source, **kwargs):
        calls.append(source)
        if source == "bad.wav":
            raise RunError("файл не найден")
        (tmp_path / "transcript.md").write_text("hello\n")
        return RunResult(tmp_path, tmp_path / "transcript.md",
                         tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 2, "en")

    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["transcribe", "good.wav", "bad.wav"])
    err = StringIO()
    with redirect_stderr(err):
        try:
            cli.main()
        except SystemExit as exc:
            assert exc.code == 1
    assert calls == ["good.wav", "bad.wav"]
    assert "bad.wav" in err.getvalue()


def test_cli_transcript_stdout_and_summary_stderr(monkeypatch, tmp_path, capsys):
    md = tmp_path / "transcript.md"
    md.write_text("---\n\nhello\n")
    result = RunResult(tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 2, "ru")
    monkeypatch.setattr(cli, "run", lambda *a, **k: result)
    monkeypatch.setattr(sys, "argv", ["transcribe", "call.m4a"])
    cli.main()
    captured = capsys.readouterr()
    assert captured.out == md.read_text()
    assert "✓" in captured.err and str(md) in captured.err
    assert "Preparing" not in captured.out


def test_cli_passes_overwrite(monkeypatch, tmp_path):
    seen = {}
    md = tmp_path / "transcript.md"
    md.write_text("text")
    result = RunResult(tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 1, "en")
    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return result
    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["transcribe", "call.m4a", "--out", str(tmp_path), "--overwrite"])
    cli.main()
    assert seen["overwrite"] is True


def test_skill_command_prints_bundled_resource(monkeypatch, capsys, tmp_path):
    skill = tmp_path / "share/transcribe/skills/transcribe/SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("name: transcribe\n")
    monkeypatch.setattr(cli.sysconfig, "get_path", lambda name: str(tmp_path))
    assert cli.main(["skill"]) == 0
    assert "name: transcribe" in capsys.readouterr().out


def test_doctor_command_reports_preflight(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr("transcribe.run.FLUID", tmp_path / "engine")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (True, True))
    monkeypatch.setattr(cli, "_probe_diarization", lambda binary: True)
    monkeypatch.setattr(cli.Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / "engine").write_text("engine")
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "gigaam_mlx=ok" in out
    assert "mlx_metal=ok" in out
    assert "diarization=ok" in out


def test_doctor_fails_when_gigaam_missing(monkeypatch, capsys, tmp_path):
    binary = tmp_path / "engine"
    binary.touch()
    monkeypatch.setattr("transcribe.run.FLUID", binary)
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (False, False))
    assert cli.main(["doctor"]) == 2
    out = capsys.readouterr().out
    assert "gigaam_mlx=missing" in out


def test_doctor_preserves_diarization_error(monkeypatch, capsys, tmp_path):
    from transcribe.engine import EngineError, FluidAudioEngine
    binary = tmp_path / "engine"
    binary.touch()
    monkeypatch.setattr("transcribe.run.FLUID", binary)
    monkeypatch.setattr("shutil.which", lambda name: "/synthetic/tool")
    monkeypatch.setattr(cli, "_probe_gigaam", lambda: (True, True))
    def fail(*args):
        raise EngineError("diar", "CoreML: permission denied")
    monkeypatch.setattr(FluidAudioEngine, "_run_process", fail)
    assert cli.main(["doctor"]) == 2
    captured = capsys.readouterr()
    assert "diarization=failed" in captured.out
    assert "CoreML: permission denied" in captured.err


def test_cli_passes_engine_and_diar_defaults(monkeypatch, tmp_path):
    seen = {}
    md = tmp_path / "transcript.md"
    md.write_text("text")
    result = RunResult(tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 1, "ru")
    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return result
    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["transcribe", "call.m4a"])
    cli.main()
    assert seen["asr_engine"] == "auto"
    assert seen["asr_model"] == "auto"
    assert seen["precision"] == "auto"
    assert seen["diar_mode"] == "offline"


def test_cli_passes_precision_override(monkeypatch, tmp_path):
    seen = {}
    md = tmp_path / "transcript.md"
    md.write_text("text")
    result = RunResult(tmp_path, md, tmp_path / "transcript.json", tmp_path / "manifest.json", 1, 1, "ru")
    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return result
    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["transcribe", "call.m4a", "--precision", "fp16"])
    cli.main()
    assert seen["precision"] == "fp16"


def test_probe_gigaam_handles_missing_and_present_modules(monkeypatch):
    import types

    monkeypatch.setitem(sys.modules, "gigaam_mlx", None)
    assert cli._probe_gigaam() == (False, False)

    fake_mlx = types.ModuleType("mlx")
    fake_core = types.SimpleNamespace(metal=types.SimpleNamespace(is_available=lambda: True))
    fake_mlx.core = fake_core
    monkeypatch.setitem(sys.modules, "gigaam_mlx", types.ModuleType("gigaam_mlx"))
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_core)
    assert cli._probe_gigaam() == (True, True)
