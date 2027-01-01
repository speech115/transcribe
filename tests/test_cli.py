import pytest

from transcribe import RunError, cli
from transcribe.voices import add_voice, load_voices


@pytest.fixture
def runs(monkeypatch, tmp_path):
    """Calls of `run`; "bad.wav" fails."""
    calls = []
    transcript = tmp_path / "transcript.md"
    transcript.write_text("hello\n")

    def fake_run(source, out, root, opts):
        calls.append((source, out, root, opts))
        if source == "bad.wav":
            raise RunError("файл не найден")
        return [transcript, tmp_path / "manifest.json"], "✓ 1 спикер(ов)"

    monkeypatch.setattr(cli, "run", fake_run)
    return calls


def test_batch_continues_after_an_error(runs, capsys):
    assert cli.main(["bad.wav", "good.wav"]) == 1
    assert [call[0] for call in runs] == ["bad.wav", "good.wav"]
    out, err = capsys.readouterr()
    assert out == "hello\n"
    assert "bad.wav: файл не найден" in err and "✓ 1 спикер(ов)\n" in err and "manifest.json" in err


def test_options_and_saved_settings_reach_the_run(runs, monkeypatch, tmp_path, config):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli.main(["call.m4a"]) == 0
    _, out, root, opts = runs[-1]
    assert (out, root) == (None, tmp_path / "Downloads/transcripts")
    assert opts == ("auto", "auto", False, ({}, {}), {})

    (config / "out_root").write_text("~/Custom\n")
    (config / "vocab.txt").write_text("GBrain\n")
    add_voice("Аня", (1.0,))
    assert cli.main(["call.m4a", "--speakers", "12", "--lang", "EN", "--srt"]) == 0
    _, _, root, opts = runs[-1]
    assert root == tmp_path / "Custom"
    assert opts == ("12", "en", True, ({("gbrain",): "GBrain"}, {}), {"Аня": ((1.0,), 1)})
    assert cli.main(["call.m4a", "--out", str(tmp_path)]) == 0
    assert runs[-1][1] == tmp_path


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["a", "b", "--out", "x"],
        ["a", "--lang", "cs"],
        *(["a", "--speakers", value] for value in ("0", "-1", "²", "2.5", "", "2-4", "111")),
    ],
)
def test_bad_usage_exits_before_any_run(runs, argv):
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert runs == []


def test_doctor_runs_both_engines(monkeypatch, capsys):
    def broken(wav, lang):
        raise RunError("Metal OOM")

    monkeypatch.setattr(cli, "run_cmd", lambda cmd: "")
    monkeypatch.setattr(cli, "scan_voices", lambda source: {})
    monkeypatch.setattr(cli.gigaam, "transcribe", lambda wav, lang: ([], lang))
    assert cli.main(["doctor"]) == 0
    assert capsys.readouterr().out == "diarization=ok\ngigaam_mlx=ok\n"
    monkeypatch.setattr(cli.gigaam, "transcribe", broken)
    assert cli.main(["doctor"]) == 2
    assert "Metal OOM" in capsys.readouterr().err


def test_voice_commands(monkeypatch, capsys):
    monkeypatch.setattr(cli, "enroll_voice", lambda *args: (args[2], 1))
    monkeypatch.setattr(cli, "scan_voices", lambda source: {"speakers": {"Серёжа": source}})
    assert cli.main(["voice", "add", "Серёжа", "call", "--speaker", "S1"]) == 0
    assert cli.main(["voice", "scan", "call"]) == 0
    assert capsys.readouterr().out == (
        'Серёжа <- S1 (1 sample(s))\n{"speakers": {"Серёжа": "call"}}\n'
    )
    add_voice("Серёжа", (1.0, 0.0))
    add_voice("Аня", (0.0, 1.0))
    assert cli.main(["voice", "remove", "Серёжа"]) == 0
    assert list(load_voices()) == ["Аня"]
    assert cli.main(["voice", "remove", "Серёжа"]) == 2
    assert "голос не найден: Серёжа" in capsys.readouterr().err
