import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import transcribe.run as tr
from transcribe.run import DiarOk, GigaAm, RunError, _transcribe


def _engine_script(tmp_path: Path) -> Path:
    binary = tmp_path / "engine"
    binary.write_text(
        f"#!{sys.executable}\n"
        + """
import json, os, sys, time
from pathlib import Path
root = Path(__file__).parent
stage = sys.argv[1]
(root / f"{stage}.pid").write_text(str(os.getpid()))
other = "process" if stage == "gigaam" else "gigaam"
deadline = time.monotonic() + 5
while not (root / f"{other}.pid").exists():
    if time.monotonic() > deadline:
        sys.exit("ASR and diarization did not overlap")
    time.sleep(0.01)
if Path(sys.argv[2]).stem == "asr-error":
    if stage == "gigaam":
        sys.exit("ASR failed")
    time.sleep(5)
    (root / "diar-finished").touch()
if Path(sys.argv[2]).stem == "interrupt":
    time.sleep(30)
if stage == "process":
    out = sys.argv[sys.argv.index("--output") + 1]
    Path(out).write_text(json.dumps({
        "segments": [
            {"startTimeSeconds": 0, "endTimeSeconds": 0.5, "speakerId": "alice"},
            {"startTimeSeconds": 0.5, "endTimeSeconds": 1, "speakerId": "bob"},
        ]
    }))
"""
    )
    binary.chmod(0o700)
    return binary


def test_gigaam_and_ane_diarization_overlap(monkeypatch, tmp_path):
    binary = _engine_script(tmp_path)
    monkeypatch.setattr(
        tr,
        "_run_gigaam",
        lambda wav, lang: (
            tr._run_cmd([str(binary), "gigaam", str(wav)], "gigaam"),
            ({"start": 0.0, "end": 1.0, "text": "привет"},),
        )[1],
    )
    words, target, diar, _, asr_s = _transcribe(
        tmp_path / "audio.wav", binary=binary, plan=GigaAm(lang="ru"), speakers="auto"
    )
    assert words == ({"start": 0.0, "end": 1.0, "text": "привет"},)
    assert target.kind == "gigaam" and isinstance(diar, DiarOk) and diar.speakers == 2
    assert asr_s > 0


def test_parakeet_and_diarization_overlap(monkeypatch, tmp_path):
    binary = _engine_script(tmp_path)

    def fake_asr(engine, wav, target):
        tr._run_cmd([str(engine), "gigaam", str(wav)], "parakeet")
        return ({"start": 0.0, "end": 1.0, "text": "hello"},), "en"

    monkeypatch.setattr(tr, "_run_asr", fake_asr)
    _, target, diar, _, _ = _transcribe(
        tmp_path / "audio.wav", binary=binary, plan=tr.Parakeet(lang="en"), speakers="auto"
    )
    assert target.kind == "parakeet" and isinstance(diar, DiarOk) and diar.speakers == 2


def test_parallel_diarization_reports_its_own_time(monkeypatch, tmp_path):
    def slow_diarization(*args, **kwargs):
        time.sleep(0.2)
        return {"segments": [{"startTimeSeconds": 0, "endTimeSeconds": 1, "speakerId": "a"}]}

    def slower_asr(wav, lang):
        time.sleep(0.4)
        return ({"start": 0.0, "end": 1.0, "text": "привет"},)

    monkeypatch.setattr(tr, "run_diarization", slow_diarization)
    monkeypatch.setattr(tr, "_run_gigaam", slower_asr)
    _, _, diar, _, _ = _transcribe(
        tmp_path / "audio.wav", binary=Path("engine"), plan=GigaAm(lang="ru"), speakers="auto"
    )
    assert isinstance(diar, DiarOk) and diar.elapsed_s >= 0.2


def test_asr_failure_stops_diarization_and_cleans_temporary_files(monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    binary = _engine_script(tmp_path)
    monkeypatch.setattr(
        tr,
        "_run_gigaam",
        lambda wav, lang: (
            tr._run_cmd([str(binary), "gigaam", str(wav)], "gigaam"),
            (),
        )[1],
    )
    with pytest.raises(RunError, match="ASR failed"):
        _transcribe(
            tmp_path / "asr-error.wav", binary=binary, plan=GigaAm(lang="ru"), speakers="auto"
        )
    assert not (tmp_path / "diar-finished").exists()
    assert not list(tmp_path.glob("engine_*.json"))
    for path in tmp_path.glob("*.pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)


def test_interrupt_reaps_both_processes_and_removes_temporary_files(tmp_path):
    binary = _engine_script(tmp_path)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
        "import transcribe.run as tr; "
        "b = Path(sys.argv[2]); "
        "tr._run_gigaam = lambda w, l: (tr._run_cmd([str(b), 'gigaam', str(w)], 'gigaam'), ())[1]; "
        "tr._transcribe(Path(sys.argv[3]), binary=b, plan=tr.GigaAm(lang='ru'), speakers='auto')"
    )
    source = str(Path(__file__).resolve().parents[1] / "src")
    with subprocess.Popen(
        [sys.executable, "-c", code, source, str(binary), str(tmp_path / "interrupt.wav")],
        env={**os.environ, "TMPDIR": str(tmp_path)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    ) as driver:
        try:
            deadline = time.monotonic() + 5
            while len(list(tmp_path.glob("*.pid"))) < 2:
                assert time.monotonic() < deadline, "both stages must start before interruption"
                time.sleep(0.01)
            driver.send_signal(signal.SIGINT)
            _, stderr = driver.communicate(timeout=5)
            assert driver.returncode != 0 and "KeyboardInterrupt" in stderr
            assert not list(tmp_path.glob("engine_*.json"))
            for path in tmp_path.glob("*.pid"):
                with pytest.raises(ProcessLookupError):
                    os.kill(int(path.read_text()), 0)
        finally:
            if driver.poll() is None:
                driver.kill()
                driver.wait()
            for path in tmp_path.glob("*.pid"):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(path.read_text()), signal.SIGKILL)
