import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from transcribe import RunError, fluid, gigaam, media
from transcribe.run import Asr, RunOptions, _transcribe_mono

OPTS = RunOptions(asr=Asr("gigaam", "ru"))
WORDS = ({"start": 0.0, "end": 1.0, "text": "привет"},)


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


def _patch_engines(monkeypatch, binary: Path) -> None:
    def transcribe(wav, lang):
        media.run_cmd([binary, "gigaam", wav])
        return WORDS

    monkeypatch.setattr(fluid, "BINARY", binary)
    monkeypatch.setattr(gigaam, "transcribe", transcribe)


def _assert_processes_are_gone(folder: Path) -> None:
    for path in folder.glob("*.pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)


def test_recognition_and_diarization_overlap(monkeypatch, tmp_path):
    _patch_engines(monkeypatch, _engine_script(tmp_path))
    transcript = _transcribe_mono(tmp_path / "audio.wav", OPTS)
    assert transcript.words == WORDS and transcript.speakers == 2
    assert transcript.diarization.status == "success" and transcript.asr_s > 0


def test_diarization_reports_its_own_time(monkeypatch, tmp_path):
    def slow_asr(wav, lang):
        time.sleep(0.6)
        return WORDS

    binary = tmp_path / "engine"
    binary.write_text(
        '#!/bin/sh\nsleep 0.2\nfor last; do :; done\necho \'{"segments": []}\' > "$last"\n'
    )
    binary.chmod(0o700)
    monkeypatch.setattr(fluid, "BINARY", binary)
    monkeypatch.setattr(gigaam, "transcribe", slow_asr)
    assert 0.2 <= _transcribe_mono(tmp_path / "a.wav", OPTS).diarization.elapsed_s < 0.6


def test_asr_failure_stops_diarization_and_cleans_temporary_files(monkeypatch, tmp_path):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    _patch_engines(monkeypatch, _engine_script(tmp_path))
    with pytest.raises(RunError, match="ASR failed"):
        _transcribe_mono(tmp_path / "asr-error.wav", OPTS)
    assert not (tmp_path / "diar-finished").exists()
    assert not list(tmp_path.glob("engine_*"))
    _assert_processes_are_gone(tmp_path)


def test_interrupt_reaps_both_processes_and_removes_temporary_files(tmp_path):
    binary = _engine_script(tmp_path)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); from pathlib import Path; "
        "from transcribe import fluid, gigaam, media, run; "
        "fluid.BINARY = Path(sys.argv[2]); "
        "gigaam.transcribe = lambda w, l: media.run_cmd([fluid.BINARY, 'gigaam', w]); "
        "run._transcribe_mono(Path(sys.argv[3]), run.RunOptions(asr=run.Asr('gigaam')))"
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
            assert not list(tmp_path.glob("engine_*"))
            _assert_processes_are_gone(tmp_path)
        finally:
            if driver.poll() is None:
                driver.kill()
                driver.wait()
            for path in tmp_path.glob("*.pid"):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(path.read_text()), signal.SIGKILL)
