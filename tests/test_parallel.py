import os
import sys

import pytest
from conftest import words

from transcribe import RunError, fluid, gigaam, media
from transcribe.run import RunOptions, _transcribe

ENGINE = """
import json, os, sys, time
from pathlib import Path
root, stage = Path(__file__).parent, sys.argv[1]
(root / f"{stage}.pid").write_text(str(os.getpid()))
other = root / ("process.pid" if stage == "gigaam" else "gigaam.pid")
deadline = time.monotonic() + 5
while not other.exists():
    if time.monotonic() > deadline:
        sys.exit("ASR and diarization did not overlap")
    time.sleep(0.01)
if Path(sys.argv[2]).stem == "asr-error":
    sys.exit("ASR failed") if stage == "gigaam" else time.sleep(30)
if stage == "process":
    spans = [(0, 0.5, "alice", 1), (0.5, 1, "bob", 1)]
    keys = "startTimeSeconds", "endTimeSeconds", "speakerId", "qualityScore"
    Path(sys.argv[-1]).write_text(json.dumps({"segments": [dict(zip(keys, s)) for s in spans]}))
"""


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """Recognition and diarization as processes that wait for each other to start."""
    binary = tmp_path / "engine"
    binary.write_text(f"#!{sys.executable}\n{ENGINE}")
    binary.chmod(0o700)

    def transcribe(wav, lang):
        media.run_cmd([binary, "gigaam", wav])
        return words((0.0, 1.0, "привет"))

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(fluid, "BINARY", binary)
    monkeypatch.setattr(gigaam, "transcribe", transcribe)


def test_recognition_and_diarization_overlap(engine, tmp_path):
    transcript = _transcribe(tmp_path / "audio.wav", RunOptions(lang="ru"))
    assert transcript.speakers == 2 and transcript.diarization.error is None


def test_asr_failure_stops_diarization_and_cleans_temporary_files(engine, tmp_path):
    with pytest.raises(RunError, match="ASR failed"):
        _transcribe(tmp_path / "asr-error.wav", RunOptions(lang="ru"))
    assert not list(tmp_path.glob("engine_*"))
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "process.pid").read_text()), 0)
