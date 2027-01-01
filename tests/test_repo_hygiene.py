import subprocess
from pathlib import Path

import pytest

from transcribe.artifacts import ARTIFACT_NAMES

ROOT = Path(__file__).resolve().parents[1]
MEDIA = set(".wav .m4a .mp3 .mp4 .mkv .webm .ogg .flac .mov .aac .opus".split())


def test_private_recordings_and_transcripts_are_not_tracked():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.check_output(["git", "-C", ROOT, "ls-files"], text=True)
    tracked = [Path(line) for line in listed.splitlines()]
    assert Path("src/transcribe/run.py") in tracked
    assert [p for p in tracked if p.suffix.lower() in MEDIA or p.name in ARTIFACT_NAMES] == []


def test_source_files_stay_short_enough_to_read_whole():
    files = (ROOT / "src/transcribe").glob("*.py")
    assert [path.name for path in files if len(path.read_text().splitlines()) > 300] == []
