import shutil
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import pytest

from transcribe.run import ARTIFACT_NAMES

FORBIDDEN_MEDIA_SUFFIXES = frozenset(
    {
        ".wav",
        ".m4a",
        ".mp3",
        ".mp4",
        ".mkv",
        ".webm",
        ".ogg",
        ".flac",
        ".mov",
        ".aac",
        ".opus",
    }
)


def find_forbidden_repo_paths(paths) -> list[str]:
    forbidden = []
    for raw in paths:
        name = Path(raw).name
        if (
            name in ARTIFACT_NAMES
            or fnmatch(name, "engine_*.json")
            or Path(raw).suffix.lower() in FORBIDDEN_MEDIA_SUFFIXES
        ):
            forbidden.append(str(raw))
    return forbidden


def test_forbidden_repo_paths_rejects_media_artifacts_and_engine_json():
    bad = find_forbidden_repo_paths(
        [
            "call.m4a",
            "sub/transcript.md",
            "engine_asr_123.json",
            "src/transcribe/run.py",
            "vendor/fluidaudiocli",
            "skills/transcribe/SKILL.md",
        ]
    )
    assert bad == ["call.m4a", "sub/transcript.md", "engine_asr_123.json"]


def test_tracked_repo_has_no_media_transcripts_or_engine_json():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists() or not shutil.which("git"):
        pytest.skip("git repository metadata unavailable")
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    tracked = [line for line in proc.stdout.splitlines() if line]
    assert find_forbidden_repo_paths(tracked) == []
