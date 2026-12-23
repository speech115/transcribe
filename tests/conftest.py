from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the developer's own vocabulary and voiceprints out of the tests."""
    monkeypatch.setenv("TRANSCRIBE_VOCAB", str(tmp_path / "no-vocab.txt"))
    monkeypatch.setenv("TRANSCRIBE_VOICES", str(tmp_path / "no-voices.json"))
