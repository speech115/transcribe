import wave
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

type WriteWav = Callable[..., Path]


@pytest.fixture(autouse=True)
def voices_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Keep the developer's own vocabulary and voiceprints out of the tests."""
    monkeypatch.setenv("TRANSCRIBE_VOCAB", str(tmp_path / "no-vocab.txt"))
    monkeypatch.setenv("TRANSCRIBE_VOICES", str(tmp_path / "voices.json"))
    return tmp_path / "voices.json"


@pytest.fixture
def write_wav(tmp_path: Path) -> WriteWav:
    def write(name: str, *channels: Sequence[int], rate: int = 16000) -> Path:
        """One second of silence when no channels are given."""
        columns = channels or ([0] * rate,)
        frames = array("h", [sample for frame in zip(*columns, strict=True) for sample in frame])
        with wave.open(str(tmp_path / name), "wb") as wf:
            wf.setparams((len(columns), 2, rate, 0, "NONE", ""))
            wf.writeframes(frames.tobytes())
        return tmp_path / name

    return write
