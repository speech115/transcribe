import wave
from array import array

import pytest


def words(*items):
    return [{"start": start, "end": end, "text": text} for start, end, text in items]


@pytest.fixture(autouse=True)
def config(monkeypatch, tmp_path):
    """Keep the developer's own vocabulary and voiceprints out of the tests."""
    monkeypatch.setenv("TRANSCRIBE_CONFIG", str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    return tmp_path / "config"


@pytest.fixture
def write_wav(tmp_path):
    def write(name, *channels, rate=16000):
        """One second of silence when no channels are given."""
        columns = channels or ([0] * rate,)
        frames = array("h", [sample for frame in zip(*columns, strict=True) for sample in frame])
        with wave.open(str(tmp_path / name), "wb") as wf:
            wf.setparams((len(columns), 2, rate, 0, "NONE", ""))
            wf.writeframes(frames.tobytes())
        return tmp_path / name

    return write
