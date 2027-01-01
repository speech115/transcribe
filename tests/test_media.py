import shutil
import wave
from array import array
from pathlib import Path

import pytest

from transcribe import RunError, media
from transcribe.media import LocalFile, YouTube, parse_source, prepare

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
RATE = 16000


@pytest.mark.parametrize(
    ("url", "error"),
    [
        ("https://example.org/youtube.com", "YouTube"),
        ("https://youtube.com.example.org/watch", "YouTube"),
        ("ftp://youtu.be/id", "YouTube"),
        ("https://www.youtube.com/playlist?list=PL1", "плейлисты"),
        ("missing.wav", "файл не найден"),
    ],
)
def test_bad_sources_are_rejected(url, error):
    with pytest.raises(RunError, match=error):
        parse_source(url)


def test_youtube_audio_is_downloaded_once(monkeypatch, tmp_path, write_wav):
    ready, cmds = write_wav("ready.wav"), []

    def fake_run(cmd):
        cmds.append([str(part) for part in cmd])
        target = tmp_path / "yt_audio.webm" if cmd[0] == "yt-dlp" else cmd[-1]
        shutil.copy(ready, target)
        return "A real title\n"

    monkeypatch.setattr(media, "run_cmd", fake_run)
    source = parse_source("https://youtu.be/id?list=PL1")
    assert source == YouTube("https://youtu.be/id?list=PL1")
    result = prepare(source, tmp_path)
    assert [cmd[0] for cmd in cmds] == ["yt-dlp", "ffmpeg"] and "--no-playlist" in cmds[0]
    assert (result.title, result.duration) == ("A real title", 1.0)


@needs_ffmpeg
def test_stereo_is_mixed_down_to_mono(write_wav, tmp_path):
    source = LocalFile(write_wav("call.wav", [8000] * 48000, [0] * 48000, rate=48000))
    result = prepare(source, tmp_path)
    with wave.open(str(result.audio), "rb") as wf:
        assert (wf.getnchannels(), wf.getframerate(), result.duration) == (1, RATE, 1.0)
        samples = array("h", wf.readframes(RATE))
    assert samples[RATE // 2] == pytest.approx(4000, abs=5)


def test_missing_program_and_failed_command_are_run_errors():
    with pytest.raises(RunError, match="no-such-program"):
        media.run_cmd(["no-such-program"])
    with pytest.raises(RunError, match="sh: boom"):
        media.run_cmd(["sh", "-c", "echo boom >&2; exit 3"])
    assert Path(media.run_cmd(["pwd"]).strip()) == Path.cwd()
