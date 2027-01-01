import shutil
import wave
from array import array

import pytest

from transcribe import RunError, media
from transcribe.media import LocalFile, parse_source, prepare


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


def test_youtube_audio_is_downloaded_without_its_playlist(monkeypatch, tmp_path, write_wav):
    ready, cmds = write_wav("ready.wav"), []

    def fake_run(cmd):
        cmds.append(cmd)
        shutil.copy(ready, tmp_path / "yt_audio.webm" if cmd[0] == "yt-dlp" else cmd[-1])
        return "A real title\n"

    monkeypatch.setattr(media, "run_cmd", fake_run)
    result = prepare(parse_source("https://youtu.be/id?list=PL1"), tmp_path)
    assert (result.title, result.duration) == ("A real title", 1.0)
    assert "--no-playlist" in cmds[0] and cmds[0][-1] == "https://youtu.be/id?list=PL1"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_stereo_is_mixed_down_to_mono(write_wav, tmp_path):
    source = LocalFile(write_wav("call.wav", [8000] * 48000, [0] * 48000, rate=48000))
    with wave.open(str(prepare(source, tmp_path).audio), "rb") as wf:
        assert wf.getparams()[:4] == (1, 2, 16000, 16000)
        assert array("h", wf.readframes(16000))[8000] == pytest.approx(4000, abs=5)


def test_missing_program_and_failed_command_are_run_errors():
    with pytest.raises(RunError, match="no-such-program"):
        media.run_cmd(["no-such-program"])
    with pytest.raises(RunError, match="sh: boom"):
        media.run_cmd(["sh", "-c", "echo boom >&2; exit 3"])
    assert media.run_cmd(["echo", "ok"]) == "ok\n"
