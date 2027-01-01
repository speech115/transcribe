import shutil
from pathlib import Path

import pytest

from transcribe import RunError, media
from transcribe.media import LocalFile, YouTube, parse_source, prepare

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
RATE = 16000


def _tone(seconds, level=6000):
    return [level if (i // 8) % 2 == 0 else -level for i in range(RATE * seconds)]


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


def test_youtube_audio_is_downloaded_once_and_never_split(monkeypatch, tmp_path, write_wav):
    ready, cmds = write_wav("ready.wav"), []

    def fake_run(cmd):
        cmds.append([str(part) for part in cmd])
        target = tmp_path / "yt_audio.webm" if cmd[0] == "yt-dlp" else cmd[-1]
        shutil.copy(ready, target)
        return "A real title\n"

    monkeypatch.setattr(media, "run_cmd", fake_run)
    source = parse_source("https://youtu.be/id?list=PL1")
    assert source == YouTube("https://youtu.be/id?list=PL1")
    result = prepare(source, tmp_path, "auto", denoise=False)
    assert [cmd[0] for cmd in cmds] == ["yt-dlp", "ffmpeg"] and "--no-playlist" in cmds[0]
    assert (result.title, result.duration, len(result.tracks)) == ("A real title", 1.0, 1)


@needs_ffmpeg
@pytest.mark.parametrize(
    ("right", "tracks"),
    [(_tone(2) + [0] * RATE * 2, 2), ([0] * RATE * 2 + _tone(2), 1), ([0] * RATE * 4, 1)],
    ids=["takes turns", "same side", "one channel silent"],
)
def test_only_a_call_with_one_person_per_channel_is_split(write_wav, tmp_path, right, tracks):
    left = [0] * RATE * 2 + _tone(2)
    source = LocalFile(write_wav("call.wav", left, right))
    assert len(prepare(source, tmp_path, "auto", denoise=True).tracks) == tracks
    assert len(prepare(source, tmp_path, "mono", denoise=False).tracks) == 1


@needs_ffmpeg
def test_call_with_long_opening_monologue_is_split(write_wav, tmp_path):
    speaks_left = [i < RATE * 45 or (i // (RATE * 5)) % 2 == 0 for i in range(RATE * 120)]
    tone = _tone(120)
    left = [s if on else 0 for s, on in zip(tone, speaks_left, strict=True)]
    right = [0 if on else s for s, on in zip(tone, speaks_left, strict=True)]
    source = LocalFile(write_wav("call.wav", left, right))
    assert len(prepare(source, tmp_path, "auto", denoise=False).tracks) == 2


@needs_ffmpeg
def test_forced_split_needs_two_channels(write_wav, tmp_path):
    with pytest.raises(RunError, match="2-канальное стерео"):
        prepare(LocalFile(write_wav("mono.wav")), tmp_path, "split", denoise=False)


def test_missing_program_and_failed_command_are_run_errors():
    with pytest.raises(RunError, match="no-such-program"):
        media.run_cmd(["no-such-program"])
    with pytest.raises(RunError, match="sh: boom"):
        media.run_cmd(["sh", "-c", "echo boom >&2; exit 3"])
    assert Path(media.run_cmd(["pwd"]).strip()) == Path.cwd()
