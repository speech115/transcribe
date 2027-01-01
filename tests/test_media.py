import shutil
import wave
from array import array

import pytest

from transcribe import RunError, media
from transcribe.media import prepare


def test_linked_audio_is_downloaded_without_its_playlist(monkeypatch, tmp_path, write_wav):
    ready, cmds = write_wav("ready.wav"), []

    def fake_run(cmd):
        cmds.append(cmd)
        if cmd[0] == "yt-dlp":
            return f"{tmp_path}/A real title.webm\n"
        shutil.copy(ready, cmd[-1])
        return ""

    monkeypatch.setattr(media, "run_cmd", fake_run)
    result = prepare("https://youtu.be/id?list=PL1", tmp_path)
    assert (result.title, result.duration) == ("A real title", 1.0)
    download, convert = cmds
    assert "--no-playlist" in download and download[-2:] == ["--", "https://youtu.be/id?list=PL1"]
    assert download[download.index("--playlist-items") + 1] == "1"
    assert tmp_path / "A real title.webm" in convert


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_stereo_is_mixed_down_to_mono(write_wav, tmp_path):
    source = write_wav("call.wav", [8000] * 48000, [0] * 48000, rate=48000)
    with wave.open(str(prepare(str(source), tmp_path).audio), "rb") as wf:
        assert wf.getparams()[:4] == (1, 2, 16000, 16000)
        assert array("h", wf.readframes(16000))[8000] == pytest.approx(4000, abs=5)
    with pytest.raises(RunError, match=r"missing\.wav"):
        prepare("missing.wav", tmp_path)


def test_missing_program_and_failed_command_are_run_errors():
    with pytest.raises(RunError, match="no-such-program"):
        media.run_cmd(["no-such-program"])
    with pytest.raises(RunError, match="sh: boom"):
        media.run_cmd(["sh", "-c", "echo boom >&2; exit 3"])
    assert media.run_cmd(["echo", "ok"]) == "ok\n"
