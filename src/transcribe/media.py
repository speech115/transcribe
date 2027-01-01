import subprocess
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from . import RunError, parsing

RATE = 16000


class Media(NamedTuple):
    path: Path
    title: str
    audio: Path
    duration: float


def run_cmd(cmd: Sequence[str | Path]) -> str:
    name = Path(cmd[0]).name
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=False)
    except OSError as exc:
        raise RunError(f"{name}: {exc}") from exc
    if done.returncode:
        raise RunError(f"{name}: {(done.stderr or done.stdout).strip()}")
    return done.stdout


def prepare(source: str, workdir: Path) -> Media:
    """Mono 16 kHz audio of a local file or a link."""
    path = _download(source, workdir) if "://" in source else Path(source).expanduser().resolve()
    audio = workdir / "audio_16k.wav"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ar", str(RATE), "-ac", "1", audio]
    run_cmd(cmd)
    with wave.open(str(audio), "rb") as wf:
        return Media(path, path.stem, audio, wf.getnframes() / RATE)


def _download(url: str, workdir: Path) -> Path:
    cmd = ["yt-dlp", "--no-playlist", "--playlist-items", "1", "--no-simulate"]
    cmd += ["--print", "after_move:filepath", "-f", "bestaudio"]
    out = run_cmd([*cmd, "-o", workdir / "%(title).200B.%(ext)s", "--", url])
    with parsing("yt-dlp"):
        return Path(out.splitlines()[-1])
