from __future__ import annotations

import subprocess
import tempfile
import time
import wave
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

from . import RunError

RATE = 16000


@dataclass(frozen=True, slots=True)
class LocalFile:
    path: Path


@dataclass(frozen=True, slots=True)
class YouTube:
    url: str


type Source = LocalFile | YouTube


@dataclass(frozen=True, slots=True)
class Media:
    title: str
    audio: Path
    duration: float
    started: float  # time.perf_counter() before the download
    prep_s: float


def _log() -> IO[str]:
    return tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")


@contextmanager
def spawn(cmd: Sequence[str | Path]) -> Generator[Callable[[], str]]:
    """Run a command in the background; the yielded function waits for it and returns its stdout.

    Leaving the block kills the command if it is still running.
    """
    name = Path(cmd[0]).name
    with _log() as out, _log() as err:
        try:
            proc = subprocess.Popen(cmd, stdout=out, stderr=err)
        except OSError as exc:
            raise RunError(f"{name}: {exc}") from exc

        def finish() -> str:
            code = proc.wait()
            out.seek(0)
            err.seek(0)
            text = out.read()
            if code:
                raise RunError(f"{name}: {(err.read() or text).strip() or f'код {code}'}")
            return text

        try:
            yield finish
        finally:
            proc.kill()
            proc.wait()


def run_cmd(cmd: Sequence[str | Path]) -> str:
    with spawn(cmd) as finish:
        return finish()


def parse_source(raw: str) -> Source:
    if "://" not in raw:
        if not (path := Path(raw)).is_file():
            raise RunError(f"файл не найден: {raw}")
        return LocalFile(path.resolve())
    url = urlsplit(raw)
    host = url.hostname or ""
    is_youtube = host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com")
    if url.scheme not in ("http", "https") or not is_youtube:
        raise RunError("поддерживаются локальные файлы и YouTube-ссылки")
    if url.path.rstrip("/") == "/playlist":
        raise RunError("плейлисты не поддерживаются; укажите ссылку на видео")
    return YouTube(raw)


def prepare(source: Source, workdir: Path) -> Media:
    started = time.perf_counter()
    match source:
        case LocalFile(path):
            title = path.stem
        case YouTube(url):
            path, title = _download(url, workdir)
    downloaded = time.perf_counter()
    audio = _extract(path, workdir / "audio_16k.wav")
    with wave.open(str(audio), "rb") as wf:
        duration = wf.getnframes() / wf.getframerate()
    return Media(title, audio, duration, started, time.perf_counter() - downloaded)


def _download(url: str, workdir: Path) -> tuple[Path, str]:
    cmd = ["yt-dlp", "--no-playlist", "--no-simulate", "--print", "after_move:%(title)s"]
    out = run_cmd([*cmd, "-f", "bestaudio", "-o", workdir / "yt_audio.%(ext)s", url])
    files = list(workdir.glob("yt_audio.*"))
    if not files:
        raise RunError("yt-dlp не скачал аудио")
    return files[0], (out.strip().splitlines() or ["youtube"])[-1].strip()


def _extract(src: Path, out: Path) -> Path:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", str(RATE), "-ac", "1", out]
    run_cmd(cmd)
    return out
