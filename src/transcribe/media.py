from __future__ import annotations

import json
import math
import subprocess
import tempfile
import time
import wave
from array import array
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Literal
from urllib.parse import urlsplit

from . import RunError, parsing

Channels = Literal["auto", "mono", "split"]
RATE = 16000
DENOISE_FILTER = "highpass=f=75,afftdn,dynaudnorm"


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
    tracks: tuple[Path] | tuple[Path, Path]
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


def prepare(source: Source, workdir: Path, channels: Channels, *, denoise: bool) -> Media:
    started = time.perf_counter()
    match source:
        case LocalFile(path):
            title = path.stem
        case YouTube(url):
            path, title = _download(url, workdir)
            channels = "mono" if channels == "auto" else channels
    downloaded = time.perf_counter()
    tail = [DENOISE_FILTER] if denoise else []
    if channels != "mono" and _should_split(path, channels, workdir):
        tracks = (
            _extract(path, workdir / "ch0.wav", ["pan=mono|c0=c0", *tail]),
            _extract(path, workdir / "ch1.wav", ["pan=mono|c0=c1", *tail]),
        )
    else:
        tracks = (_extract(path, workdir / "audio_16k.wav", tail),)
    with wave.open(str(tracks[0]), "rb") as wf:
        duration = wf.getnframes() / wf.getframerate()
    return Media(title, tracks, duration, started, time.perf_counter() - downloaded)


def _download(url: str, workdir: Path) -> tuple[Path, str]:
    cmd = ["yt-dlp", "--no-playlist", "--no-simulate", "--print", "after_move:%(title)s"]
    out = run_cmd([*cmd, "-f", "bestaudio", "-o", workdir / "yt_audio.%(ext)s", url])
    files = list(workdir.glob("yt_audio.*"))
    if not files:
        raise RunError("yt-dlp не скачал аудио")
    return files[0], (out.strip().splitlines() or ["youtube"])[-1].strip()


def _extract(src: Path, out: Path, filters: Sequence[str]) -> Path:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", ",".join(filters) or "anull"]
    run_cmd([*cmd, "-ar", str(RATE), "-ac", "1", out])
    return out


def _should_split(src: Path, channels: Channels, workdir: Path) -> bool:
    entries = "stream=channels:format=duration"
    cmd = ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", entries]
    with parsing(f"ffprobe {src.name}"):
        info: Any = json.loads(run_cmd([*cmd, "-of", "json", src]))
        stereo = [s["channels"] for s in info["streams"]] == [2]
        duration = float(info["format"].get("duration", 0))
    if channels == "split":
        if not stereo:
            raise RunError("--channels split требует 2-канальное стерео-аудио")
        return True
    return stereo and _is_independent_stereo(_stereo_sample(src, workdir / "probe.wav", duration))


def _stereo_sample(src: Path, out: Path, duration: float) -> Path:
    """Sample the whole recording: calls often open with a one-sided monologue."""
    windows, length = 12, 5.0
    spans = [(0.0, windows * length)]
    if duration > windows * length:
        spans = [(i * (duration - length) / (windows - 1), length) for i in range(windows)]
    cmd: list[str | Path] = ["ffmpeg", "-y", "-loglevel", "error"]
    for start, seconds in spans:
        cmd += ["-ss", f"{start:.3f}", "-t", str(seconds), "-i", src]
    pads = "".join(f"[{i}:a:0]" for i in range(len(spans)))
    cmd += ["-filter_complex", f"{pads}concat=n={len(spans)}:v=0:a=1"]
    run_cmd([*cmd, "-ar", str(RATE), "-ac", "2", out])
    return out


def _is_independent_stereo(wav: Path) -> bool:
    """Two people on two channels: uncorrelated sound, and each side speaks alone at times."""
    with wave.open(str(wav), "rb") as wf:
        pcm = array("h", wf.readframes(wf.getnframes()))
    left, right, size = pcm[::2], pcm[1::2], RATE // 10
    frames: list[tuple[float, float, float]] = []
    for i in range(0, len(left) - size + 1, size):
        a, b = left[i : i + size], right[i : i + size]
        energy = math.sumprod(a, a), math.sumprod(b, b), math.sumprod(a, b)
        if max(energy[:2]) > 400**2 * size:
            frames.append(energy)
    if len(frames) < 4:
        return False
    total_a, total_b, cross = (sum(column) for column in zip(*frames, strict=True))
    alone_a = sum(a > 9 * b for a, b, _ in frames)
    alone_b = sum(b > 9 * a for a, b, _ in frames)
    uncorrelated = cross**2 < 0.25**2 * total_a * total_b
    return uncorrelated and min(alone_a, alone_b) >= 0.05 * len(frames)
