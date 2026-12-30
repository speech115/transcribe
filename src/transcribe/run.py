from __future__ import annotations

import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from array import array
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from threading import Event
from typing import Any, Literal, NoReturn, TypeAlias, TypedDict, cast
from urllib.parse import urlsplit

from . import RunError as RunError
from . import WordTiming as WordTiming
from .vocab import (
    VocabEntry,
    apply_vocab_to_words,
    default_vocab_path,
    load_vocab,
)
from .voices import (
    VoiceStore,
    default_voices_path,
    extract_speaker_embeddings,
    load_voice_store,
    match_speakers,
    merge_same_voice,
    upsert_voice,
)

AsrEngineName: TypeAlias = Literal["auto", "gigaam", "parakeet"]
ChannelMode: TypeAlias = Literal["auto", "mono", "split"]
SubtitleFormat: TypeAlias = Literal["srt", "vtt"]
StageName: TypeAlias = Literal["preparing", "asr", "diar", "writing"]
StageCallback: TypeAlias = Callable[[StageName], None]


@dataclass(frozen=True, slots=True)
class SpeakerRange:
    min_speakers: int | None = None
    max_speakers: int | None = None


SpeakerSpec: TypeAlias = Literal["off", "auto"] | int | SpeakerRange
SpeakerSegment: TypeAlias = tuple[float, float, str, float]
DiarInput: TypeAlias = SpeakerSegment | tuple[float, float, str]
DetectedLang: TypeAlias = Literal["ru", "en", "mixed", "auto"]

ASR_ENGINES: tuple[AsrEngineName, ...] = ("auto", "gigaam", "parakeet")
CHANNELS: tuple[ChannelMode, ...] = ("auto", "mono", "split")
LATIN_RETRY_MAX_S = 2.0
DENOISE_FILTER = "highpass=f=75,afftdn,dynaudnorm"
ARTIFACT_NAMES = (
    "transcript.md",
    "transcript.json",
    "manifest.json",
    "transcript.srt",
    "transcript.vtt",
)
_REPO_FLUID = Path(__file__).resolve().parents[2] / "vendor/fluidaudiocli"
FLUID = (
    _REPO_FLUID
    if _REPO_FLUID.exists()
    else Path(sys.prefix) / "share/transcribe/vendor/fluidaudiocli"
)
GIGAAM_INT8_CACHE_ROOT = Path.home() / ".cache/transcribe/gigaam-int8"
GIGAAM_REPO, GIGAAM_VAD_REPO = "aystream/GigaAM-Multilingual-v2-mlx", "aystream/GigaAM-VAD-mlx"
GIGAAM_LANGS = frozenset(
    (
        "ru",
        "en",
        "kk",
        "ky",
        "uz",
        "be",
        "fr",
        "es",
        "ba",
        "ka",
        "hy",
        "ro",
        "tk",
        "az",
        "tg",
        "de",
        "it",
        "nl",
        "pl",
        "pt",
        "tt",
    )
)
_gigaam_cache: list[tuple[Any, Any, Any]] = []
_EN_STOPWORDS = frozenset(
    [
        "the",
        "be",
        "to",
        "of",
        "and",
        "a",
        "in",
        "that",
        "have",
        "i",
        "it",
        "for",
        "not",
        "on",
        "with",
        "he",
        "as",
        "you",
        "do",
        "at",
        "this",
        "but",
        "his",
        "by",
        "from",
        "they",
        "we",
        "say",
        "her",
        "she",
        "or",
        "an",
        "will",
        "my",
        "one",
        "all",
        "would",
        "there",
        "their",
        "what",
        "so",
        "up",
        "out",
        "if",
        "about",
        "who",
        "get",
        "which",
        "go",
        "me",
        "is",
        "are",
        "was",
        "were",
        "can",
        "your",
        "has",
        "had",
        "no",
        "yes",
    ]
)


def assert_never(value: NoReturn) -> NoReturn:
    raise AssertionError(f"Unexpected variant: {value!r}")


class _TurnOpt(TypedDict, total=False):
    overlap: list[str]


class Turn(_TurnOpt):
    speaker: str | None
    start: float
    end: float
    text: str


@dataclass(frozen=True, slots=True)
class AutoProbe:
    kind: Literal["auto_probe"] = "auto_probe"


@dataclass(frozen=True, slots=True)
class GigaAm:
    kind: Literal["gigaam"] = "gigaam"
    lang: str = "auto"


@dataclass(frozen=True, slots=True)
class Parakeet:
    kind: Literal["parakeet"] = "parakeet"
    lang: str = "auto"


AsrTarget: TypeAlias = GigaAm | Parakeet
AsrPlan: TypeAlias = AutoProbe | AsrTarget


@dataclass(frozen=True, slots=True)
class DiarSkipped:
    status: Literal["skipped"] = "skipped"


@dataclass(frozen=True, slots=True)
class DiarOk:
    status: Literal["success"] = "success"
    segments: tuple[SpeakerSegment, ...] = ()
    speakers: int = 1
    elapsed_s: float = 0.0
    embeddings: tuple[tuple[str, tuple[float, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class DiarFailed:
    status: Literal["failed"] = "failed"
    error: str = ""
    elapsed_s: float = 0.0
    segments: tuple[SpeakerSegment, ...] = ()
    speakers: int = 1
    embeddings: tuple[tuple[str, tuple[float, ...]], ...] = ()


DiarOutcome: TypeAlias = DiarSkipped | DiarOk | DiarFailed


@dataclass(frozen=True, slots=True)
class LocalFile:
    kind: Literal["file"] = "file"
    path: Path = Path()


@dataclass(frozen=True, slots=True)
class YouTubeUrl:
    kind: Literal["youtube"] = "youtube"
    url: str = ""


MediaSource: TypeAlias = LocalFile | YouTubeUrl


@dataclass(frozen=True, slots=True)
class RunOptions:
    speakers: str = "auto"
    lang: str = "auto"
    asr_engine: str = "auto"
    formats: str | Iterable[str] | None = ()
    overwrite: bool = False
    vocab: Path | None = None
    no_vocab: bool = False
    voices: bool = True
    channels: ChannelMode = "auto"
    denoise: bool = False


@dataclass(frozen=True, slots=True)
class PreparedAudio:
    left_wav: Path
    right_wav: Path | None
    title: str
    prep_s: float
    duration: float


@dataclass(frozen=True, slots=True)
class RunResult:
    out_dir: Path
    transcript_md: Path
    transcript_json: Path
    manifest: Path
    speakers: int
    duration_s: float
    language: str
    subtitle_paths: tuple[Path, ...] = ()
    diar_error: str | None = None


AsrData: TypeAlias = tuple[tuple[WordTiming, ...], AsrTarget, DiarOutcome, str, float]


def default_out_root() -> Path:
    if env_root := os.environ.get("TRANSCRIBE_OUT_ROOT", "").strip():
        return Path(env_root).expanduser()
    cfg = Path.home() / ".config/transcribe/out_root"
    try:
        if cfg.is_file() and (val := cfg.read_text(encoding="utf-8").strip()):
            return Path(val).expanduser()
    except OSError:
        pass
    return Path.home() / "Downloads/transcripts"


def safe_folder_name(name: str, fallback: str = "transcript") -> str:
    clean = re.sub(r"[\x00-\x1f/:]+", " - ", name or "")
    return re.sub(r"\s+", " ", clean).strip(" .-_")[:180] or fallback


def unique_dir(path: Path) -> Path:
    idx = 2
    cand = path
    while cand.exists():
        cand, idx = path.parent / f"{path.name} ({idx})", idx + 1
    return cand


def format_duration(sec: float) -> str:
    h, rem = divmod(round(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def resolve_asr_plan(asr_engine: str, lang: str = "auto") -> AsrPlan:
    code = lang.strip().lower() or "auto"
    if asr_engine == "gigaam":
        return GigaAm(lang=code)
    if asr_engine == "parakeet":
        return Parakeet(lang=code)
    if asr_engine != "auto":
        raise RunError(f"неподдерживаемый движок ASR: {asr_engine}")
    if code == "auto":
        return AutoProbe()
    return GigaAm("gigaam", code) if code in GIGAAM_LANGS else Parakeet("parakeet", code)


def parse_speakers(value: str) -> SpeakerSpec:
    if value in ("off", "auto"):
        return value
    if re.fullmatch(r"[1-9][0-9]{0,8}", value):
        return int(value)
    if m := re.fullmatch(r"([1-9][0-9]{0,8})-([1-9][0-9]{0,8})", value):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi:
            return lo if lo == hi else SpeakerRange(lo, hi)
    if m := re.fullmatch(r"([1-9][0-9]{0,8})\+", value):
        return SpeakerRange(int(m.group(1)), None)
    raise RunError("--speakers: укажите auto, off, число N или диапазон (2-4, 2+)")


def normalize_formats(formats: str | Iterable[str] | None) -> tuple[SubtitleFormat, ...]:
    items = () if formats is None else (formats.split(",") if isinstance(formats, str) else formats)
    norm = tuple(dict.fromkeys(str(f).strip().lower() for f in items if str(f).strip()))
    if bad := [f for f in norm if f not in ("srt", "vtt")]:
        raise RunError(f"unsupported subtitle format: {', '.join(bad)}")
    return tuple("srt" if f == "srt" else "vtt" for f in norm)


def parse_source(raw: str | Path) -> MediaSource:
    text = str(raw)
    if "://" in text:
        url = urlsplit(text)
        host = url.hostname or ""
        if url.scheme not in ("http", "https") or not (
            host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com")
        ):
            raise RunError("поддерживаются локальные файлы и YouTube-ссылки")
        if url.path.rstrip("/") == "/playlist":
            raise RunError("плейлисты не поддерживаются; укажите ссылку на видео")
        return YouTubeUrl(url=text)
    if not (path := Path(raw)).is_file():
        raise RunError(f"файл не найден: {raw}")
    return LocalFile(path=path.resolve())


def is_wav16k_mono_pcm(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return (wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getcomptype()) == (
                1,
                2,
                16000,
                "NONE",
            )
    except (OSError, EOFError, wave.Error):
        return False


def detect_language(text: str) -> DetectedLang:
    cyr, lat = len(re.findall(r"[А-Яа-яЁё]", text)), len(re.findall(r"[A-Za-z]", text))
    if (total := cyr + lat) < 20:
        return "auto"
    if cyr / total >= 0.2 and lat / total >= 0.2:
        return "mixed"
    if cyr / total >= 0.50 or (cyr >= 15 and cyr / total >= 0.20):
        return "ru"
    words, diac = re.findall(r"[a-z]+", text.lower()), len(re.findall(r"[À-ÖØ-öø-ÿĀ-ž]", text))
    is_en = (
        len(words) >= 8
        and diac / max(lat, 1) < 0.02
        and sum(w in _EN_STOPWORDS for w in words) / len(words) >= 0.20
    )
    return "en" if (cyr / total < 0.05 and is_en) else "auto"


def _hf_snapshot(repo_id: str) -> str:
    hub = importlib.import_module("huggingface_hub")
    try:
        return str(hub.snapshot_download(repo_id, local_files_only=True))
    except Exception:
        return str(hub.snapshot_download(repo_id))


@contextmanager
def _gigaam_errors(action: str) -> Generator[None, None, None]:
    try:
        yield
    except RunError:
        raise
    except Exception as exc:
        raise RunError(f"gigaam-mlx ошибка {action}: {exc}") from exc


GIGAAM_INT8_WEIGHTS = "weights_int8_gs32_fp32.safetensors"
LOG_MEL_FLOOR = math.log(1e-9)


def _patch_zapformer_left_pad(model: Any, zap: Any, mx: Any) -> None:
    """Replace conv1 temporal 0.0 left-pad (log(1.0) impulse) with log-mel silence floor."""
    embed = getattr(getattr(model, "encoder", None), "encoder_embed", None)
    if embed is None or not hasattr(embed, "conv1"):
        return

    def patched_call(self: Any, x: Any, lengths: Any = None) -> tuple[Any, Any]:
        if lengths is None:
            x = mx.expand_dims(x, axis=-1)
            x = self._act(
                self.conv1(
                    mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)], constant_values=LOG_MEL_FLOOR)
                )
            )
            x = self._act(self.conv2(x))
            x = self._act(self.conv3(x))
            x = self.convnext(x)
            x = self._flatten_nhwc(x)
            return self.out(x), x.shape[1]
        cur_len = mx.maximum(lengths.astype(mx.int32), 0)
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = mx.expand_dims(x * valid[..., None].astype(x.dtype), axis=-1)
        x = self._act(
            self.conv1(mx.pad(x, [(0, 0), (2, 0), (1, 1), (0, 0)], constant_values=LOG_MEL_FLOOR))
        )
        x = x * valid[:, :, None, None].astype(x.dtype)
        x = self._act(self.conv2(x))
        cur_len = (cur_len + 1) // 2
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = x * valid[:, :, None, None].astype(x.dtype)
        x = self._act(self.conv3(x))
        cur_len = (cur_len + 1) // 2
        valid = mx.arange(x.shape[1])[None, :] < cur_len[:, None]
        x = x * valid[:, :, None, None].astype(x.dtype)
        x = self.convnext(x)
        x = self._flatten_nhwc(x)
        return self.out(x) * valid[..., None].astype(x.dtype), cur_len

    embed.__class__ = type(
        "FloorPaddedZapformerFrontend", (zap.ZapformerFrontend,), {"__call__": patched_call}
    )


def _ru_language_hint(model: Any, mx: Any) -> str:
    """Avoid double-mixing ru-en when weights already blend slot 0 (auto) and slot 1 (ru)."""
    lang_emb = getattr(model, "language_embedding", None)
    weight = getattr(lang_emb, "weight", None)
    if (
        weight is not None
        and getattr(weight, "shape", (0,))[0] >= 2
        and bool(mx.allclose(weight[0], weight[1], atol=1e-4).item())
    ):
        return "ru"
    return "ru-en"


def _load_gigaam() -> tuple[Any, Any, Any]:
    if _gigaam_cache:
        return _gigaam_cache[0]
    try:
        mx = importlib.import_module("mlx.core")
        nn = importlib.import_module("mlx.nn")
        spm = importlib.import_module("sentencepiece")
        gigaam = importlib.import_module("gigaam_mlx")
        zap = importlib.import_module("gigaam_mlx.zapformer")
        tree_flatten = importlib.import_module("mlx.utils").tree_flatten
    except ImportError as exc:
        raise RunError(f"gigaam-mlx не установлен: {exc}; переустановите CLI") from exc
    mx.set_cache_limit(256 * 1024 * 1024)
    target = GIGAAM_INT8_CACHE_ROOT / "multilingual_v2"

    def pred(path: str, mod: Any) -> bool:
        w = int(mod.weight.shape[-1]) if isinstance(mod, nn.Linear) else 0
        return (
            w >= 256 and w % 32 == 0 and not any(k in path for k in ("language", "head", "joint"))
        )

    if not all(
        (target / n).is_file() and (target / n).stat().st_size > 0
        for n in (GIGAAM_INT8_WEIGHTS, "tokenizer.model", "config.json")
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".gigaam-", dir=target.parent) as tmp_dir:
            staged, src = Path(tmp_dir) / "out", Path(_hf_snapshot(GIGAAM_REPO))
            staged.mkdir()
            fp32, _ = gigaam.load_model("multilingual_v2", repo_id=str(src), dtype="float32")
            nn.quantize(fp32, group_size=32, bits=8, class_predicate=pred)
            mx.eval(fp32.parameters())
            mx.save_safetensors(
                str(staged / GIGAAM_INT8_WEIGHTS), dict(tree_flatten(fp32.parameters()))
            )
            for n in ("tokenizer.model", "config.json"):
                shutil.copy2(src / n, staged / n)
            shutil.rmtree(target, ignore_errors=True)
            os.replace(staged, target)
            mx.clear_cache()

    model = zap.GigaAMMultilingualV2MLX()
    nn.quantize(model, group_size=32, bits=8, class_predicate=pred)
    model.load_weights(str(target / GIGAAM_INT8_WEIGHTS))
    _patch_zapformer_left_pad(model, zap, mx)
    model.eval()
    _gigaam_cache.append(
        (
            model,
            spm.SentencePieceProcessor(model_file=str(target / "tokenizer.model")),
            gigaam.load_vad_model(repo_id=_hf_snapshot(GIGAAM_VAD_REPO)),
        )
    )
    return _gigaam_cache[0]


def _slot_rms(wf: wave.Wave_read, pos: int, frames: int) -> float:
    wf.setpos(pos)
    pcm = array("h", wf.readframes(frames))
    if sys.byteorder != "little":
        pcm.byteswap()
    return math.sqrt(sum(s * s for s in pcm) / len(pcm)) if pcm else 0.0


def _select_probe_offsets(wav: Path, win_sec: int = 8) -> tuple[int, ...]:
    if not is_wav16k_mono_pcm(wav):
        return ()
    with wave.open(str(wav), "rb") as wf:
        rate, nframes = wf.getframerate(), wf.getnframes()
        win = rate * win_sec
        if nframes <= win * 3:
            return ()
        lo = int(nframes * 0.05)
        hi = max(int(nframes * 0.95) - rate, lo + 1)
        span = max((hi - lo) // 3, 1)
        offsets: list[int] = []
        for i in range(3):
            seg_lo = lo + i * span
            seg_hi = hi if i == 2 else lo + (i + 1) * span
            step = max((seg_hi - seg_lo) // 6, 1)
            cands = [min(seg_lo + j * step, max(0, nframes - rate)) for j in range(6)]
            best = max(cands, key=lambda p: _slot_rms(wf, p, rate))
            if _slot_rms(wf, best, rate) < 50.0:
                best = round(nframes * (0.15, 0.5, 0.85)[i])
            offsets.append(max(0, min(nframes - win, best + rate // 2 - win // 2)))
        return tuple(dict.fromkeys(sorted(offsets)))


def _probe_language(wav: Path) -> DetectedLang:
    model, tok, _ = _load_gigaam()
    gigaam, mx = importlib.import_module("gigaam_mlx"), importlib.import_module("mlx.core")
    with tempfile.TemporaryDirectory(prefix="gigaam-probe-") as tmp_dir:
        probe_wav = wav
        if offsets := _select_probe_offsets(wav):
            probe_wav = Path(tmp_dir) / "probe.wav"
            with wave.open(str(wav), "rb") as wf, wave.open(str(probe_wav), "wb") as out:
                out.setparams(wf.getparams())
                win = wf.getframerate() * 8
                for pos in offsets:
                    wf.setpos(pos)
                    out.writeframes(wf.readframes(win))
        segs = gigaam.transcribe_file(
            str(probe_wav),
            model=model,
            tokenizer=tok,
            vad=False,
            batch_size=3,
            word_timestamps=False,
            language="auto",
            verbose=False,
        )
        mx.clear_cache()
    return detect_language(" ".join(str(s["text"]).strip() for s in segs))


def _is_short_latin(seg: dict[str, Any]) -> bool:
    text = str(seg["text"])
    return (
        seg["end"] - seg["start"] <= LATIN_RETRY_MAX_S
        and re.search(r"[A-Za-z]", text) is not None
        and re.search(r"[А-Яа-яЁё]", text) is None
    )


def _retry_as_russian(
    wav: Path, segs: list[dict[str, Any]], recognize: Callable[[Path, str], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """The ru-en hint makes the model hear short Russian replies and noise as "Yeah" or "Mm-hmm"."""
    if detect_language(" ".join(str(s["text"]) for s in segs)) != "ru":
        return segs
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="gigaam-retry-") as tmp_dir:
        clip = Path(tmp_dir) / "clip.wav"
        with wave.open(str(wav), "rb") as wf:
            rate = wf.getframerate()
            for seg in segs:
                if not _is_short_latin(seg):
                    out.append(seg)
                    continue
                start = float(seg["start"])
                wf.setpos(round(start * rate))
                with wave.open(str(clip), "wb") as part:
                    part.setparams(wf.getparams())
                    part.writeframes(wf.readframes(round((seg["end"] - start) * rate)))
                out += [
                    {
                        "words": [
                            {**w, "start": w["start"] + start, "end": w["end"] + start}
                            for w in s["words"]
                        ]
                    }
                    for s in recognize(clip, "ru")
                ]
    return out


def _run_gigaam(wav: Path, lang: str) -> tuple[WordTiming, ...]:
    with _gigaam_errors("распознавания"):
        model, tok, vad = _load_gigaam()
        gigaam, mx = importlib.import_module("gigaam_mlx"), importlib.import_module("mlx.core")

        def recognize(path: Path, language: str, vad: Any = False) -> list[dict[str, Any]]:
            return gigaam.transcribe_file(
                str(path),
                model=model,
                tokenizer=tok,
                vad=vad,
                batch_size=12,
                word_timestamps=True,
                language=language,
                verbose=False,
            )

        if lang == "ru":
            ru_hint = _ru_language_hint(model, mx)
            segs = _retry_as_russian(wav, recognize(wav, ru_hint, vad), recognize)
        else:
            segs = recognize(wav, lang, vad)
        mx.clear_cache()
    return _parse_words(
        (
            (w["start"], w["end"], w["text"])
            for s in segs
            for w in s.get("words", [])
            if isinstance(w.get("text"), str) and w["text"].strip()
        ),
        "words gigaam-mlx",
    )


def _run_cmd(cmd: list[str], label: str, cancel: Event | None = None) -> str:
    try:
        with subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        ) as proc:
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise RunError(f"{label}: обработка отменена")
                    try:
                        out, err = proc.communicate(timeout=None if cancel is None else 0.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                proc.kill()
                proc.communicate()
                raise
            if proc.returncode:
                raise RunError(f"{label}: {(err or out or '').strip() or f'код {proc.returncode}'}")
            return out
    except OSError as exc:
        raise RunError(f"{label}: {exc}") from exc


def _run_fluid(cmd: list[str], flag: str, cancel: Event | None = None) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="engine_", suffix=".json") as tmp:
        _run_cmd([*cmd, flag, tmp.name], "FluidAudio", cancel=cancel)
        try:
            data: object = json.loads(Path(tmp.name).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as exc:
            raise RunError(f"не удалось прочитать ответ движка: {exc}") from exc
    if not isinstance(data, dict):
        raise RunError("ответ движка не JSON-объект")
    return cast(dict[str, Any], data)


def run_diarization(
    binary: Path,
    wav: Path,
    speakers: Literal["auto"] | int | SpeakerRange,
    *,
    cancel: Event | None = None,
    compute_units: str | None = None,
) -> dict[str, Any]:
    cmd = [str(binary), "process", str(wav), "--mode", "offline"]
    if compute_units is not None:
        cmd += ["--compute-units", compute_units]
    if isinstance(speakers, SpeakerRange):
        if speakers.min_speakers is not None:
            cmd += ["--min-speakers", str(speakers.min_speakers)]
        if speakers.max_speakers is not None:
            cmd += ["--max-speakers", str(speakers.max_speakers)]
    elif isinstance(speakers, int):
        cmd += ["--num-speakers", str(speakers)]
    data = _run_fluid(cmd, "--output", cancel=cancel)
    return merge_same_voice(data) if speakers == "auto" else data


def _parse_words(items: Iterable[tuple[Any, Any, Any]], label: str) -> tuple[WordTiming, ...]:
    words: list[WordTiming] = []
    try:
        for rs, re_, text in items:
            start, end = float(rs), float(re_)
            if not (
                isinstance(text, str)
                and text.strip()
                and math.isfinite(start)
                and math.isfinite(end)
                and 0 <= start <= end
            ):
                raise ValueError("некорректное слово или таймкод")
            words.append({"start": start, "end": end, "text": text})
        return tuple(sorted(words, key=lambda w: w["start"]))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RunError(f"некорректные {label}: {exc}") from exc


def _parse_diar_full(
    data: dict[str, Any],
) -> tuple[tuple[SpeakerSegment, ...], int, dict[str, tuple[float, ...]]]:
    try:
        raw = [
            (
                float(s["startTimeSeconds"]),
                float(s["endTimeSeconds"]),
                s["speakerId"],
                float(s.get("qualityScore", 1.0)),
            )
            for s in data["segments"]
        ]
        for st, en, spk, q in raw:
            if not (
                all(math.isfinite(v) for v in (st, en, q))
                and 0 <= st <= en
                and isinstance(spk, str | int)
                and str(spk).strip()
            ):
                raise ValueError("некорректный сегмент спикера")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise RunError(f"некорректные segments: {exc}") from exc
    labels: dict[str | int, str] = {}
    segs = tuple(
        (st, en, labels.setdefault(spk, f"S{len(labels) + 1}"), q)
        for st, en, spk, q in sorted(raw, key=lambda t: t[0])
    )
    return segs, len(labels), extract_speaker_embeddings(data, labels)


def _resolve_target(wav: Path, plan: AsrPlan) -> AsrTarget:
    match plan:
        case AutoProbe():
            with _gigaam_errors("определения языка"):
                det = _probe_language(wav)
            return GigaAm("gigaam", "ru" if det in ("ru", "mixed") else det)
        case GigaAm() | Parakeet():
            return plan
        case _ as unreachable:
            raise assert_never(unreachable)


def _run_asr(
    binary: Path,
    wav: Path,
    target: AsrTarget,
) -> tuple[tuple[WordTiming, ...], str | None]:
    if isinstance(target, GigaAm):
        return _run_gigaam(wav, target.lang), None
    cmd = [
        str(binary),
        *["transcribe"],
        str(wav),
        *["--word-timestamps", "--model-version", "ultra"],
    ]
    if target.lang != "auto":
        cmd += ["--language", target.lang]
    data = _run_fluid(cmd, "--output-json")
    try:
        items = ((w["startTime"], w["endTime"], w["word"]) for w in data["wordTimings"])
    except (KeyError, TypeError) as exc:
        raise RunError(f"некорректные wordTimings: {exc}") from exc
    lang = data.get("language")
    return _parse_words(items, "wordTimings"), lang if isinstance(lang, str) else None


def _apply_voice_renames(
    segs: tuple[SpeakerSegment, ...],
    centroids: dict[str, tuple[float, ...]],
    voice_store: VoiceStore,
) -> tuple[tuple[SpeakerSegment, ...], tuple[tuple[str, tuple[float, ...]], ...]]:
    renames = match_speakers(centroids, voice_store) if (voice_store and centroids) else {}
    if renames:
        segs = tuple((st, en, renames.get(sp, sp), q) for st, en, sp, q in segs)
    embs = tuple(sorted((renames.get(k, k), v) for k, v in centroids.items()))
    return segs, embs


def _diarize(
    speakers: SpeakerSpec,
    run_fn: Callable[[], dict[str, Any]],
    voice_store: VoiceStore | None = None,
) -> DiarOutcome:
    if speakers == "off":
        return DiarSkipped()
    t0 = time.perf_counter()
    try:
        segs, cnt, centroids = _parse_diar_full(run_fn())
        segs, embs = _apply_voice_renames(segs, centroids, voice_store or {})
        return DiarOk(
            segments=segs, speakers=cnt, elapsed_s=time.perf_counter() - t0, embeddings=embs
        )
    except RunError as exc:
        return DiarFailed(
            error=" ".join(str(exc).split())[:500], elapsed_s=time.perf_counter() - t0
        )


def _transcribe(
    wav: Path,
    *,
    binary: Path,
    plan: AsrPlan,
    speakers: SpeakerSpec = "auto",
    on_stage: StageCallback | None = None,
    vocab: Sequence[VocabEntry] = (),
    voice_store: VoiceStore | None = None,
) -> AsrData:
    target = _resolve_target(wav, plan)
    # GigaAM runs on the Metal GPU, so the diarizer stays on the Neural Engine.
    cancel = Event()

    def run_engine() -> dict[str, Any]:
        assert speakers != "off"
        return run_diarization(
            binary,
            wav,
            speakers,
            cancel=cancel,
            compute_units="ane",
        )

    def diarize() -> DiarOutcome:
        return _diarize(speakers, run_engine, voice_store)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            future: Future[DiarOutcome] | None = pool.submit(diarize) if speakers != "off" else None
            if on_stage:
                on_stage("asr")
            t0 = time.perf_counter()
            raw_words, eng_lang = _run_asr(binary, wav, target)
            asr_s = time.perf_counter() - t0
            if not raw_words:
                raise RunError("ASR вернул пустой результат")
            words = apply_vocab_to_words(raw_words, vocab)
            if on_stage and future is not None and not future.done():
                on_stage("diar")
            diar = future.result() if future is not None else DiarSkipped()
        finally:
            cancel.set()

    fallback = (
        eng_lang
        if (eng_lang and eng_lang.lower() != "auto")
        else detect_language(" ".join(w["text"] for w in words))
    )
    return words, target, diar, target.lang if target.lang != "auto" else fallback, asr_s


def assign_speaker(
    w_start: float, w_end: float, diar: Sequence[DiarInput], max_nearest_gap: float = 5.0
) -> str | None:
    dur = max(w_end - w_start, 0.001)
    ov_list = [
        (ov / dur, float(s[3]) if len(s) > 3 else 1.0, ov, s[2])
        for s in diar
        if (ov := min(w_end, s[1]) - max(w_start, s[0])) > 0
    ]
    if sig := [x for x in ov_list if x[0] >= 0.35]:
        return max(sig, key=lambda x: (x[1], x[0], x[2]))[3]
    if ov_list:
        return max(ov_list, key=lambda x: x[2])[3]
    valid = [
        (gap, s[2])
        for s in diar
        if (gap := s[0] - w_end if w_end < s[0] else max(w_start - s[1], 0.0)) <= max_nearest_gap
    ]
    return min(valid, key=lambda x: x[0])[1] if valid else None


def _smooth_speakers(words: Sequence[WordTiming], speakers: list[str | None]) -> list[str | None]:
    smoothed = list(speakers)
    runs = [(sp, list(g)) for sp, g in groupby(range(len(words)), key=lambda i: smoothed[i])]
    for i in range(1, len(runs) - 1):
        idxs, left = runs[i][1], runs[i - 1][0]
        if (
            left is None
            or left != runs[i + 1][0]
            or len(idxs) > 2
            or words[idxs[-1]]["end"] - words[idxs[0]]["start"] >= 0.8
        ):
            continue
        edges = words[idxs[0] - 1]["text"].strip()[-1:] + words[idxs[-1]]["text"].strip()[-1:]
        gaps = (
            words[idxs[0]]["start"] - words[idxs[0] - 1]["end"],
            words[idxs[-1] + 1]["start"] - words[idxs[-1]]["end"],
        )
        if not any(ch in ".!?…" for ch in edges) and max(gaps) <= 0.6:
            for idx in idxs:
                smoothed[idx] = left
    return smoothed


def _turn_overlaps(turn: Turn, ordered_diar: Sequence[DiarInput]) -> list[str]:
    t0, t1, main_spk = turn["start"], turn["end"], turn["speaker"]
    seen: dict[str, float] = {}
    for seg in ordered_diar:
        if seg[0] >= t1:
            break
        if seg[2] == main_spk:
            continue
        ov = min(t1, seg[1]) - max(t0, seg[0])
        if ov >= 0.35 or (ov >= 0.25 and ov / max(seg[1] - seg[0], 0.001) >= 0.5):
            seen.setdefault(seg[2], max(t0, seg[0]))
    return [spk for spk, _ in sorted(seen.items(), key=lambda x: x[1])]


def _assign_mono_speakers(
    words: Sequence[WordTiming], ordered: Sequence[DiarInput]
) -> list[str | None]:
    candidates: list[DiarInput] = []
    word_speakers: list[str | None] = []
    cursor = 0
    for w in words:
        while cursor < len(ordered) and ordered[cursor][0] <= w["end"] + 5.0:
            candidates.append(ordered[cursor])
            cursor += 1
        candidates = [s for s in candidates if s[1] >= w["start"] - 5.0]
        word_speakers.append(assign_speaker(w["start"], w["end"], candidates, 5.0))
    return _smooth_speakers(words, word_speakers) if ordered else word_speakers


def _append_turn(
    turns: list[Turn],
    w: WordTiming,
    spk: str | None,
    limits: tuple[float, int, float],
) -> None:
    max_gap, max_chars, max_duration = limits
    txt, last = w["text"].strip(), turns[-1] if turns else None
    if (
        last is not None
        and last["speaker"] == spk
        and w["start"] - last["end"] <= max_gap
        and len(last["text"]) + 1 + len(txt) <= max_chars
        and w["end"] - last["start"] <= max_duration
    ):
        last["text"] += " " + txt
        last["end"] = max(last["end"], w["end"])
    else:
        turns.append({"speaker": spk, "start": w["start"], "end": w["end"], "text": txt})


def _turns_from_tagged_words(
    words: Sequence[WordTiming], limits: tuple[float, int, float]
) -> list[Turn]:
    by_spk: dict[str | None, list[Turn]] = {}
    for w in words:
        spk = w.get("speaker")
        _append_turn(by_spk.setdefault(spk, []), w, spk, limits)
    return sorted((t for grp in by_spk.values() for t in grp), key=lambda t: (t["start"], t["end"]))


def merge_words_to_turns(
    words: Sequence[WordTiming],
    diar: Sequence[DiarInput],
    max_gap: float = 1.5,
    max_chars: int = 600,
    max_duration: float = float("inf"),
) -> list[Turn]:
    if not words:
        return []
    ordered = sorted(diar, key=lambda s: s[0])
    limits = (max_gap, max_chars, max_duration)
    if any("speaker" in w for w in words):
        turns = _turns_from_tagged_words(words, limits)
    else:
        turns: list[Turn] = []
        for w, spk in zip(words, _assign_mono_speakers(words, ordered), strict=True):
            _append_turn(turns, w, spk, limits)
    if ordered:
        for turn in turns:
            if ov := _turn_overlaps(turn, ordered):
                turn["overlap"] = ov
    return turns


def _fetch_youtube_audio(url: str, workdir: Path) -> tuple[Path, str]:
    if not shutil.which("yt-dlp"):
        raise RunError("для YouTube нужен yt-dlp (brew install yt-dlp)")
    cmd = ["yt-dlp", "--no-playlist", "--no-simulate", "--print", "after_move:%(title)s"]
    cmd += ["-f", "bestaudio", "-o"]
    out = _run_cmd([*cmd, str(workdir / "yt_audio.%(ext)s"), url], "yt-dlp")
    files = list(workdir.glob("yt_audio.*"))
    if not files:
        raise RunError("yt-dlp не скачал аудио")
    return files[0], next(
        (ln.strip() for ln in reversed(out.splitlines()) if ln.strip()), "youtube"
    )


def _probe_channel_count(src: Path) -> int:
    if src.suffix.lower() == ".wav":
        try:
            with wave.open(str(src), "rb") as wf:
                return wf.getnchannels()
        except (OSError, EOFError, wave.Error):
            pass
    if shutil.which("ffprobe"):
        try:
            out = _run_cmd(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=channels",
                    "-of",
                    "default=nw=1:nk=1",
                    str(src),
                ],
                "ffprobe",
            )
            return max(1, int(out.strip().splitlines()[0]))
        except (RunError, IndexError, ValueError):
            return 1
    return 1


def _frame_stereo_stats(
    pcm: array[int], start: int, end: int
) -> tuple[float, float, float, float, float]:
    sll = srr = slr = 0.0
    n = (end - start) // 2
    for i in range(start, end, 2):
        lv, rv = float(pcm[i]), float(pcm[i + 1])
        sll += lv * lv
        srr += rv * rv
        slr += lv * rv
    return math.sqrt(sll / n), math.sqrt(srr / n), sll, srr, slr


def _is_independent_stereo(stereo_wav: Path) -> bool:
    try:
        with wave.open(str(stereo_wav), "rb") as wf:
            if wf.getnchannels() != 2 or wf.getsampwidth() != 2:
                return False
            pcm = array("h", wf.readframes(wf.getnframes()))
    except (OSError, EOFError, wave.Error):
        return False
    if sys.byteorder != "little":
        pcm.byteswap()
    step = 3200
    active = left_dom = right_dom = 0
    tot_ll = tot_rr = tot_lr = 0.0
    for pos in range(0, len(pcm) - step + 1, step):
        rms_l, rms_r, sll, srr, slr = _frame_stereo_stats(pcm, pos, pos + step)
        if rms_l <= 400.0 and rms_r <= 400.0:
            continue
        active += 1
        left_dom += rms_l > 3.0 * rms_r and rms_l > 400.0
        right_dom += rms_r > 3.0 * rms_l and rms_r > 400.0
        tot_ll, tot_rr, tot_lr = tot_ll + sll, tot_rr + srr, tot_lr + slr
    if active < 4 or tot_ll <= 0.0 or tot_rr <= 0.0:
        return False
    corr = tot_lr / math.sqrt(tot_ll * tot_rr)
    return abs(corr) < 0.25 and left_dom / active >= 0.05 and right_dom / active >= 0.05


def _probe_duration(src: Path) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration"]
    try:
        dur = float(_run_cmd([*cmd, "-of", "default=nw=1:nk=1", str(src)], "ffprobe"))
    except (RunError, ValueError):
        return 0.0
    return dur if math.isfinite(dur) else 0.0


def _extract_stereo_probe(src: Path, out: Path, *, windows: int = 12, win_s: float = 5.0) -> None:
    """Sample the whole recording: calls often open with a one-sided monologue."""
    total, duration = windows * win_s, _probe_duration(src)
    spans = (
        [(i * (duration - win_s) / (windows - 1), win_s) for i in range(windows)]
        if duration > total
        else [(0.0, total)]
    )
    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    for start, length in spans:
        cmd += ["-ss", f"{start:.3f}", "-t", str(length), "-i", str(src)]
    pads = "".join(f"[{i}:a:0]" for i in range(len(spans)))
    cmd += ["-filter_complex", f"{pads}concat=n={len(spans)}:v=0:a=1"]
    _run_cmd([*cmd, "-ar", "16000", "-ac", "2", str(out)], "ffmpeg")


def _ffmpeg_extract(src: Path, out: Path, *, ac: int, af: str | None = None) -> None:
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", "-ac", str(ac)]
    if af:
        cmd += ["-af", af]
    _run_cmd([*cmd, str(out)], "ffmpeg")


def _wav_duration(wav: Path) -> float:
    try:
        with wave.open(str(wav), "rb") as wf:
            return wf.getnframes() / wf.getframerate()
    except (OSError, EOFError, wave.Error, ZeroDivisionError) as exc:
        raise RunError(f"не удалось прочитать WAV {wav}: {exc}") from exc


def _prepare_audio(source: MediaSource, workdir: Path) -> tuple[Path, str, float, float]:
    src, title = (
        _fetch_youtube_audio(source.url, workdir)
        if isinstance(source, YouTubeUrl)
        else (source.path, source.path.stem)
    )
    if isinstance(source, LocalFile) and is_wav16k_mono_pcm(src):
        wav, prep_s = src, 0.0
    else:
        wav, t0 = workdir / "audio_16k.wav", time.perf_counter()
        _ffmpeg_extract(src, wav, ac=1)
        prep_s = round(time.perf_counter() - t0, 1)
    return wav, title, prep_s, _wav_duration(wav)


def _should_split(src: Path, mode: ChannelMode, workdir: Path, is_youtube: bool) -> bool:
    if mode == "mono" or (mode == "auto" and is_youtube):
        return False
    ch = _probe_channel_count(src)
    if mode == "split":
        if ch != 2:
            raise RunError("--channels split требует 2-канальное стерео-аудио")
        return True
    if ch != 2:
        return False
    probe = workdir / "stereo_probe.wav"
    _extract_stereo_probe(src, probe)
    return _is_independent_stereo(probe)


def _prepare_media(
    source: MediaSource, workdir: Path, *, channels: ChannelMode, denoise: bool
) -> PreparedAudio:
    if channels == "mono" and not denoise:
        wav, title, prep_s, dur = _prepare_audio(source, workdir)
        return PreparedAudio(wav, None, title, prep_s, dur)
    src, title = (
        _fetch_youtube_audio(source.url, workdir)
        if isinstance(source, YouTubeUrl)
        else (source.path, source.path.stem)
    )
    t0 = time.perf_counter()
    if (
        channels == "auto"
        and not denoise
        and isinstance(source, LocalFile)
        and is_wav16k_mono_pcm(src)
    ):
        wav, _, prep_s, dur = _prepare_audio(source, workdir)
        return PreparedAudio(wav, None, title, prep_s, dur)
    if _should_split(src, channels, workdir, isinstance(source, YouTubeUrl)):
        left, right = workdir / "ch0.wav", workdir / "ch1.wav"
        suf = f",{DENOISE_FILTER}" if denoise else ""
        _ffmpeg_extract(src, left, ac=1, af=f"pan=mono|c0=c0{suf}")
        _ffmpeg_extract(src, right, ac=1, af=f"pan=mono|c0=c1{suf}")
        return PreparedAudio(
            left, right, title, round(time.perf_counter() - t0, 1), _wav_duration(left)
        )
    if not denoise:
        wav, _, prep_s, dur = _prepare_audio(LocalFile(path=src), workdir)
        return PreparedAudio(wav, None, title, prep_s, dur)
    wav = workdir / "audio_16k.wav"
    _ffmpeg_extract(src, wav, ac=1, af=DENOISE_FILTER)
    return PreparedAudio(wav, None, title, round(time.perf_counter() - t0, 1), _wav_duration(wav))


def _render_subtitles(turns: Sequence[Turn], multi: bool, fmt: SubtitleFormat) -> str:
    sep = "," if fmt == "srt" else "."
    blocks: list[str] = []
    for i, t in enumerate(turns, 1):
        ts = tuple(
            f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"
            for v in (t["start"], t["end"])
            for h, r1 in (divmod(max(0, round(float(v) * 1000)), 3_600_000),)
            for m, r2 in (divmod(r1, 60_000),)
            for s, ms in (divmod(r2, 1_000),)
        )
        body = f"{t['speaker'] or 'UNKNOWN'}: {t['text']}" if multi else t["text"]
        blocks.append(
            f"{i}\n{ts[0]} --> {ts[1]}\n{body}" if fmt == "srt" else f"{ts[0]} --> {ts[1]}\n{body}"
        )
    return ("WEBVTT\n\n" if fmt == "vtt" else "") + ("\n\n".join(blocks) + "\n" if blocks else "")


def _turn_tag(turn: Turn, multi: bool) -> str:
    if not (multi and turn["speaker"]):
        return ""
    ov = turn.get("overlap")
    return f" · {turn['speaker']} (+{', '.join(ov)})" if ov else f" · {turn['speaker']}"


def _words_to_channel_segs(words: Sequence[WordTiming], label: str) -> tuple[SpeakerSegment, ...]:
    if not words:
        return ()
    spans: list[tuple[float, float]] = []
    for w in words:
        if spans and w["start"] - spans[-1][1] <= 1.5:
            spans[-1] = (spans[-1][0], max(spans[-1][1], w["end"]))
        else:
            spans.append((w["start"], w["end"]))
    return tuple((st, en, label, 1.0) for st, en in spans)


def _rename_right_label(label: str) -> str:
    if m := re.fullmatch(r"S([0-9]+)", label):
        return f"CH{int(m.group(1)) + 1}"
    return label


@dataclass(frozen=True, slots=True)
class _ChannelIdentity:
    segments: tuple[SpeakerSegment, ...]
    embeddings: tuple[tuple[str, tuple[float, ...]], ...] = ()
    elapsed_s: float = 0.0
    error: str | None = None


def _split_left_identity(
    binary: Path,
    left_wav: Path,
    words_l: Sequence[WordTiming],
    speakers: SpeakerSpec,
    voice_store: VoiceStore,
) -> _ChannelIdentity:
    error = None
    if speakers != "off" and voice_store and FLUID.is_file() and words_l:
        out = _diarize(
            "auto",
            lambda: run_diarization(binary, left_wav, 1, compute_units="ane"),
            voice_store,
        )
        if isinstance(out, DiarOk) and out.segments:
            matched = next((s[2] for s in out.segments if s[2] != "S1"), None)
            if matched is not None:
                segs = tuple((st, en, matched, q) for st, en, _, q in out.segments)
                embs = tuple((matched if k == "S1" else k, v) for k, v in out.embeddings)
                return _ChannelIdentity(segs, embs, out.elapsed_s)
        if isinstance(out, DiarFailed):
            error = out.error
    return _ChannelIdentity(_words_to_channel_segs(words_l, "CH1"), error=error)


def _split_right_identity(
    binary: Path,
    right_wav: Path,
    words_r: Sequence[WordTiming],
    speakers: SpeakerSpec,
    voice_store: VoiceStore,
) -> _ChannelIdentity:
    error = None
    if speakers != "off" and words_r:
        r_spk: Literal["auto"] | int | SpeakerRange = (
            max(speakers - 1, 1) if isinstance(speakers, int) else "auto"
        )
        out = _diarize(
            "auto",
            lambda: run_diarization(binary, right_wav, r_spk, compute_units="ane"),
            voice_store,
        )
        if isinstance(out, DiarOk) and out.segments:
            segs = tuple((st, en, _rename_right_label(sp), q) for st, en, sp, q in out.segments)
            embs = tuple((_rename_right_label(k), v) for k, v in out.embeddings)
            return _ChannelIdentity(segs, embs, out.elapsed_s)
        if isinstance(out, DiarFailed):
            error = out.error
    return _ChannelIdentity(_words_to_channel_segs(words_r, "CH2"), error=error)


def _tag_channel_words(
    words: Sequence[WordTiming], segs: Sequence[SpeakerSegment], fallback: str
) -> tuple[WordTiming, ...]:
    if not words:
        return ()
    distinct = {s[2] for s in segs}
    if len(distinct) <= 1:
        label = next(iter(distinct), fallback)
        return tuple({**w, "speaker": label} for w in words)
    assigned = _assign_mono_speakers(words, sorted(segs, key=lambda s: s[0]))
    return tuple({**w, "speaker": spk or fallback} for w, spk in zip(words, assigned, strict=True))


def _transcribe_split(
    channels_wav: tuple[Path, Path],
    *,
    binary: Path,
    plan: AsrPlan,
    speakers: SpeakerSpec = "auto",
    on_stage: StageCallback | None = None,
    vocab: Sequence[VocabEntry] = (),
    voice_store: VoiceStore | None = None,
) -> AsrData:
    left_wav, right_wav = channels_wav
    if on_stage:
        on_stage("asr")
    t0 = time.perf_counter()
    t_l, t_r = _resolve_target(left_wav, plan), _resolve_target(right_wav, plan)
    raw_l, eng_l = _run_asr(binary, left_wav, t_l)
    raw_r, eng_r = _run_asr(binary, right_wav, t_r)
    asr_s = time.perf_counter() - t0
    words_l = apply_vocab_to_words(raw_l, vocab)
    words_r = apply_vocab_to_words(raw_r, vocab)
    if not (words_l or words_r):
        raise RunError("ASR вернул пустой результат")
    if on_stage and speakers != "off":
        on_stage("diar")
    store = voice_store or {}
    left = _split_left_identity(binary, left_wav, words_l, speakers, store)
    right = _split_right_identity(binary, right_wav, words_r, speakers, store)
    tagged_l = _tag_channel_words(words_l, left.segments, "CH1")
    tagged_r = _tag_channel_words(words_r, right.segments, "CH2")
    words = tuple(sorted((*tagged_l, *tagged_r), key=lambda w: w["start"]))
    segs = tuple(sorted((*left.segments, *right.segments), key=lambda s: s[0]))
    n_spk = len({s[2] for s in segs})
    elapsed = left.elapsed_s + right.elapsed_s
    embs = tuple(sorted({**dict(left.embeddings), **dict(right.embeddings)}.items()))
    errors = "; ".join(e for e in (left.error, right.error) if e)
    diar: DiarOutcome = (
        DiarFailed(error=errors, elapsed_s=elapsed, segments=segs, speakers=n_spk, embeddings=embs)
        if errors
        else DiarOk(segments=segs, speakers=n_spk, elapsed_s=elapsed, embeddings=embs)
    )
    primary = t_l if len(words_l) >= len(words_r) else t_r
    eng_hint = eng_l if len(words_l) >= len(words_r) else eng_r
    fallback = (
        eng_hint
        if (eng_hint and eng_hint.lower() != "auto")
        else detect_language(" ".join(w["text"] for w in words))
    )
    return words, primary, diar, primary.lang if primary.lang != "auto" else fallback, asr_s


def _build_artifacts(
    source: MediaSource,
    out_dir: Path,
    duration: float,
    asr: AsrData,
    *,
    opts: RunOptions,
    timing: tuple[float, float],
    vocab_terms: int = 0,
) -> tuple[dict[str, str], int, str | None]:
    words, target, diar, lang_out, asr_s = asr
    fmts = normalize_formats(opts.formats)
    n_spk = 1 if isinstance(diar, DiarSkipped) else max(diar.speakers, 1)
    segs = () if isinstance(diar, DiarSkipped) else diar.segments
    diar_err = diar.error if isinstance(diar, DiarFailed) else None
    diar_info: dict[str, Any] = {
        "requested": opts.speakers != "off",
        "status": diar.status,
        "fallback": None if diar_err is None else "channels" if segs else "single-speaker",
        "error": diar_err,
    }
    multi, turns = n_spk > 1, merge_words_to_turns(words, segs)
    asr_lbl = {
        "gigaam": "gigaam-mlx-multilingual_v2",
        "parakeet": "fluidaudio-parakeet-ultra",
    }[target.kind]
    meta: dict[str, Any] = {
        "source": source.url if isinstance(source, YouTubeUrl) else source.path.name,
        "source_path": None if isinstance(source, YouTubeUrl) else str(source.path),
        "duration": duration,
        "speakers": n_spk,
        "language": lang_out,
        "engine": f"{asr_lbl} + fluidaudio-offline" if multi else asr_lbl,
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "subtitle_formats": list(fmts),
    }
    head = [
        "---",
        f"source: {json.dumps(meta['source'], ensure_ascii=False)}",
        *(
            f"{k}: {format_duration(duration) if k == 'duration' else meta[k]}"
            for k in ("duration", "speakers", "language", "engine", "generated")
        ),
        "---",
        "",
    ]
    body = [
        item
        for t in turns
        for item in (
            f"**[{format_duration(t['start'])}{_turn_tag(t, multi)}]** {t['text']}",
            "",
        )
    ]
    artifacts = {
        "transcript.md": "\n".join(head + body).rstrip() + "\n",
        "transcript.json": json.dumps(
            {**meta, "turns": turns, "words": list(words)}, ensure_ascii=False, indent=2
        ),
    }
    if fmts:
        cues = merge_words_to_turns(words, segs, max_chars=80, max_duration=6.0)
        for fmt in fmts:
            artifacts[f"transcript.{fmt}"] = _render_subtitles(cues, multi, fmt)
    timings_s = {
        "prep_s": timing[0],
        "asr_s": round(asr_s, 1),
        "diar_s": None if isinstance(diar, DiarSkipped) else round(diar.elapsed_s, 1),
        "total_s": round(time.perf_counter() - timing[1], 1),
    }
    manifest_data: dict[str, Any] = {
        **meta,
        "out_dir": str(out_dir),
        "timings_s": timings_s,
        "asr_engine": target.kind,
        "words": len(words),
        "turns": len(turns),
        "diarization": diar_info,
    }
    if not isinstance(diar, DiarSkipped) and diar.embeddings:
        manifest_data["speaker_embeddings"] = {
            spk: [round(v, 5) for v in vec] for spk, vec in diar.embeddings
        }
    if vocab_terms > 0:
        manifest_data["vocab_terms"] = vocab_terms
    if opts.channels == "split":
        manifest_data["channels"] = "split"
    if opts.denoise:
        manifest_data["denoise"] = True
    artifacts["manifest.json"] = json.dumps(manifest_data, ensure_ascii=False, indent=2)
    return artifacts, n_spk, diar_err


def _check_output(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and not out_dir.is_dir():
        raise RunError(f"output is not a directory: {out_dir}")
    for name in ARTIFACT_NAMES:
        path = out_dir / name
        if path.is_dir() and not path.is_symlink():
            raise RunError(f"expected an artifact file, found directory: {path}")
        if not overwrite and (path.exists() or path.is_symlink()):
            raise RunError("output already exists; use --overwrite")


def _publish_artifacts(out_dir: Path, artifacts: dict[str, str], overwrite: bool) -> None:
    _check_output(out_dir, overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".transcribe-", dir=out_dir) as tmp_dir:
        staged = Path(tmp_dir)
        for name, content in artifacts.items():
            (staged / name).write_text(content, encoding="utf-8")
        _check_output(out_dir, overwrite)
        for name in ARTIFACT_NAMES:
            if name not in artifacts:
                (out_dir / name).unlink(missing_ok=True)
        for name in artifacts:
            os.replace(staged / name, out_dir / name)


def _resolve_vocab(opts: RunOptions) -> tuple[VocabEntry, ...]:
    if opts.vocab is not None:
        return load_vocab(opts.vocab.expanduser())
    if opts.no_vocab:
        return ()
    path = default_vocab_path()
    return load_vocab(path) if path is not None else ()


def _centroid_from_manifest(path: Path, speaker: str | None) -> tuple[str, list[float]]:
    manifest = path / "manifest.json" if path.is_dir() else path
    if not manifest.is_file():
        raise RunError(f"не найден manifest.json: {manifest}")
    try:
        data: object = json.loads(manifest.read_text(encoding="utf-8"))
        embs = (
            cast(dict[str, Any], data).get("speaker_embeddings") if isinstance(data, dict) else None
        )
    except (OSError, UnicodeError, ValueError) as exc:
        raise RunError(f"не удалось прочитать {manifest}: {exc}") from exc
    if not isinstance(embs, dict) or not embs:
        raise RunError(f"в {manifest} нет speaker_embeddings")
    clean = cast(dict[str, Any], embs)
    if speaker is not None:
        if speaker not in clean or not isinstance(clean[speaker], list):
            raise RunError(f"спикер {speaker} не найден в {manifest}")
        return speaker, [float(v) for v in clean[speaker]]
    if len(clean) != 1:
        raise RunError(f"в {manifest} несколько спикеров ({', '.join(clean)}); укажите --speaker")
    lbl, vec = next(iter(clean.items()))
    return str(lbl), [float(v) for v in cast(list[Any], vec)]


def _diarize_media(
    path: Path, speakers: Literal["auto"] | int
) -> tuple[tuple[SpeakerSegment, ...], dict[str, tuple[float, ...]]]:
    if not FLUID.is_file():
        raise RunError(f"не найден движок: {FLUID}")
    if not shutil.which("ffmpeg"):
        raise RunError("требуется ffmpeg")
    with tempfile.TemporaryDirectory(prefix="transcribe-voice-") as tmp_dir:
        wav, _, _, _ = _prepare_audio(LocalFile(path=path.resolve()), Path(tmp_dir))
        data = run_diarization(FLUID, wav, speakers)
    segs, _, centroids = _parse_diar_full(data)
    return segs, centroids


def scan_voices(source: str | Path, *, store_path: Path | None = None) -> dict[str, Any]:
    """Who speaks in a recording, without transcribing it.

    A saved scan (.json) is matched against the current voices again, without the audio.
    `enroll_voice` accepts the saved scan as a source.
    """
    path = Path(source).expanduser()
    if not path.is_file():
        raise RunError(f"источник не найден: {source}")
    segs: Sequence[Sequence[Any]]
    if path.suffix.lower() == ".json":
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            centroids = {k: tuple(map(float, v)) for k, v in saved["speaker_embeddings"].items()}
            segs = [(float(a), float(b), str(spk)) for a, b, spk in saved["segments"]]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RunError(f"некорректный результат scan {path}: {exc}") from exc
    else:
        try:
            segs, centroids = _diarize_media(path, "auto")
        except RunError as exc:
            if "noSpeechDetected" not in str(exc):
                raise
            segs, centroids = (), {}
    seconds: dict[str, float] = {}
    for st, en, spk, *_ in segs:
        seconds[spk] = seconds.get(spk, 0.0) + en - st
    store = load_voice_store(store_path or default_voices_path())
    names = match_speakers(centroids, store)
    return {
        "speakers": {k: {"name": names.get(k), "seconds": round(v, 1)} for k, v in seconds.items()},
        "segments": [[round(st, 2), round(en, 2), spk] for st, en, spk, *_ in segs],
        "speaker_embeddings": {k: [round(x, 5) for x in v] for k, v in centroids.items()},
        "known_voices": sorted(store),
    }


def _centroid_from_media(path: Path, speaker: str | None) -> tuple[str, tuple[float, ...]]:
    _, centroids = _diarize_media(path, 1 if speaker is None else "auto")
    if not centroids:
        raise RunError("в аудио не найдены сегменты речи для извлечения голоса")
    lbl = speaker or ("S1" if "S1" in centroids else next(iter(centroids)))
    if lbl not in centroids:
        raise RunError(f"спикер {lbl} не найден ({', '.join(centroids)})")
    return lbl, centroids[lbl]


def _rename_in_tag(match: re.Match[str], old: str, new: str) -> str:
    main, _, rest = match[2].partition(" (+")
    overlaps = rest.removesuffix(")").split(", ") if rest else []
    names = [new if label == old else label for label in (main, *overlaps)]
    tail = f" (+{', '.join(names[1:])})" if overlaps else ""
    return f"{match[1]}{names[0]}{tail}{match[3]}"


def _renamed_transcript(out_dir: Path, old: str, new: str) -> dict[str, str]:
    """Artifacts of a finished transcript with one speaker label replaced."""
    if old == new or not (out_dir / "transcript.json").is_file():
        return {}
    try:
        texts = {
            n: (out_dir / n).read_text(encoding="utf-8")
            for n in ARTIFACT_NAMES
            if (out_dir / n).is_file()
        }
        data = json.loads(texts["transcript.json"])
        manifest = json.loads(texts["manifest.json"])
        items = [*data["turns"], *data["words"]]
        embs = manifest["speaker_embeddings"]
        if new in embs or any(i.get("speaker") == new for i in items):
            raise RunError(f"в {out_dir} уже есть спикер {new}")
        for item in items:
            if item.get("speaker") == old:
                item["speaker"] = new
            if "overlap" in item:
                item["overlap"] = [new if s == old else s for s in item["overlap"]]
        manifest["speaker_embeddings"] = {new if k == old else k: v for k, v in embs.items()}
    except (OSError, UnicodeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RunError(f"не удалось обновить расшифровку {out_dir}: {exc}") from exc
    texts["transcript.json"] = json.dumps(data, ensure_ascii=False, indent=2)
    texts["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2)
    if md := texts.get("transcript.md"):
        texts["transcript.md"] = re.sub(
            r"^(\*\*\[[\d:]+ · )(.+?)(\]\*\* )",
            lambda m: _rename_in_tag(m, old, new),
            md,
            flags=re.MULTILINE,
        )
    for name in ("transcript.srt", "transcript.vtt"):
        if name in texts:
            texts[name] = re.sub(
                rf"( --> [^\n]+\n){re.escape(old)}: ", lambda m: f"{m[1]}{new}: ", texts[name]
            )
    return texts


def enroll_voice(
    name: str,
    source: str | Path,
    speaker: str | None = None,
    *,
    store_path: Path | None = None,
) -> tuple[str, int]:
    name, path = name.strip(), Path(source).expanduser()
    out_dir, renamed = path if path.is_dir() else path.parent, dict[str, str]()
    if path.is_dir() or path.suffix.lower() == ".json":
        lbl, vec = _centroid_from_manifest(path, speaker)
        if name and (path.is_dir() or path.name == "manifest.json"):
            renamed = _renamed_transcript(out_dir, lbl, name)
    elif path.is_file():
        lbl, vec = _centroid_from_media(path, speaker)
    else:
        raise RunError(f"источник не найден: {source}")
    samples = upsert_voice(store_path or default_voices_path(), name, vec)
    if renamed:
        _publish_artifacts(out_dir, renamed, overwrite=True)
    return lbl, samples


def _run_mono_asr(
    wav: Path,
    plan: AsrPlan,
    spk: SpeakerSpec,
    on_stage: StageCallback | None,
    vocab_entries: Sequence[VocabEntry],
    voice_store: VoiceStore,
) -> AsrData:
    if vocab_entries or voice_store:
        return _transcribe(
            wav,
            binary=FLUID,
            plan=plan,
            speakers=spk,
            on_stage=on_stage,
            vocab=vocab_entries,
            voice_store=voice_store,
        )
    return _transcribe(wav, binary=FLUID, plan=plan, speakers=spk, on_stage=on_stage)


def run(
    input: str | Path,
    *,
    out: Path | None = None,
    out_root: Path | None = None,
    opts: RunOptions = RunOptions(),
    on_stage: StageCallback | None = None,
) -> RunResult:
    spk, fmts, plan = (
        parse_speakers(opts.speakers),
        normalize_formats(opts.formats),
        resolve_asr_plan(opts.asr_engine, opts.lang),
    )
    vocab_entries = _resolve_vocab(opts)
    voice_store = load_voice_store(default_voices_path()) if (spk != "off" and opts.voices) else {}
    if (plan.kind != "gigaam" or spk != "off") and not FLUID.is_file():
        raise RunError(f"не найден движок: {FLUID}")
    if not shutil.which("ffmpeg"):
        raise RunError("требуется ffmpeg")
    source = parse_source(input)
    if out is None and out_root is None:
        raise RunError("укажите --out или --out-root")
    fixed = out.expanduser().resolve() if out is not None else None
    if fixed is not None:
        _check_output(fixed, opts.overwrite)
        if (
            isinstance(source, LocalFile)
            and source.path.parent == fixed
            and source.path.name in ARTIFACT_NAMES
        ):
            raise RunError("output would overwrite the source file")
    with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp_dir:
        total_t0 = time.perf_counter()
        if on_stage:
            on_stage("preparing")
        media = _prepare_media(source, Path(tmp_dir), channels=opts.channels, denoise=opts.denoise)
        if fixed is not None:
            out_dir, eff_ov = fixed, opts.overwrite
        else:
            assert out_root is not None
            fb = "youtube" if isinstance(source, YouTubeUrl) else "transcript"
            out_dir, eff_ov = (
                unique_dir(out_root.expanduser().resolve() / safe_folder_name(media.title, fb)),
                False,
            )
        asr = (
            _transcribe_split(
                (media.left_wav, media.right_wav),
                binary=FLUID,
                plan=plan,
                speakers=spk,
                on_stage=on_stage,
                vocab=vocab_entries,
                voice_store=voice_store,
            )
            if media.right_wav is not None
            else _run_mono_asr(media.left_wav, plan, spk, on_stage, vocab_entries, voice_store)
        )
        if on_stage:
            on_stage("writing")
        eff_opts = (
            RunOptions(
                opts.speakers,
                opts.lang,
                opts.asr_engine,
                opts.formats,
                opts.overwrite,
                opts.vocab,
                opts.no_vocab,
                opts.voices,
                "split" if media.right_wav is not None else "mono",
                opts.denoise,
            )
            if opts.channels == "auto"
            else opts
        )
        artifacts, n_spk, diar_err = _build_artifacts(
            source,
            out_dir,
            media.duration,
            asr,
            opts=eff_opts,
            timing=(media.prep_s, total_t0),
            vocab_terms=len(vocab_entries),
        )
        _publish_artifacts(out_dir, artifacts, eff_ov)
    return RunResult(
        out_dir=out_dir,
        transcript_md=out_dir / "transcript.md",
        transcript_json=out_dir / "transcript.json",
        manifest=out_dir / "manifest.json",
        speakers=n_spk,
        duration_s=media.duration,
        language=asr[3],
        subtitle_paths=tuple(out_dir / f"transcript.{f}" for f in fmts),
        diar_error=diar_err,
    )
