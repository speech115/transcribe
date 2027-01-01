"""GigaAM on MLX. Its packages ship no types, so their `Any` stays in this file."""

from __future__ import annotations

import importlib
import math
import os
import re
import shutil
import tempfile
import wave
from array import array
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from . import RunError, Word
from .language import DetectedLang, detect_language
from .media import RATE

LANGS = frozenset("ru en kk ky uz be fr es ba ka hy ro tk az tg de it nl pl pt tt".split())
CACHE = Path.home() / ".cache/transcribe/gigaam-int8/multilingual_v2"
REPO, VAD_REPO = "aystream/GigaAM-Multilingual-v2-mlx", "aystream/GigaAM-VAD-mlx"
WEIGHTS = "weights_int8_gs32_fp32.safetensors"
MODEL_FILES = ("tokenizer.model", "config.json", WEIGHTS)
LOG_MEL_FLOOR = math.log(1e-9)
LATIN_RETRY_MAX_S = 2.0
PROBE_S = 8


@dataclass(frozen=True, slots=True)
class _Runtime:
    mx: Any
    gigaam: Any
    model: Any
    tokenizer: Any
    vad: Any


@dataclass(frozen=True, slots=True)
class _Phrase:
    start: float
    end: float
    text: str
    words: tuple[Word, ...]


@contextmanager
def _errors() -> Generator[None]:
    try:
        yield
    except Exception as exc:
        raise RunError(f"gigaam-mlx: {exc}") from exc


def transcribe(wav: Path, lang: str) -> tuple[Word, ...]:
    with _errors():
        rt = _runtime()
        hint = _ru_language_hint(rt.model, rt.mx) if lang == "ru" else lang
        phrases = _recognize(rt, wav, hint, vad=rt.vad)
        if lang == "ru" and detect_language(" ".join(p.text for p in phrases)) == "ru":
            phrases = [q for p in phrases for q in _retry_as_russian(rt, wav, p)]
        rt.mx.clear_cache()
    return tuple(sorted((w for p in phrases for w in p.words), key=lambda w: w["start"]))


def probe_language(wav: Path) -> DetectedLang:
    with _errors(), tempfile.TemporaryDirectory(prefix="gigaam-probe-") as tmp:
        rt, clip = _runtime(), Path(tmp) / "probe.wav"
        _cut(wav, clip, _probe_offsets(wav), PROBE_S * RATE)
        phrases = _recognize(rt, clip, "auto")
        rt.mx.clear_cache()
    return detect_language(" ".join(p.text for p in phrases))


def _recognize(rt: _Runtime, wav: Path, language: str, *, vad: Any = False) -> list[_Phrase]:
    rows = rt.gigaam.transcribe_file(
        str(wav),
        model=rt.model,
        tokenizer=rt.tokenizer,
        vad=vad,
        batch_size=12,
        word_timestamps=True,
        language=language,
        verbose=False,
    )
    return [
        _Phrase(
            float(row["start"]),
            float(row["end"]),
            str(row["text"]).strip(),
            tuple(
                {"start": float(w["start"]), "end": float(w["end"]), "text": w["text"]}
                for w in row.get("words", ())
                if w["text"].strip()
            ),
        )
        for row in rows
    ]


def _retry_as_russian(rt: _Runtime, wav: Path, phrase: _Phrase) -> list[_Phrase]:
    """The ru-en hint makes the model hear short Russian replies and noise as "Yeah" or "Mm-hmm"."""
    is_latin = re.search(r"[A-Za-z]", phrase.text) and not re.search(r"[А-Яа-яЁё]", phrase.text)
    if not is_latin or phrase.end - phrase.start > LATIN_RETRY_MAX_S:
        return [phrase]
    with tempfile.TemporaryDirectory(prefix="gigaam-retry-") as tmp:
        clip, shift = Path(tmp) / "clip.wav", phrase.start
        _cut(wav, clip, [round(shift * RATE)], round((phrase.end - shift) * RATE))
        again = _recognize(rt, clip, "ru")
    return [
        replace(
            p,
            words=tuple(
                {"start": w["start"] + shift, "end": w["end"] + shift, "text": w["text"]}
                for w in p.words
            ),
        )
        for p in again
    ]


def _cut(wav: Path, out: Path, offsets: Sequence[int], frames: int) -> None:
    with wave.open(str(wav), "rb") as src, wave.open(str(out), "wb") as dst:
        dst.setparams(src.getparams())
        for offset in offsets:
            src.setpos(offset)
            dst.writeframes(src.readframes(frames))


def _probe_offsets(wav: Path) -> list[int]:
    """Starts of three probe windows around the loudest second in each third of the recording."""
    with wave.open(str(wav), "rb") as wf:
        total, window = wf.getnframes(), PROBE_S * RATE
        if total <= window * 3:
            return list(range(0, total, window))

        def energy(offset: int) -> float:
            wf.setpos(offset)
            second = array("h", wf.readframes(RATE))
            return math.sumprod(second, second)

        low, high = int(total * 0.05), int(total * 0.95) - RATE
        third = (high - low) // 3
        offsets: set[int] = set()
        for i, quiet_default in enumerate((0.15, 0.5, 0.85)):
            loudest = max((low + i * third + j * (third // 6) for j in range(6)), key=energy)
            is_quiet = energy(loudest) < 50**2 * RATE
            second = round(total * quiet_default) if is_quiet else loudest
            offsets.add(max(0, min(total - window, second + RATE // 2 - window // 2)))
    return sorted(offsets)


@cache
def _runtime() -> _Runtime:
    mx, nn = importlib.import_module("mlx.core"), importlib.import_module("mlx.nn")
    gigaam = importlib.import_module("gigaam_mlx")
    mx.set_cache_limit(256 * 1024 * 1024)
    _ensure_model_files(CACHE, mx, nn)
    model = importlib.import_module("gigaam_mlx.zapformer").GigaAMMultilingualV2MLX()
    _quantize(model, nn)
    model.load_weights(str(CACHE / WEIGHTS))
    _pad_conv1_with_silence(model.encoder.encoder_embed.conv1, mx, nn)
    model.eval()
    tokenizer = importlib.import_module("sentencepiece").SentencePieceProcessor(
        model_file=str(CACHE / "tokenizer.model")
    )
    vad = gigaam.load_vad_model(repo_id=str(_hf_snapshot(VAD_REPO)))
    return _Runtime(mx, gigaam, model, tokenizer, vad)


def _hf_snapshot(repo_id: str) -> Path:
    hub = importlib.import_module("huggingface_hub")
    try:
        return Path(hub.snapshot_download(repo_id, local_files_only=True))
    except FileNotFoundError:
        return Path(hub.snapshot_download(repo_id))


def _ensure_model_files(target: Path, mx: Any, nn: Any) -> None:
    """Create only the missing files: the others may be fine-tuned weights with no other copy."""
    paths = [target / name for name in MODEL_FILES]
    missing = [path for path in paths if not path.is_file() or not path.stat().st_size]
    if not missing:
        return
    src = _hf_snapshot(REPO)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gigaam-", dir=target.parent) as tmp:
        for path in missing:
            staged = Path(tmp) / path.name
            if path.name == WEIGHTS:
                _build_weights(src, staged, mx, nn)
            else:
                shutil.copy2(src / path.name, staged)
            os.replace(staged, path)
    mx.clear_cache()


def _build_weights(src: Path, out: Path, mx: Any, nn: Any) -> None:
    gigaam = importlib.import_module("gigaam_mlx")
    model, _ = gigaam.load_model("multilingual_v2", repo_id=str(src), dtype="float32")
    _quantize(model, nn)
    flat = importlib.import_module("mlx.utils").tree_flatten(model.parameters())
    mx.save_safetensors(str(out), dict(flat))


def _quantize(model: Any, nn: Any) -> None:
    def fits(path: str, module: Any) -> bool:
        width = module.weight.shape[-1] if isinstance(module, nn.Linear) else 0
        kept_exact = any(part in path for part in ("language", "head", "joint"))
        return width >= 256 and width % 32 == 0 and not kept_exact

    nn.quantize(model, group_size=32, bits=8, class_predicate=fits)


def _pad_conv1_with_silence(conv1: Any, mx: Any, nn: Any) -> None:
    """Pad log-mels with silence: upstream pads with 0.0, a loud impulse before every segment.

    Whole segments only: `stream_forward` passes cached frames where this expects the pad.
    """

    def call(self: Any, x: Any) -> Any:
        pad = [(0, 0), (2, 0), (1, 1), (0, 0)]
        return nn.Conv2d.__call__(self, mx.pad(x[:, 2:, 1:-1], pad, constant_values=LOG_MEL_FLOOR))

    conv1.__class__ = type("SilencePaddedConv2d", (nn.Conv2d,), {"__call__": call})


def _ru_language_hint(model: Any, mx: Any) -> str:
    """Fine-tuned weights already blend English into slot 1 (ru), so "ru-en" would mix it twice."""
    weight = model.language_embedding.weight
    return "ru" if mx.allclose(weight[0], weight[1], atol=1e-4).item() else "ru-en"
