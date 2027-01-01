"""GigaAM on MLX. Its packages ship no types, so their `Any` stays in this file."""

import importlib
import math
import os
import re
import shutil
import tempfile
import wave
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any, Literal, NamedTuple

from . import Word
from .media import RATE

LANGS = frozenset("ru en kk ky uz be fr es ba ka hy ro tk az tg de it nl pl pt tt".split())
CACHE = Path.home() / ".cache/transcribe/gigaam-int8/multilingual_v2"
REPO, VAD_REPO = "aystream/GigaAM-Multilingual-v2-mlx", "aystream/GigaAM-VAD-mlx"
WEIGHTS = "weights_int8_gs32_fp32.safetensors"
LOG_MEL_FLOOR = math.log(1e-9)
LATIN_RETRY_MAX_S = 2.0
PROBE = 8 * RATE
_EN_STOPWORDS = frozenset(
    (
        "the be to of and a in that have i it for not on with he as you do at this but his by "
        "from they we say her she or an will my one all would there their what so up out if "
        "about who get which go me is are was were can your has had no yes"
    ).split()
)


class _Runtime(NamedTuple):
    gigaam: Any
    model: Any
    tokenizer: Any
    vad: Any
    ru_hint: str


def detect_language(text: str) -> Literal["ru", "en", "mixed", "auto"]:
    cyrillic, latin = len(re.findall(r"[А-Яа-яЁё]", text)), len(re.findall(r"[A-Za-z]", text))
    if cyrillic + latin < 20:
        return "auto"
    share = cyrillic / (cyrillic + latin)
    if share >= 0.2:
        return "mixed" if share <= 0.8 else "ru"
    words = re.findall(r"[a-z]+", text.lower())
    accented = len(re.findall(r"[À-ÖØ-öø-ÿĀ-ž]", text))
    common = sum(word in _EN_STOPWORDS for word in words)
    is_english = len(words) >= 8 and accented < 0.02 * latin and common >= 0.2 * len(words)
    return "en" if share < 0.05 and is_english else "auto"


def transcribe(wav: Path, lang: str) -> tuple[list[Word], str]:
    """Words and their language; "auto" is settled by three short clips."""
    rt = _runtime()
    if lang == "auto":
        with wave.open(str(wav), "rb") as src:
            total = src.getnframes()
        middles = [round(total * part) - PROBE // 2 for part in (0.2, 0.5, 0.8)]
        probe = _recognize_clip(rt, wav, middles if total > PROBE * 3 else [0], PROBE, "auto")
        lang = detect_language(_text(probe)).replace("mixed", "ru")
    rows = _recognize(rt, wav, rt.ru_hint if lang == "ru" else lang, vad=rt.vad)
    heard = detect_language(_text(rows))
    if lang == heard == "ru":
        words = [word for row in rows for word in _retry_as_russian(rt, wav, row)]
    else:
        words = [word for row in rows for word in _words(row)]
    return sorted(words, key=lambda w: w["start"]), heard if lang == "auto" else lang


def _text(rows: Sequence[Any]) -> str:
    return " ".join(row["text"] for row in rows)


def _words(row: Any, shift: float = 0.0) -> list[Word]:
    return [
        {"start": w["start"] + shift, "end": w["end"] + shift, "text": w["text"].strip()}
        for w in row.get("words", ())
        if w["text"].strip()
    ]


def _recognize(rt: _Runtime, wav: Path, language: str, *, vad: Any = False) -> list[Any]:
    return rt.gigaam.transcribe_file(
        str(wav),
        model=rt.model,
        tokenizer=rt.tokenizer,
        vad=vad,
        batch_size=12,
        word_timestamps=True,
        language=language,
        verbose=False,
    )


def _recognize_clip(
    rt: _Runtime, wav: Path, offsets: Sequence[int], frames: int, language: str
) -> list[Any]:
    """Recognize only these parts of the recording, joined together."""
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "clip.wav"
        with wave.open(str(wav), "rb") as src, wave.open(str(clip), "wb") as dst:
            dst.setparams(src.getparams())
            for offset in offsets:
                src.setpos(offset)
                dst.writeframes(src.readframes(frames))
        return _recognize(rt, clip, language)


def _retry_as_russian(rt: _Runtime, wav: Path, row: Any) -> list[Word]:
    """The ru-en hint makes the model hear short Russian replies and noise as "Yeah" or "Mm-hmm"."""
    start, length = row["start"], row["end"] - row["start"]
    is_latin = re.search(r"[A-Za-z]", row["text"]) and not re.search(r"[А-Яа-яЁё]", row["text"])
    if not is_latin or length > LATIN_RETRY_MAX_S:
        return _words(row)
    again = _recognize_clip(rt, wav, [round(start * RATE)], round(length * RATE), "ru")
    return [word for part in again for word in _words(part, start)]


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
    # Fine-tuned weights already blend English into slot 1 (ru): "ru-en" would mix it twice.
    slots = model.language_embedding.weight
    ru_hint = "ru" if mx.allclose(slots[0], slots[1], atol=1e-4).item() else "ru-en"
    return _Runtime(gigaam, model, tokenizer, vad, ru_hint)


def _hf_snapshot(repo_id: str) -> Path:
    hub = importlib.import_module("huggingface_hub")
    try:
        return Path(hub.snapshot_download(repo_id, local_files_only=True))
    except FileNotFoundError:
        return Path(hub.snapshot_download(repo_id))


def _ensure_model_files(target: Path, mx: Any, nn: Any) -> None:
    """Create only the missing files: the others may be fine-tuned weights with no other copy."""
    target.mkdir(parents=True, exist_ok=True)
    for path in (target / name for name in ("tokenizer.model", "config.json", WEIGHTS)):
        if path.is_file():
            continue
        staged = path.with_name(f"new-{path.name}")
        if path.name == WEIGHTS:
            _build_weights(_hf_snapshot(REPO), staged, mx, nn)
        else:
            shutil.copy2(_hf_snapshot(REPO) / path.name, staged)
        os.replace(staged, path)


def _build_weights(src: Path, out: Path, mx: Any, nn: Any) -> None:
    gigaam = importlib.import_module("gigaam_mlx")
    model, _ = gigaam.load_model("multilingual_v2", repo_id=str(src), dtype="float32")
    _quantize(model, nn)
    flat = importlib.import_module("mlx.utils").tree_flatten(model.parameters())
    mx.save_safetensors(str(out), dict(flat))


def _quantize(model: Any, nn: Any) -> None:
    def fits(path: str, module: Any) -> bool:
        kept_exact = any(part in path for part in ("language", "head", "joint"))
        return isinstance(module, nn.Linear) and not kept_exact

    nn.quantize(model, group_size=32, bits=8, class_predicate=fits)


def _pad_conv1_with_silence(conv1: Any, mx: Any, nn: Any) -> None:
    """Pad log-mels with silence: upstream pads with 0.0, a loud impulse before every segment.

    Whole segments only: `stream_forward` passes cached frames where this expects the pad.
    """

    def call(self: Any, x: Any) -> Any:
        pad = [(0, 0), (2, 0), (1, 1), (0, 0)]
        return nn.Conv2d.__call__(self, mx.pad(x[:, 2:, 1:-1], pad, constant_values=LOG_MEL_FLOOR))

    conv1.__class__ = type("SilencePaddedConv2d", (nn.Conv2d,), {"__call__": call})
