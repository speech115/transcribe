"""Run local GigaAM (MLX) / FluidAudio ASR and FluidAudio speaker diarization."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Callable
import json
import math
import os
import shutil
import tempfile
import time
import re
import subprocess
import wave

GIGAAM_MODELS = ("multilingual_v2", "v4_rnnt", "v4_ctc")
PARAKEET_MODELS = ("ultra", "v3", "v2")
ASR_ENGINES = ("auto", "gigaam", "parakeet")
ASR_MODELS = ("auto", *GIGAAM_MODELS, *PARAKEET_MODELS)
GIGAAM_PRECISIONS = ("auto", "int8", "fp16")

GIGAAM_INT8_CACHE_ROOT = Path.home() / ".cache" / "transcribe" / "gigaam-int8"
GIGAAM_REPOS = {
    "multilingual_v2": "aystream/GigaAM-Multilingual-v2-mlx",
    "v4_rnnt": "aystream/GigaAM-v4-e2e-rnnt-mlx",
    "v4_ctc": "aystream/GigaAM-v4-e2e-ctc-mlx",
}
GIGAAM_VAD_REPO = "aystream/GigaAM-VAD-mlx"

_GIGAAM_CACHE: dict[tuple[str, str], tuple[Any, Any, Any]] = {}


def resolve_gigaam_precision(model: str, precision: str = "auto") -> str:
    """Resolve effective GigaAM precision ('int8' or 'fp16')."""
    if precision not in GIGAAM_PRECISIONS:
        raise EngineError("input", f"неподдерживаемая точность: {precision}")
    if precision == "auto":
        return "int8" if model == "multilingual_v2" else "fp16"
    return precision


def _resolve_hf_snapshot(repo_id: str) -> str:
    """Resolve HuggingFace repo from local cache first, downloading only on cache miss."""
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo_id, local_files_only=True)
    except Exception:
        return snapshot_download(repo_id)


def _int8_quant_predicate(path: str, mod: Any) -> bool:
    import mlx.nn as nn
    if not isinstance(mod, nn.Linear):
        return False
    if "language" in path or "head" in path or "joint" in path:
        return False
    return mod.weight.shape[-1] % 64 == 0 and mod.weight.shape[-1] >= 256


def _ensure_multilingual_int8_dir() -> Path:
    """Build or reuse pre-quantized INT8 safetensors cache for Multilingual-v2."""
    target_dir = GIGAAM_INT8_CACHE_ROOT / "multilingual_v2"
    required = ("weights_int8.safetensors", "tokenizer.model", "config.json")
    if all((target_dir / name).is_file() and (target_dir / name).stat().st_size > 0 for name in required):
        return target_dir

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from huggingface_hub import snapshot_download
    from gigaam_mlx import load_model

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    repo_id = GIGAAM_REPOS["multilingual_v2"]

    def _quantize_from(src_dir: Path) -> None:
        model, _ = load_model("multilingual_v2", repo_id=str(src_dir), dtype="float16")
        nn.quantize(model, group_size=64, bits=8, class_predicate=_int8_quant_predicate)
        mx.eval(model.parameters())
        staging = target_dir.parent / f".multilingual_v2.{os.getpid()}"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            mx.save_safetensors(str(staging / "weights_int8.safetensors"), dict(tree_flatten(model.parameters())))
            shutil.copy2(src_dir / "tokenizer.model", staging / "tokenizer.model")
            shutil.copy2(src_dir / "config.json", staging / "config.json")
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            os.replace(staging, target_dir)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            del model
            mx.clear_cache()

    try:
        local_hf = snapshot_download(repo_id, local_files_only=True)
    except Exception:
        local_hf = None

    if local_hf is not None:
        _quantize_from(Path(local_hf))
    else:
        with tempfile.TemporaryDirectory(prefix="gigaam-fp16-") as tmp_dir:
            dl_dir = snapshot_download(repo_id, local_dir=tmp_dir)
            _quantize_from(Path(dl_dir))
    return target_dir


def resolve_asr_target(asr_engine: str, asr_model: str, lang: str = "auto") -> tuple[str, str]:
    """Resolve (engine, model) from user flags and language."""
    if asr_engine not in ASR_ENGINES:
        raise EngineError("input", f"неподдерживаемый движок ASR: {asr_engine}")
    if asr_model not in ASR_MODELS:
        raise EngineError("input", f"неподдерживаемая модель ASR: {asr_model}")

    if asr_engine == "auto":
        if asr_model in GIGAAM_MODELS:
            return "gigaam", asr_model
        if asr_model in PARAKEET_MODELS:
            return "parakeet", asr_model
        if lang == "en":
            return "parakeet", "v3"
        return "gigaam", "multilingual_v2"

    if asr_engine == "gigaam":
        model = "multilingual_v2" if asr_model == "auto" else asr_model
        if model not in GIGAAM_MODELS:
            raise EngineError("input", f"модель {asr_model} несовместима с движком gigaam")
        return "gigaam", model

    model = "v3" if asr_model == "auto" else asr_model
    if model not in PARAKEET_MODELS:
        raise EngineError("input", f"модель {asr_model} несовместима с движком parakeet")
    return "parakeet", model


def _gigaam_language_arg(model: str, lang: str) -> str | None:
    if model != "multilingual_v2":
        return None
    if lang == "ru":
        return "ru-en"
    if lang == "auto":
        return "auto"
    return lang


def _load_gigaam_bundle(model_name: str, precision: str = "auto") -> tuple[Any, Any, Any]:
    eff_precision = resolve_gigaam_precision(model_name, precision)
    key = (model_name, eff_precision)
    cached = _GIGAAM_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import mlx.core as mx
        import mlx.nn as nn
        import sentencepiece as spm
        from gigaam_mlx import load_model, load_vad_model
        from gigaam_mlx.zapformer import GigaAMMultilingualV2MLX
    except ImportError as exc:
        raise EngineError(
            "asr",
            f"gigaam-mlx не установлен в окружении: {exc}; переустановите transcribe или укажите --engine parakeet",
        ) from exc

    mx.set_cache_limit(256 * 1024 * 1024)
    if model_name == "multilingual_v2" and eff_precision == "int8":
        int8_dir = _ensure_multilingual_int8_dir()
        model = GigaAMMultilingualV2MLX()
        nn.quantize(model, group_size=64, bits=8, class_predicate=_int8_quant_predicate)
        model.load_weights(str(int8_dir / "weights_int8.safetensors"))
        model.eval()
        tokenizer = spm.SentencePieceProcessor(model_file=str(int8_dir / "tokenizer.model"))
    else:
        snap_dir = _resolve_hf_snapshot(GIGAAM_REPOS[model_name])
        model, tokenizer = load_model(model_name, repo_id=snap_dir, dtype="float16")
        if eff_precision == "int8":
            nn.quantize(model, group_size=64, bits=8, class_predicate=_int8_quant_predicate)
            mx.eval(model.parameters())

    vad = load_vad_model(repo_id=_resolve_hf_snapshot(GIGAAM_VAD_REPO))
    _GIGAAM_CACHE[key] = (model, tokenizer, vad)
    return model, tokenizer, vad


def _read_audio_16k(wav: Path):
    import numpy as np
    from gigaam_mlx.audio import SAMPLE_RATE, load_audio
    try:
        with wave.open(str(wav), "rb") as wf:
            if (
                wf.getnchannels() == 1
                and wf.getsampwidth() == 2
                and wf.getframerate() == SAMPLE_RATE
                and wf.getcomptype() == "NONE"
            ):
                return np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    except (OSError, EOFError, wave.Error):
        pass
    return load_audio(str(wav))


def _prepare_gigaam_chunks(wav: Path, vad: Any) -> tuple[Any, list[tuple[int, dict]]]:
    import numpy as np
    from gigaam_mlx.audio import WIN_LENGTH
    from gigaam_mlx.vad import segment_audio_vad

    audio = _read_audio_16k(wav)
    chunks = segment_audio_vad(audio, vad)
    valid_chunks = []
    for orig_idx, chunk in enumerate(chunks):
        chunk_audio = audio[chunk["start_sample"]:chunk["end_sample"]]
        if len(chunk_audio) < WIN_LENGTH or float(np.max(np.abs(chunk_audio))) < 1e-4:
            continue
        valid_chunks.append((orig_idx, chunk))
    return audio, valid_chunks


def _encode_and_decode_batch(model: Any, mels: list[Any], encode_kwargs: dict[str, Any]) -> tuple[list[int], list[Any]]:
    import mlx.core as mx
    import numpy as np

    if len(mels) == 1:
        encoded, seq_len = model.encode(mx.array(mels[0][np.newaxis]), **encode_kwargs)
        mx.eval(encoded)
        seq_lens = [int(seq_len)]
        decoded = [model.decode_with_timestamps(encoded, seq_lens[0])]
        return seq_lens, decoded

    mel_lens = [m.shape[0] for m in mels]
    pad_t = ((max(mel_lens) + 127) // 128) * 128
    n_mels = mels[0].shape[1]
    batch_np = np.zeros((len(mels), pad_t, n_mels), dtype=np.float32)
    for j, m in enumerate(mels):
        batch_np[j, : m.shape[0], :] = m
    encoded, out_lens = model.encode(
        mx.array(batch_np),
        lengths=mx.array(mel_lens, dtype=mx.int32),
        **encode_kwargs,
    )
    mx.eval(encoded, out_lens)
    seq_lens = [int(v) for v in out_lens.tolist()]
    decoded = model.decode_batch(encoded, seq_lens)
    return seq_lens, decoded


def _select_probe_chunks(valid_chunks: list[tuple[int, dict]], max_chunks: int = 3) -> list[tuple[int, dict]]:
    if not valid_chunks:
        return []
    candidates = [item for item in valid_chunks if (item[1]["end_sec"] - item[1]["start_sec"]) >= 1.0]
    if not candidates:
        candidates = valid_chunks
    n = len(candidates)
    if n <= max_chunks:
        return list(candidates)
    indices = sorted({0, n // 2, n - 1})
    return [candidates[i] for i in indices[:max_chunks]]


_EN_STOPWORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "is", "are", "was", "were", "can", "your", "has", "had", "no", "yes",
})


def _classify_probe_language(text: str) -> str:
    """Classify short probe transcript as 'ru', 'en', or 'auto' for ASR routing."""
    cyr = len(re.findall(r"[А-Яа-яЁё]", text or ""))
    lat = len(re.findall(r"[A-Za-z]", text or ""))
    total = cyr + lat
    if total < 30:
        return "auto"
    if cyr >= 15 and (cyr / total) >= 0.20:
        return "ru"
    if (cyr / total) < 0.05:
        diac = len(re.findall(r"[À-ÖØ-öø-ÿĀ-ž]", text or ""))
        words = re.findall(r"[a-z]+", (text or "").lower())
        if len(words) >= 8 and (diac / max(lat, 1)) < 0.02:
            stop_ratio = sum(1 for w in words if w in _EN_STOPWORDS) / len(words)
            if stop_ratio >= 0.20:
                return "en"
    return "auto"


def _transcribe_gigaam_fast(
    wav: Path,
    model: Any,
    tokenizer: Any,
    vad: Any,
    *,
    language: str | None,
    batch_size: int,
    preloaded_audio: Any = None,
    preloaded_chunks: list[tuple[int, dict]] | None = None,
) -> list[dict]:
    import mlx.core as mx
    from gigaam_mlx.audio import compute_mel
    from gigaam_mlx.timestamps import compute_frame_shift, frames_to_words

    if preloaded_audio is not None and preloaded_chunks is not None:
        audio, valid_chunks = preloaded_audio, preloaded_chunks
    else:
        audio, valid_chunks = _prepare_gigaam_chunks(wav, vad)
    if not valid_chunks:
        return []

    has_lang = getattr(model, "language_embedding", None) is not None
    encode_kwargs = {"language": language} if (has_lang and language is not None) else {}
    ordered = sorted(
        valid_chunks,
        key=lambda item: item[1]["end_sample"] - item[1]["start_sample"],
        reverse=True,
    )
    completed: list[tuple[int, dict]] = []
    try:
        for b_idx, b_start in enumerate(range(0, len(ordered), batch_size)):
            batch_items = ordered[b_start : b_start + batch_size]
            prepared: list[tuple[int, dict, Any]] = []
            for orig_idx, chunk in batch_items:
                mel = compute_mel(audio[chunk["start_sample"]:chunk["end_sample"]])
                if mel.shape[0] > 0:
                    prepared.append((orig_idx, chunk, mel))
            if not prepared:
                continue

            seq_lens, decoded = _encode_and_decode_batch(model, [m for _, _, m in prepared], encode_kwargs)

            for (orig_idx, chunk, _), (tokens, frames), seq_len in zip(prepared, decoded, seq_lens):
                text = tokenizer.decode(list(tokens))
                if not text.strip():
                    continue
                chunk_samples = chunk["end_sample"] - chunk["start_sample"]
                frame_shift = compute_frame_shift(chunk_samples, seq_len)
                raw_words = frames_to_words(tokenizer, tokens, frames, frame_shift)
                seg_start = chunk["start_sec"]
                seg_end = chunk["end_sec"]
                words = []
                for w in raw_words:
                    w_start = max(seg_start, min(round(w["start"] + seg_start, 3), seg_end))
                    w_end = max(w_start, min(round(w["end"] + seg_start, 3), seg_end))
                    words.append({"text": w["text"], "start": w_start, "end": w_end})
                completed.append((orig_idx, {"start": seg_start, "end": seg_end, "text": text, "words": words}))

            if (b_idx + 1) % 4 == 0:
                mx.clear_cache()
    finally:
        mx.clear_cache()

    completed.sort(key=lambda item: item[0])
    return [seg for _, seg in completed]

def detect_language(text: str) -> str:
    cyr, lat = len(re.findall(r"[А-Яа-яЁё]", text or "")), len(re.findall(r"[A-Za-z]", text or ""))
    total = cyr + lat
    if total < 20:
        return "auto"
    if cyr / total >= .2 and lat / total >= .2:
        return "mixed"
    if cyr / total >= .5:
        return "ru"
    return "en"

class EngineError(Exception):
    """Провал прогона. stage: "input" | "asr" | "diar" | "parse"."""

    def __init__(self, stage: str, reason: str):
        super().__init__(f"[{stage}] {reason}")
        self.stage = stage
        self.reason = reason


def parse_speakers(value: str) -> int | None:
    if value == "auto":
        return -1
    if value == "off":
        return None
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,9}", value) and int(value) > 0:
        return int(value)
    raise EngineError("input", "--speakers: укажите auto, off или положительное целое число")


@dataclass(frozen=True)
class Transcript:
    words: list = field(default_factory=list)        # [{"start", "end", "text"}]
    segments: list = field(default_factory=list)     # [(start, end, "S<n>", quality)]
    speakers: int = 1
    language: str = "auto"
    engine: str = ""
    asr_s: float = 0.0
    diar_s: float | None = None
    diar_mode: str | None = None
    diar_status: str = "skipped"
    diar_error: str | None = None
    precision: str | None = None
    asr_engine: str | None = None
    asr_model: str | None = None


class FluidAudioEngine:
    """Единый оркестратор локального ASR (GigaAM MLX / FluidAudio) и диаризации."""

    def __init__(self, *, binary: Path, model: str = "v3",
                 diar_mode: str = "streaming", asr_engine: str = "parakeet",
                 gigaam_dtype: str = "float16", gigaam_precision: str = "auto"):
        self.binary = binary
        self.model = model
        self.diar_mode = diar_mode
        self.asr_engine = asr_engine
        self.gigaam_dtype = gigaam_dtype
        self.gigaam_precision = gigaam_precision

    def transcribe(self, wav: Path, *, lang: str = "auto",
                   speakers: str = "auto",
                   on_stage: Callable[[str], None] | None = None) -> Transcript:
        num_speakers = parse_speakers(speakers)
        resolved_engine, resolved_model = resolve_asr_target(self.asr_engine, self.model, lang)
        effective_lang = lang
        preloaded_audio = None
        preloaded_chunks = None

        if self.asr_engine == "auto" and self.model == "auto" and lang == "auto":
            detected, preloaded_audio, preloaded_chunks = self._probe_gigaam_language(wav, resolved_model)
            if detected == "en":
                resolved_engine, resolved_model = "parakeet", "v3"
                effective_lang = "en"
                preloaded_audio = None
                preloaded_chunks = None
            elif detected == "ru":
                resolved_engine, resolved_model = "gigaam", "multilingual_v2"
                effective_lang = "ru"

        diar_s = None
        # MLX runs on Metal GPU; keep FluidAudio offline diarizer off-GPU so both overlap cleanly.
        parallel = num_speakers is not None and (
            resolved_engine == "gigaam" or self.diar_mode == "streaming"
        )
        diar_compute_units = (
            "ane" if (resolved_engine == "gigaam" and self.diar_mode == "offline") else None
        )
        cancel = Event()

        def diarize():
            nonlocal diar_s
            started = time.perf_counter()
            try:
                if diar_compute_units is not None:
                    return self._run_process(
                        wav,
                        num_speakers,
                        cancel=cancel if parallel else None,
                        compute_units=diar_compute_units,
                    )
                return self._run_process(wav, num_speakers, cancel=cancel if parallel else None)
            finally:
                diar_s = time.perf_counter() - started

        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                future = pool.submit(diarize) if parallel else None
                if on_stage:
                    on_stage("asr")
                t0_asr = time.perf_counter()
                if resolved_engine == "gigaam":
                    if preloaded_audio is not None and preloaded_chunks is not None:
                        asr_data = self._run_gigaam(
                            wav,
                            resolved_model,
                            effective_lang,
                            preloaded_audio=preloaded_audio,
                            preloaded_chunks=preloaded_chunks,
                        )
                    else:
                        asr_data = self._run_gigaam(wav, resolved_model, effective_lang)
                    asr_s = time.perf_counter() - t0_asr
                    words = _normalize_gigaam_words(asr_data)
                else:
                    asr_data = self._run_transcribe(wav, effective_lang)
                    asr_s = time.perf_counter() - t0_asr
                    words = _normalize_words(asr_data)
                if not words:
                    raise EngineError("asr", "ASR вернул пустой результат")

                segments = []
                diar_status, diar_error = "skipped", None
                if num_speakers is not None:
                    if on_stage and (future is None or not future.done()):
                        on_stage("diar")
                    try:
                        diar_data = future.result() if future is not None else diarize()
                        segments, n_speakers = _normalize_diar(diar_data)
                        diar_status = "success"
                    except EngineError as exc:
                        if num_speakers == -1:
                            n_speakers = 1
                            diar_status = "failed"
                            diar_error = " ".join(exc.reason.split())[:500]
                        else:
                            raise
                else:
                    n_speakers = 0
            finally:
                cancel.set()
        n_speakers = max(n_speakers, 1)

        lang_out = _resolve_language(effective_lang, asr_data.get("language"), " ".join(w["text"] for w in words))
        multi = n_speakers > 1
        asr_label = (
            f"gigaam-mlx-{resolved_model}"
            if resolved_engine == "gigaam"
            else f"fluidaudio-parakeet-{resolved_model}"
        )
        engine = f"{asr_label} + fluidaudio-{self.diar_mode}" if multi else asr_label

        return Transcript(words=words, segments=segments, speakers=n_speakers,
                          language=lang_out,
                          engine=engine,
                          asr_s=asr_s, diar_s=diar_s,
                          diar_mode=(self.diar_mode if speakers != "off" else None),
                          diar_status=diar_status, diar_error=diar_error,
                          precision=(resolve_gigaam_precision(resolved_model, self.gigaam_precision)
                                     if resolved_engine == "gigaam" else None),
                          asr_engine=resolved_engine,
                          asr_model=resolved_model)

    def _probe_gigaam_language(
        self, wav: Path, model_name: str
    ) -> tuple[str, Any, list[tuple[int, dict]]]:
        import mlx.core as mx
        from gigaam_mlx.audio import compute_mel

        eff_precision = resolve_gigaam_precision(model_name, self.gigaam_precision)
        model, tokenizer, vad = _load_gigaam_bundle(model_name, eff_precision)
        audio, valid_chunks = _prepare_gigaam_chunks(wav, vad)
        probe_items = _select_probe_chunks(valid_chunks, max_chunks=3)
        if not probe_items:
            return "auto", audio, valid_chunks
        mels = [
            compute_mel(audio[chunk["start_sample"]:chunk["end_sample"]])
            for _, chunk in probe_items
        ]
        mels = [m for m in mels if m.shape[0] > 0]
        if not mels:
            return "auto", audio, valid_chunks
        has_lang = getattr(model, "language_embedding", None) is not None
        encode_kwargs = {"language": "auto"} if has_lang else {}
        try:
            _, decoded = _encode_and_decode_batch(model, mels, encode_kwargs)
            probe_text = " ".join(tokenizer.decode(list(tokens)).strip() for tokens, _ in decoded)
        finally:
            mx.clear_cache()
        return _classify_probe_language(probe_text), audio, valid_chunks

    def _run_gigaam(
        self,
        wav: Path,
        model_name: str,
        lang: str,
        *,
        preloaded_audio: Any = None,
        preloaded_chunks: list[tuple[int, dict]] | None = None,
    ) -> dict:
        eff_precision = resolve_gigaam_precision(model_name, self.gigaam_precision)
        model, tokenizer, vad = _load_gigaam_bundle(model_name, eff_precision)
        language = _gigaam_language_arg(model_name, lang)
        batch_size = 12 if eff_precision == "int8" else 16
        try:
            segments = _transcribe_gigaam_fast(
                wav,
                model,
                tokenizer,
                vad,
                language=language,
                batch_size=batch_size,
                preloaded_audio=preloaded_audio,
                preloaded_chunks=preloaded_chunks,
            )
        except EngineError:
            raise
        except Exception as exc:
            raise EngineError("asr", f"gigaam-mlx ошибка распознавания: {exc}") from exc
        return {"segments": segments}

    def _run_transcribe(self, wav: Path, lang: str) -> dict:
        model_version = "v3" if self.model == "auto" else self.model
        cmd = [str(self.binary), "transcribe", str(wav), "--word-timestamps", "--model-version", model_version]
        if lang != "auto":
            cmd += ["--language", lang]
        return _run_json(cmd, "asr", "--output-json")

    def _run_process(self, wav: Path, num: int, *, cancel: Event | None = None,
                     compute_units: str | None = None) -> dict:
        cmd = [str(self.binary), "process", str(wav), "--mode", self.diar_mode]
        if compute_units is not None and self.diar_mode == "offline":
            cmd += ["--compute-units", compute_units]
        if num > 0:
            cmd += (["--num-clusters", str(num)] if self.diar_mode == "streaming" else ["--num-speakers", str(num)])
        return _run_json(cmd, "diar", "--output", cancel=cancel)


def _run_json(cmd: list[str], stage: str, output_flag: str, *, cancel: Event | None = None) -> dict:
    try:
        with tempfile.NamedTemporaryFile(prefix=f"engine_{stage}_", suffix=".json") as tmp:
            _run([*cmd, output_flag, tmp.name], stage, cancel=cancel)
            data = json.loads(Path(tmp.name).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise EngineError("parse", f"не удалось прочитать ответ движка: {exc}") from exc
    if not isinstance(data, dict):
        raise EngineError("parse", "ответ движка не JSON-объект")
    return data


def _resolve_language(lang: str, engine_lang, text: str) -> str:
    if lang != "auto":
        return lang
    if isinstance(engine_lang, str) and engine_lang.lower() != "auto":
        return engine_lang
    return detect_language(text)


def _normalize_words(asr_data: dict) -> list:
    try:
        words = [{"start": float(w["startTime"]), "end": float(w["endTime"]), "text": w["word"]}
                 for w in asr_data["wordTimings"]]
        for w in words:
            if not (math.isfinite(w["start"]) and math.isfinite(w["end"])
                    and 0 <= w["start"] <= w["end"]
                    and isinstance(w["text"], str) and w["text"].strip()):
                raise ValueError("некорректные таймкоды или текст слова")
        return sorted(words, key=lambda w: w["start"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError("parse", f"некорректные wordTimings: {exc}") from exc


def _normalize_gigaam_words(asr_data: dict) -> list:
    try:
        segments = asr_data["segments"]
        words = []
        for seg in segments:
            for w in seg.get("words", []):
                text = w["text"]
                if not isinstance(text, str) or not text.strip():
                    continue
                start = float(w["start"])
                end = float(w["end"])
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
                    raise ValueError("некорректные таймкоды слова gigaam-mlx")
                words.append({"start": start, "end": end, "text": text})
        return sorted(words, key=lambda w: w["start"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError("parse", f"некорректные words gigaam-mlx: {exc}") from exc


def _normalize_diar(diar_data: dict) -> tuple:
    try:
        raw = [(float(s["startTimeSeconds"]), float(s["endTimeSeconds"]),
                s["speakerId"], float(s.get("qualityScore", 1.0))) for s in diar_data["segments"]]
        for start, end, speaker, quality in raw:
            if not (all(math.isfinite(v) for v in (start, end, quality)) and 0 <= start <= end
                    and isinstance(speaker, (str, int)) and str(speaker).strip()):
                raise ValueError("некорректный сегмент спикера")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise EngineError("parse", f"некорректные segments: {exc}") from exc
    raw.sort(key=lambda t: t[0])
    label_map = {}
    relabeled = []
    for st, en, spk, quality in raw:
        if spk not in label_map:
            label_map[spk] = f"S{len(label_map) + 1}"
        relabeled.append((st, en, label_map[spk], quality))
    return relabeled, len(label_map)


def _run(cmd: list[str], stage: str, *, cancel: Event | None = None) -> None:
    try:
        if cancel is None:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            return
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            try:
                while True:
                    if cancel.is_set():
                        raise EngineError(stage, "обработка отменена")
                    try:
                        stdout, stderr = process.communicate(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            except BaseException:
                process.kill()
                process.communicate()
                raise
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, cmd, output=stdout, stderr=stderr)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise EngineError(stage, detail or f"FluidAudio завершился с кодом {exc.returncode}") from exc
    except OSError as exc:
        raise EngineError(stage, f"не удалось запустить FluidAudio: {exc}") from exc
