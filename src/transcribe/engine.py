"""Run local GigaAM (MLX) / FluidAudio ASR and FluidAudio speaker diarization."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Callable
import json
import math
import tempfile
import time
import re
import subprocess

GIGAAM_MODELS = ("multilingual_v2", "v4_rnnt", "v4_ctc")
PARAKEET_MODELS = ("ultra", "v3", "v2")
ASR_ENGINES = ("auto", "gigaam", "parakeet")
ASR_MODELS = ("auto", *GIGAAM_MODELS, *PARAKEET_MODELS)

_GIGAAM_CACHE: dict[tuple[str, str], tuple[Any, Any, Any]] = {}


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


def _load_gigaam_bundle(model_name: str, dtype: str = "float16") -> tuple[Any, Any, Any]:
    key = (model_name, dtype)
    cached = _GIGAAM_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from gigaam_mlx import load_model, load_vad_model
    except ImportError as exc:
        raise EngineError(
            "asr",
            f"gigaam-mlx не установлен в окружении: {exc}; переустановите transcribe или укажите --engine parakeet",
        ) from exc
    model, tokenizer = load_model(model_name, dtype=dtype)
    vad = load_vad_model()
    _GIGAAM_CACHE[key] = (model, tokenizer, vad)
    return model, tokenizer, vad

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


class FluidAudioEngine:
    """Единый оркестратор локального ASR (GigaAM MLX / FluidAudio) и диаризации."""

    def __init__(self, *, binary: Path, model: str = "v3",
                 diar_mode: str = "streaming", asr_engine: str = "parakeet",
                 gigaam_dtype: str = "float16"):
        self.binary = binary
        self.model = model
        self.diar_mode = diar_mode
        self.asr_engine = asr_engine
        self.gigaam_dtype = gigaam_dtype

    def transcribe(self, wav: Path, *, lang: str = "auto",
                   speakers: str = "auto",
                   on_stage: Callable[[str], None] | None = None) -> Transcript:
        num_speakers = parse_speakers(speakers)
        resolved_engine, resolved_model = resolve_asr_target(self.asr_engine, self.model, lang)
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
                    asr_data = self._run_gigaam(wav, resolved_model, lang)
                    asr_s = time.perf_counter() - t0_asr
                    words = _normalize_gigaam_words(asr_data)
                else:
                    asr_data = self._run_transcribe(wav, lang)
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

        lang_out = _resolve_language(lang, asr_data.get("language"), " ".join(w["text"] for w in words))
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
                          diar_status=diar_status, diar_error=diar_error)

    def _run_gigaam(self, wav: Path, model_name: str, lang: str) -> dict:
        try:
            import mlx.core as mx
            from gigaam_mlx import transcribe_file
        except ImportError as exc:
            raise EngineError(
                "asr",
                f"gigaam-mlx не установлен в окружении: {exc}; переустановите transcribe или укажите --engine parakeet",
            ) from exc

        model, tokenizer, vad = _load_gigaam_bundle(model_name, self.gigaam_dtype)
        language = _gigaam_language_arg(model_name, lang)
        try:
            segments = transcribe_file(
                str(wav),
                model=model,
                tokenizer=tokenizer,
                dtype=self.gigaam_dtype,
                verbose=False,
                batch_size=4,
                vad=vad,
                word_timestamps=True,
                language=language,
            )
        except Exception as exc:
            raise EngineError("asr", f"gigaam-mlx ошибка распознавания: {exc}") from exc
        finally:
            mx.clear_cache()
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
