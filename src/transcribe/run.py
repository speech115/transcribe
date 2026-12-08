"""Foreground transcription run and artifact generation."""
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
import sys
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Callable
from pathlib import Path
from urllib.parse import urlsplit

from .engine import EngineError, FluidAudioEngine, GIGAAM_PRECISIONS, parse_speakers, resolve_asr_target

BAD_PATH_CHARS_RE = re.compile(r"[\x00-\x1f/:]+")
ARTIFACT_NAMES = ("transcript.md", "transcript.json", "manifest.json", "transcript.srt", "transcript.vtt")


def safe_folder_name(name: str, fallback: str = "transcript") -> str:
    """Human-readable folder name, preserving media title where possible."""
    clean = BAD_PATH_CHARS_RE.sub(" - ", name or "")
    clean = re.sub(r"\s+", " ", clean).strip(" .-_")
    return clean[:180] or fallback


def unique_dir(path: Path) -> Path:
    """Return path, or path (2), path (3), ... when path already exists."""
    if not path.exists():
        return path
    parent = path.parent
    stem = path.name
    index = 2
    while True:
        candidate = parent / f"{stem} ({index})"
        if not candidate.exists():
            return candidate
        index += 1


class RunError(Exception):
    """Любая ошибка прогона; сообщение готово для stderr. Код выхода 1."""


@dataclass(frozen=True)
class RunResult:
    out_dir: Path
    transcript_md: Path
    transcript_json: Path
    manifest: Path
    speakers: int
    duration_s: float
    language: str
    workdir: Path | None = None
    subtitle_paths: tuple[Path, ...] = ()
    diar_error: str | None = None


def format_duration(sec: float) -> str:
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _default_out_root() -> Path:
    env_root = os.environ.get("TRANSCRIBE_OUT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    cfg_file = Path.home() / ".config" / "transcribe" / "out_root"
    try:
        if cfg_file.is_file():
            configured = cfg_file.read_text(encoding="utf-8").strip()
            if configured:
                return Path(configured).expanduser()
    except OSError:
        pass
    return Path.home() / "Downloads" / "transcripts"


DEFAULT_OUT_ROOT = _default_out_root()
_REPO_FLUID = Path(__file__).resolve().parents[2] / "vendor" / "fluidaudiocli"
FLUID = _REPO_FLUID if _REPO_FLUID.exists() else Path(sys.prefix) / "share" / "transcribe" / "vendor" / "fluidaudiocli"


def assign_speaker(w_start: float, w_end: float, diar: list, max_nearest_gap: float = 5.0) -> str | None:
    word_dur = max(w_end - w_start, 0.001)
    overlaps, best, best_ov = [], None, 0.0
    for seg in diar:
        s, e, spk = seg[:3]
        quality = float(seg[3]) if len(seg) > 3 else 1.0
        ov = min(w_end, e) - max(w_start, s)
        if ov > best_ov:
            best_ov, best = ov, spk
        if ov > 0:
            overlaps.append((ov / word_dur, quality, ov, spk))
    if overlaps:
        significant = [item for item in overlaps if item[0] >= 0.35]
        if significant:
            return max(significant, key=lambda item: (item[1], item[0], item[2]))[3]
    if best is not None:
        return best
    nearest, nearest_gap = None, max_nearest_gap
    for seg in diar:
        s, e, spk = seg[:3]
        gap = s - w_end if w_end < s else w_start - e if w_start > e else 0.0
        if gap <= nearest_gap:
            nearest_gap, nearest = gap, spk
    return nearest


def _smooth_clause_speakers(words: list, speakers: list[str | None]) -> list[str | None]:
    """Suppress short mid-clause speaker jitter (< 2 words, < 0.8s) without hiding real turns."""
    if len(words) <= 1:
        return speakers

    clauses: list[list[int]] = []
    cur = [0]
    for i in range(1, len(words)):
        prev_txt = words[i - 1]["text"].strip()
        gap = words[i]["start"] - words[i - 1]["end"]
        if (prev_txt and prev_txt[-1] in ".!?…") or gap > 0.6:
            clauses.append(cur)
            cur = [i]
        else:
            cur.append(i)
    clauses.append(cur)

    smoothed = list(speakers)
    for cl in clauses:
        if len(cl) <= 1:
            continue
        runs: list[list] = []
        for idx in cl:
            sp = smoothed[idx]
            if runs and runs[-1][0] == sp:
                runs[-1][1].append(idx)
            else:
                runs.append([sp, [idx]])
        if len(runs) <= 1:
            continue

        dur_by_spk: dict[str, float] = {}
        for idx in cl:
            sp = smoothed[idx]
            if sp is not None:
                dur_by_spk[sp] = dur_by_spk.get(sp, 0.0) + max(words[idx]["end"] - words[idx]["start"], 0.05)
        dom = max(dur_by_spk, key=dur_by_spk.get) if dur_by_spk else None

        for r_i, (sp, idxs) in enumerate(runs):
            dur = words[idxs[-1]]["end"] - words[idxs[0]]["start"]
            if sp == dom or len(idxs) > 2 or dur >= 0.8:
                continue
            left_sp = runs[r_i - 1][0] if r_i > 0 else None
            right_sp = runs[r_i + 1][0] if r_i + 1 < len(runs) else None
            left_gap = (words[idxs[0]]["start"] - words[idxs[0] - 1]["end"]) if r_i > 0 else 0.0
            right_gap = (words[idxs[-1] + 1]["start"] - words[idxs[-1]]["end"]) if r_i + 1 < len(runs) else 0.0
            if left_sp is not None and right_sp is not None and left_sp == right_sp:
                replacement = left_sp
            elif r_i == 0 and right_sp is not None and right_gap < 0.35:
                replacement = right_sp
            elif r_i == len(runs) - 1 and left_sp is not None and left_gap < 0.35:
                replacement = left_sp
            elif dom is not None and sp != dom and left_gap < 0.35 and right_gap < 0.35:
                replacement = dom
            else:
                continue
            for idx in idxs:
                smoothed[idx] = replacement
    return smoothed


def merge_words_to_turns(words: list, diar: list, max_gap: float = 1.5,
                         max_chars: int = 600, max_duration: float = float("inf")) -> list[dict]:
    if not words:
        return []
    candidates, cursor, nearest_gap = [], 0, 5.0
    diar = sorted(diar, key=lambda seg: seg[0])
    word_speakers: list[str | None] = []
    for word in words:
        while cursor < len(diar) and diar[cursor][0] <= word["end"] + nearest_gap:
            candidates.append(diar[cursor])
            cursor += 1
        candidates = [seg for seg in candidates if seg[1] >= word["start"] - nearest_gap]
        word_speakers.append(assign_speaker(word["start"], word["end"], candidates, nearest_gap))

    if diar:
        word_speakers = _smooth_clause_speakers(words, word_speakers)

    turns = []
    for word, speaker in zip(words, word_speakers):
        text = word["text"].strip()
        last = turns[-1] if turns else None
        if (last is not None and last["speaker"] == speaker
                and word["start"] - last["end"] <= max_gap
                and len(last["text"]) + 1 + len(text) <= max_chars
                and word["end"] - last["start"] <= max_duration):
            last["text"] += " " + text
            last["end"] = max(last["end"], word["end"])
        else:
            turns.append({"speaker": speaker, "start": word["start"], "end": word["end"],
                          "text": text})
    return turns


def _fetch_youtube_audio(url: str, workdir: Path) -> tuple[Path, str]:
    if not shutil.which("yt-dlp"):
        raise RunError("для YouTube нужен yt-dlp (brew install yt-dlp)")
    out_tmpl = str(workdir / "yt_audio.%(ext)s")
    result = _run_checked_tool(
        ["yt-dlp", "--no-simulate", "--print", "after_move:%(title)s",
         "-f", "bestaudio", "-o", out_tmpl, url],
        "yt-dlp не смог скачать аудио")
    files = list(workdir.glob("yt_audio.*"))
    if not files:
        raise RunError("yt-dlp не скачал аудио")
    title = next((line.strip() for line in reversed(result.stdout.splitlines()) if line.strip()), "youtube")
    return files[0], title


def _wav_duration(path: Path) -> float:
    try:
        with wave.open(str(path), "rb") as wav:
            return wav.getnframes() / wav.getframerate()
    except (OSError, EOFError, wave.Error, ZeroDivisionError) as exc:
        raise RunError(f"не удалось прочитать WAV {path}: {exc}") from exc


def _is_wav16k_mono_pcm(path: Path) -> bool:
    if path.suffix.lower() != ".wav":
        return False
    try:
        with wave.open(str(path), "rb") as wav:
            return (
                wav.getnchannels() == 1
                and wav.getsampwidth() == 2
                and wav.getframerate() == 16000
                and wav.getcomptype() == "NONE"
            )
    except (OSError, EOFError, wave.Error):
        return False


def _to_wav16k(src: Path, dst: Path):
    _run_checked_tool(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-ar", "16000", "-ac", "1", str(dst)],
        "ffmpeg не смог подготовить аудио")


def _run_checked_tool(command: list[str], label: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RunError(f"{label}: {detail or 'команда завершилась с ошибкой'}") from exc
    except OSError as exc:
        raise RunError(f"{label}: {exc}") from exc


def _render_md(meta: dict, turns: list, multi: bool) -> str:
    fm = [
        "---",
        f"source: {meta['source']}",
        f"duration: {format_duration(meta['duration'])}",
        f"speakers: {meta['speakers']}",
        f"language: {meta['language']}",
        f"engine: {meta['engine']}",
        f"generated: {meta['generated']}",
        "---",
        "",
    ]
    body = []
    for t in turns:
        ts = format_duration(t["start"])
        if multi and t["speaker"]:
            body.append(f"**[{ts} · {t['speaker']}]** {t['text']}")
        else:
            body.append(f"**[{ts}]** {t['text']}")
        body.append("")
    return "\n".join(fm + body).rstrip() + "\n"


def _subtitle_timestamp(sec: float, separator: str) -> str:
    """Render a non-negative timestamp with millisecond precision."""
    total_ms = max(0, int(round(float(sec) * 1000)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{millis:03d}"


def _render_subtitles(turns: list, multi: bool, fmt: str) -> str:
    separator = "," if fmt == "srt" else "."
    blocks = []
    for index, turn in enumerate(turns, 1):
        timing = (f"{_subtitle_timestamp(turn['start'], separator)} --> "
                  f"{_subtitle_timestamp(turn['end'], separator)}")
        text = turn["text"].strip()
        if multi:
            text = f"{turn.get('speaker') or 'UNKNOWN'}: {text}"
        if fmt == "srt":
            blocks.append(f"{index}\n{timing}\n{text}")
        else:
            blocks.append(f"{timing}\n{text}")
    if fmt == "vtt":
        return "WEBVTT\n\n" + ("\n\n".join(blocks) + "\n" if blocks else "")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def normalize_formats(formats) -> tuple[str, ...]:
    """Normalize and validate optional subtitle formats for the run contract."""
    if formats is None:
        return ()
    if isinstance(formats, str):
        formats = formats.split(",")
    normalized = tuple(dict.fromkeys(
        str(fmt).strip().lower() for fmt in formats if str(fmt).strip()))
    invalid = [fmt for fmt in normalized if fmt not in {"srt", "vtt"}]
    if invalid:
        raise RunError(f"unsupported subtitle format: {', '.join(invalid)}")
    return normalized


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
    """Prepare complete artifacts, restoring previous files on publication failure."""
    _check_output(out_dir, overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    transaction = Path(tempfile.mkdtemp(prefix=".transcribe-", dir=out_dir))
    staged, previous = transaction / "new", transaction / "previous"
    cleanup = True
    try:
        staged.mkdir()
        previous.mkdir()
        for name, content in artifacts.items():
            (staged / name).write_text(content, encoding="utf-8")
        _check_output(out_dir, overwrite)
        # ponytail: files publish individually; a hard kill leaves recoverable backups.
        try:
            for name in ARTIFACT_NAMES:
                path = out_dir / name
                if path.exists() or path.is_symlink():
                    path.replace(previous / name)
            for name in artifacts:
                (staged / name).replace(out_dir / name)
        except BaseException:
            cleanup = False
            try:
                for name in artifacts:
                    if not (staged / name).exists():
                        (out_dir / name).unlink(missing_ok=True)
                for saved in previous.iterdir():
                    saved.replace(out_dir / saved.name)
            except OSError as exc:
                raise RunError(f"не удалось восстановить output; предыдущие файлы сохранены: {previous}") from exc
            cleanup = True
            raise
    finally:
        if cleanup:
            shutil.rmtree(transaction, ignore_errors=True)


def run(input, *, out: Path | None = None, out_root: Path | None = None,
        speakers: str = "auto", lang: str = "auto", diar_mode: str = "offline",
        asr_engine: str = "auto", asr_model: str = "auto", precision: str = "auto",
        keep_tmp: bool = False, formats=(), overwrite: bool = False,
        on_stage: Callable[[str], None] | None = None) -> RunResult:
    """Полный прогон: preflight → prep → asr → диаризация → merge → артефакты."""
    workdir = None
    try:
        parse_speakers(speakers)
        subtitle_formats = normalize_formats(formats)
        if diar_mode not in ("streaming", "offline"):
            raise RunError("неподдерживаемый режим диаризации")
        if precision not in GIGAAM_PRECISIONS:
            raise RunError(f"неподдерживаемая точность: {precision}")
        resolved_engine, resolved_model = resolve_asr_target(asr_engine, asr_model, lang)
        if (asr_engine == "auto" or resolved_engine == "parakeet" or speakers != "off") and not FLUID.is_file():
            raise RunError(f"не найден движок: {FLUID}")
        if not shutil.which("ffmpeg"):
            raise RunError("требуется ffmpeg")
        if out is None and out_root is None:
            raise RunError("укажите --out или --out-root")

        is_url = "://" in str(input)
        if is_url:
            url = urlsplit(str(input))
            host = url.hostname or ""
            if url.scheme not in ("http", "https") or not (
                    host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com")):
                raise RunError("поддерживаются локальные файлы и YouTube-ссылки")
        elif not Path(input).is_file():
            raise RunError(f"файл не найден: {input}")
        source_path = None if is_url else Path(input).resolve()
        out_dir = Path(out).expanduser().resolve() if out is not None else None
        if out_dir is not None:
            _check_output(out_dir, overwrite)

        workdir = Path(tempfile.mkdtemp(prefix="transcribe_"))
        timings = {}
        total_t0 = time.perf_counter()
        if on_stage:
            on_stage("preparing")
        if is_url:
            src, title = _fetch_youtube_audio(str(input), workdir)
        else:
            src, title = Path(input), Path(input).stem
        if out_dir is None:
            out_dir = unique_dir(Path(out_root).expanduser().resolve() /
                                 safe_folder_name(title, "youtube" if is_url else "transcript"))
        if source_path is not None and source_path.parent == out_dir and source_path.name in ARTIFACT_NAMES:
            raise RunError("output would overwrite the source file")
        if not is_url and _is_wav16k_mono_pcm(src):
            wav = src
            timings["prep_s"] = 0.0
        else:
            wav = workdir / "audio_16k.wav"
            t0 = time.perf_counter()
            _to_wav16k(src, wav)
            timings["prep_s"] = round(time.perf_counter() - t0, 1)
        duration = _wav_duration(wav)

        engine = FluidAudioEngine(
            binary=FLUID,
            model=asr_model,
            diar_mode=diar_mode,
            asr_engine=asr_engine,
            gigaam_precision=precision,
        )
        result = engine.transcribe(wav, lang=lang, speakers=speakers, on_stage=on_stage)
        timings["asr_s"] = round(result.asr_s, 1)
        timings["diar_s"] = round(result.diar_s, 1) if result.diar_s is not None else None
        words = result.words
        n_speakers = result.speakers
        multi = n_speakers > 1
        turns = merge_words_to_turns(words, result.segments)

        generated = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta = {"source": str(input) if is_url else Path(input).name,
                "source_path": None if source_path is None else str(source_path),
                "duration": duration, "speakers": n_speakers, "language": result.language,
                "engine": result.engine, "generated": generated,
                "subtitle_formats": list(subtitle_formats)}
        if on_stage:
            on_stage("writing")
        artifacts = {
            "transcript.md": _render_md(meta, turns, multi),
            "transcript.json": json.dumps({**meta, "turns": turns, "words": words}, ensure_ascii=False, indent=2),
        }
        if subtitle_formats:
            # ponytail: indivisible words retain their timing even if one exceeds the cue limits.
            cues = merge_words_to_turns(words, result.segments, max_chars=80, max_duration=6.0)
            for fmt in subtitle_formats:
                artifacts[f"transcript.{fmt}"] = _render_subtitles(cues, multi, fmt)

        rtf = round(duration / result.asr_s, 1) if duration > 0 and result.asr_s > 0 else None
        manifest = {**meta, "out_dir": str(out_dir), "timings_s": timings,
                    "asr_rtf": rtf,
                    "asr_engine": getattr(result, "asr_engine", None) or resolved_engine,
                    "asr_model": getattr(result, "asr_model", None) or resolved_model,
                    "asr_precision": getattr(result, "precision", None),
                    "diar_mode": result.diar_mode,
                    "speakers_arg": speakers, "words": len(words), "turns": len(turns),
                    "engine_binary": str(FLUID), "diarization": {
                        "requested": speakers != "off", "status": result.diar_status,
                        "fallback": "single-speaker" if result.diar_status == "failed" else None,
                        "error": result.diar_error,
                    }}
        timings["total_s"] = round(time.perf_counter() - total_t0, 1)
        artifacts["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2)
        _publish_artifacts(out_dir, artifacts, overwrite)
        return RunResult(out_dir=out_dir,
                         transcript_md=out_dir / "transcript.md",
                         transcript_json=out_dir / "transcript.json",
                         manifest=out_dir / "manifest.json",
                         speakers=n_speakers, duration_s=duration, language=result.language,
                         workdir=workdir if keep_tmp else None,
                         subtitle_paths=tuple(out_dir / f"transcript.{fmt}" for fmt in subtitle_formats),
                         diar_error=result.diar_error)
    except (EngineError, OSError, ValueError) as exc:
        raise RunError(str(exc)) from exc
    finally:
        if workdir is not None and not keep_tmp:
            shutil.rmtree(workdir, ignore_errors=True)
