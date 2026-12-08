#!/usr/bin/env python3
"""Local offline transcription CLI."""
import argparse
import importlib
import sys
import shutil
import sysconfig
import tempfile
import wave
from pathlib import Path

from .engine import ASR_ENGINES, ASR_MODELS, GIGAAM_PRECISIONS
from .run import DEFAULT_OUT_ROOT, RunError, format_duration, normalize_formats, run

_COMMANDS = frozenset({"doctor", "skill"})


def _skill_text() -> str:
    path = (Path(sysconfig.get_path("data")) / "share" / "transcribe" /
            "skills" / "transcribe" / "SKILL.md")
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RunError(f"installed skill is unavailable at {path}; reinstall the tool") from exc


def _probe_diarization(binary: Path) -> None:
    from .engine import FluidAudioEngine
    with tempfile.TemporaryDirectory(prefix="transcribe-doctor-") as tmp:
        wav_path = Path(tmp) / "probe.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\0\0" * 8000)
        FluidAudioEngine(binary=binary)._run_process(wav_path, -1)


def _probe_gigaam() -> tuple[bool, bool]:
    try:
        importlib.import_module("gigaam_mlx")
        import mlx.core as mx
    except ImportError:
        return False, False
    try:
        metal_ok = bool(mx.metal.is_available())
    except Exception:
        metal_ok = False
    return True, metal_ok


def _doctor() -> None:
    from .engine import EngineError
    from .run import FLUID
    gigaam_ok, metal_ok = _probe_gigaam()
    checks = {
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "engine": FLUID.is_file() and bool(shutil.which(str(FLUID))),
        "gigaam_mlx": gigaam_ok,
        "mlx_metal": metal_ok,
    }
    for name, value in checks.items():
        print(f"{name}={'ok' if value else 'missing'}")
    if not (checks["ffmpeg"] and checks["engine"] and checks["gigaam_mlx"]):
        raise RunError("preflight failed")
    try:
        _probe_diarization(FLUID)
    except (EngineError, OSError, wave.Error) as exc:
        print("diarization=failed")
        raise RunError(f"diarization: {exc}") from exc
    print("diarization=ok")


def _parse_formats(value: str) -> tuple[str, ...]:
    try:
        return normalize_formats(value)
    except RunError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _print_result(result) -> None:
    print(f"✓ {result.speakers} спикер(ов) · {format_duration(result.duration_s)} · {result.language}", file=sys.stderr)
    print(f"  {result.transcript_md}", file=sys.stderr)
    print(f"  {result.transcript_json}", file=sys.stderr)
    print(f"  {result.manifest}", file=sys.stderr)
    if result.diar_error:
        print(f"  ⚠ diarization failed; saved ASR without speaker labels: {result.diar_error}",
              file=sys.stderr)
    for subtitle_path in result.subtitle_paths:
        print(f"  {subtitle_path}", file=sys.stderr)
    if result.workdir is not None:
        print(f"  отладочные файлы сохранены: {result.workdir}", file=sys.stderr)


def _stage_progress(stage):
    labels = {"preparing": "Preparing audio…", "asr": "Transcribing…",
              "diar": "Identifying speakers…", "writing": "Writing artifacts…"}
    if sys.stderr.isatty() and stage in labels:
        print(f"\r{labels[stage]}", end="", file=sys.stderr, flush=True)


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(prog="transcribe", description=__doc__)
    p.add_argument("inputs", nargs="*", help="локальные медиафайлы или YouTube-URL")
    p.add_argument("--speakers", default="auto",
                   help="auto (детект) | off (без диаризации) | N (число спикеров)")
    p.add_argument("--lang", default="auto", help="ru | en | auto (по умолчанию auto)")
    p.add_argument("--out", default=None, help="конкретная папка вывода (только для одного источника)")
    p.add_argument("--out-root", default=None,
                   help=f"корневая папка для default output (default {DEFAULT_OUT_ROOT})")
    p.add_argument("--overwrite", action="store_true", help="разрешить перезапись артефактов в --out")
    p.add_argument("--diar-mode", default="offline", choices=["offline", "streaming"],
                   help="offline (точнее VBx, по умолчанию) | streaming (быстрее)")
    p.add_argument("--engine", default="auto", choices=list(ASR_ENGINES),
                   help="auto (языковой probe: EN → Parakeet v3, RU/RU+EN/other → GigaAM) | gigaam | parakeet")
    p.add_argument("--asr-model", default="auto", choices=list(ASR_MODELS),
                   help="auto | multilingual_v2 | v4_rnnt | v4_ctc | ultra | v3 | v2")
    p.add_argument("--precision", default="auto", choices=list(GIGAAM_PRECISIONS),
                   help="auto (int8 для multilingual_v2, fp16 для остальных) | int8 | fp16")
    p.add_argument("--keep-tmp", action="store_true")
    p.add_argument("--formats", type=_parse_formats, default=(), metavar="LIST",
                   help="additional subtitle artifacts: srt,vtt")
    args = p.parse_args(argv)

    if args.inputs and args.inputs[0] in _COMMANDS:
        if len(args.inputs) != 1:
            p.error(f"{args.inputs[0]} не принимает аргументы")
        try:
            if args.inputs[0] == "skill":
                print(_skill_text(), end="")
            else:
                _doctor()
        except RunError as exc:
            print(f"transcribe: {exc}", file=sys.stderr)
            return 2
        return 0
    if not args.inputs:
        p.error("укажите хотя бы один источник")
    if len(args.inputs) > 1 and args.out:
        p.error("--out нельзя использовать с несколькими источниками; укажите --out-root")

    failed = False
    for source in args.inputs:
        try:
            r = run(source,
                    out=Path(args.out) if args.out else None,
                    out_root=Path(args.out_root) if args.out_root else DEFAULT_OUT_ROOT,
                    speakers=args.speakers, lang=args.lang,
                    diar_mode=args.diar_mode, asr_engine=args.engine, asr_model=args.asr_model,
                    precision=args.precision, keep_tmp=args.keep_tmp, formats=args.formats,
                    overwrite=args.overwrite, on_stage=_stage_progress)
            if sys.stderr.isatty():
                print("\r\033[K", end="", file=sys.stderr)
            sys.stdout.write(r.transcript_md.read_text(encoding="utf-8"))
            _print_result(r)
        except (RunError, OSError, UnicodeError) as exc:
            print(f"transcribe: error: {source}: {exc}", file=sys.stderr)
            failed = True
            continue

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    sys.exit(main())
