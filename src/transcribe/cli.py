#!/usr/bin/env python3
"""Local offline transcription CLI."""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import sys
import sysconfig
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, cast

from .run import (
    ASR_ENGINES,
    CHANNELS,
    FLUID,
    RunError,
    RunOptions,
    StageName,
    assert_never,
    default_out_root,
    enroll_voice,
    format_duration,
    normalize_formats,
    run,
    run_diarization,
    scan_voices,
)
from .voices import default_voices_path, load_voice_store, remove_voice


@dataclass(frozen=True, slots=True)
class TranscribeCmd:
    inputs: tuple[str, ...]
    out: Path | None
    out_root: Path | None
    opts: RunOptions


@dataclass(frozen=True, slots=True)
class VoiceCmd:
    action: Literal["list", "add", "scan", "remove"]
    name: str | None = None
    source: str | None = None
    speaker: str | None = None


CliCommand: TypeAlias = Literal["doctor", "skill"] | TranscribeCmd | VoiceCmd


def _probe_gigaam() -> tuple[bool, bool]:
    try:
        importlib.import_module("gigaam_mlx")
        mx = importlib.import_module("mlx.core")
    except ImportError:
        return False, False
    try:
        return True, bool(mx.metal.is_available())
    except Exception:
        return True, False


def _doctor() -> None:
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
        with tempfile.TemporaryDirectory(prefix="transcribe-doctor-") as tmp:
            wav = Path(tmp) / "probe.wav"
            with wave.open(str(wav), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\0\0" * 8000)
            run_diarization(FLUID, wav, "auto")
    except (RunError, OSError, wave.Error) as exc:
        if not (isinstance(exc, RunError) and "noSpeechDetected" in str(exc)):
            print("diarization=failed")
            raise RunError(f"diarization: {exc}") from exc
    print("diarization=ok")


def _parse_voice_cmd(args: list[str]) -> VoiceCmd:
    p = argparse.ArgumentParser(prog="transcribe voice")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    add_p = sub.add_parser("add")
    add_p.add_argument("name")
    add_p.add_argument("source")
    add_p.add_argument("--speaker", default=None)
    scan_p = sub.add_parser("scan", help="JSON: кто говорит в записи, без расшифровки")
    scan_p.add_argument("source")
    rm_p = sub.add_parser("remove")
    rm_p.add_argument("name")
    ns = p.parse_args(args)
    return VoiceCmd(
        action=cast(Literal["list", "add", "scan", "remove"], ns.action),
        name=getattr(ns, "name", None),
        source=getattr(ns, "source", None),
        speaker=getattr(ns, "speaker", None),
    )


def parse_cli(argv: list[str] | None = None) -> CliCommand:
    raw_args = sys.argv[1:] if argv is None else argv
    if raw_args and raw_args[0] == "voice":
        return _parse_voice_cmd(raw_args[1:])
    p = argparse.ArgumentParser(prog="transcribe", description=__doc__)
    p.add_argument("inputs", nargs="*", help="локальные медиафайлы или YouTube-URL")
    p.add_argument("--speakers", default="auto", help="auto | off | N | min-max (2-4, 2+)")
    p.add_argument("--lang", default="auto", help="auto | ru | en | код языка (de, fr, es, ...)")
    p.add_argument(
        "--engine", default="auto", choices=list(ASR_ENGINES), help="auto | gigaam | parakeet"
    )
    p.add_argument("--out", default=None, help="папка вывода (один источник)")
    p.add_argument("--out-root", default=None, help=f"корень (default {default_out_root()})")
    p.add_argument("--overwrite", action="store_true", help="перезаписать артефакты в --out")
    p.add_argument("--formats", default=(), metavar="LIST", help="субтитры: srt,vtt")
    p.add_argument("--vocab", default=None, help="файл словаря терминов")
    p.add_argument("--no-vocab", action="store_true", help="не использовать словарь")
    p.add_argument("--no-voices", action="store_true", help="не подставлять имена по голосу")
    p.add_argument("--channels", default="auto", choices=list(CHANNELS), help="auto | mono | split")
    p.add_argument("--denoise", action="store_true", help="шумодав и выравнивание громкости")
    args = p.parse_args(argv)
    if args.inputs and args.inputs[0] in ("doctor", "skill"):
        if len(args.inputs) != 1:
            p.error(f"{args.inputs[0]} не принимает аргументы")
        return "skill" if args.inputs[0] == "skill" else "doctor"
    if not args.inputs:
        p.error("укажите хотя бы один источник")
    if len(args.inputs) > 1 and args.out:
        p.error("--out нельзя использовать с несколькими источниками; укажите --out-root")
    try:
        fmts = normalize_formats(args.formats)
    except RunError as exc:
        p.error(str(exc))
    opts = RunOptions(
        args.speakers,
        args.lang,
        args.engine,
        fmts,
        args.overwrite,
        Path(args.vocab) if args.vocab else None,
        args.no_vocab,
        not args.no_voices,
        args.channels,
        args.denoise,
    )
    return TranscribeCmd(
        tuple(args.inputs),
        Path(args.out) if args.out else None,
        Path(args.out_root) if args.out_root else default_out_root(),
        opts,
    )


def _stage_progress(stage: StageName) -> None:
    msg = {
        "preparing": "Preparing audio…",
        "asr": "Transcribing…",
        "diar": "Identifying speakers…",
        "writing": "Writing artifacts…",
    }[stage]
    if sys.stderr.isatty():
        print(f"\r{msg}", end="", file=sys.stderr, flush=True)


def _run_batch(cmd: TranscribeCmd) -> int:
    failed = False
    for source in cmd.inputs:
        try:
            r = run(
                source,
                out=cmd.out,
                out_root=cmd.out_root,
                opts=cmd.opts,
                on_stage=_stage_progress,
            )
            if sys.stderr.isatty():
                print("\r\033[K", end="", file=sys.stderr)
            sys.stdout.write(r.transcript_md.read_text(encoding="utf-8"))
            summary = f"✓ {r.speakers} спикер(ов) · {format_duration(r.duration_s)} · {r.language}"
            print(summary, file=sys.stderr)
            for p in (r.transcript_md, r.transcript_json, r.manifest, *r.subtitle_paths):
                print(f"  {p}", file=sys.stderr)
            if r.diar_error:
                print(f"  ⚠ diarization failed: {r.diar_error}", file=sys.stderr)
        except (RunError, OSError, UnicodeError) as exc:
            print(f"transcribe: error: {source}: {exc}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def _run_voice_cmd(cmd: VoiceCmd) -> int:
    store_path = default_voices_path()
    match cmd.action:
        case "list":
            store = load_voice_store(store_path)
            for name, (_, samples) in sorted(store.items()):
                print(f"{name}\t{samples}")
            return 0
        case "add":
            assert cmd.name and cmd.source
            lbl, samples = enroll_voice(cmd.name, cmd.source, cmd.speaker, store_path=store_path)
            print(f"{cmd.name} <- {lbl} ({samples} sample(s))")
            return 0
        case "scan":
            assert cmd.source
            print(json.dumps(scan_voices(cmd.source, store_path=store_path), ensure_ascii=False))
            return 0
        case "remove":
            assert cmd.name
            if not remove_voice(store_path, cmd.name):
                raise RunError(f"голос не найден: {cmd.name}")
            print(f"removed: {cmd.name}")
            return 0


def main(argv: list[str] | None = None) -> int:
    cmd = parse_cli(argv)
    try:
        match cmd:
            case "skill":
                path = (
                    Path(sysconfig.get_path("data")) / "share/transcribe/skills/transcribe/SKILL.md"
                )
                try:
                    print(path.read_text(encoding="utf-8"), end="")
                except OSError as exc:
                    raise RunError(
                        f"installed skill is unavailable at {path}; reinstall the tool"
                    ) from exc
                return 0
            case "doctor":
                _doctor()
                return 0
            case VoiceCmd():
                return _run_voice_cmd(cmd)
            case TranscribeCmd():
                return _run_batch(cmd)
            case _ as unreachable:
                raise assert_never(unreachable)
    except RunError as exc:
        print(f"transcribe: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
