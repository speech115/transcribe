#!/usr/bin/env python3
"""Local offline transcription CLI. Also: transcribe doctor | voice."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import RunError, fluid, gigaam
from .artifacts import OutDir, SubtitleFormat, format_duration
from .enroll import enroll_voice, scan_voices
from .media import run_cmd
from .run import OutRoot, RunOptions, run
from .vocab import load_vocab
from .voices import load_voices, remove_voice, voices_path


def _doctor() -> None:
    found = {
        "ffmpeg": shutil.which("ffmpeg"),
        "engine": shutil.which(fluid.BINARY),
        "gigaam_mlx": importlib.util.find_spec("gigaam_mlx"),
    }
    for name, where in found.items():
        print(f"{name}={'ok' if where else 'missing'}")
    if not all(found.values()):
        raise RunError("preflight failed")
    with tempfile.TemporaryDirectory(prefix="transcribe-doctor-") as tmp:
        silence = Path(tmp) / "silence.wav"
        run_cmd(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc", "-t", "1", silence]
        )
        scan_voices(str(silence))
    print("diarization=ok")


def _voice(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="transcribe voice")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    add = actions.add_parser("add")
    add.add_argument("name")
    add.add_argument("source")
    add.add_argument("--speaker")
    scan = actions.add_parser("scan", help="JSON: кто говорит в записи, без расшифровки")
    scan.add_argument("source")
    actions.add_parser("remove").add_argument("name")
    args = parser.parse_args(argv)
    match args.action:
        case "add":
            label, samples = enroll_voice(args.name, args.source, args.speaker)
            print(f"{args.name} <- {label} ({samples} sample(s))")
        case "scan":
            print(json.dumps(scan_voices(args.source), ensure_ascii=False))
        case "remove":
            remove_voice(voices_path(), args.name)
            print(f"removed: {args.name}")
        case _:
            for name, voice in sorted(load_voices(voices_path()).items()):
                print(f"{name}\t{voice.samples}")


def default_out_root() -> Path:
    config = Path.home() / ".config/transcribe/out_root"
    saved = config.read_text(encoding="utf-8").strip() if config.is_file() else ""
    root = os.environ.get("TRANSCRIBE_OUT_ROOT", "").strip() or saved
    return Path(root or "~/Downloads/transcripts").expanduser()


def _vocab_path(chosen: Path | None, *, disabled: bool) -> Path | None:
    default = "~/.config/transcribe/vocab.txt"
    path = Path(os.environ.get("TRANSCRIBE_VOCAB", "").strip() or default).expanduser()
    return chosen or (path if path.is_file() and not disabled else None)


def _formats(value: str) -> tuple[SubtitleFormat, ...]:
    names = {name.strip().lower() for name in value.split(",")} - {""}
    if unknown := names - {"srt", "vtt"}:
        raise argparse.ArgumentTypeError(f"unsupported subtitle format: {', '.join(unknown)}")
    known: tuple[SubtitleFormat, ...] = ("srt", "vtt")
    return tuple(fmt for fmt in known if fmt in names)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="transcribe", description=__doc__)
    p.add_argument("inputs", nargs="+", help="локальные медиафайлы или YouTube-URL")
    p.add_argument("--speakers", default="auto", help="auto | off | N")
    langs = ("auto", *sorted(gigaam.LANGS))
    p.add_argument("--lang", default="auto", type=str.lower, choices=langs)
    p.add_argument("--out", type=Path, help="папка вывода (один источник)")
    p.add_argument("--out-root", type=Path, help=f"корень (default {default_out_root()})")
    p.add_argument("--overwrite", action="store_true", help="перезаписать артефакты в --out")
    p.add_argument("--formats", type=_formats, default=(), metavar="LIST", help="srt,vtt")
    p.add_argument("--vocab", type=Path, help="файл словаря терминов")
    p.add_argument("--no-vocab", action="store_true", help="не использовать словарь")
    p.add_argument("--no-voices", action="store_true", help="не подставлять имена по голосу")
    return p


def _transcribe(argv: list[str]) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if len(args.inputs) > 1 and args.out:
        parser.error("--out нельзя использовать с несколькими источниками; укажите --out-root")
    if args.out:
        dest = OutDir(args.out.expanduser().resolve(), args.overwrite)
    else:
        dest = OutRoot((args.out_root or default_out_root()).expanduser().resolve())
    vocab = _vocab_path(args.vocab, disabled=args.no_vocab)
    speakers = fluid.parse_speakers(args.speakers)
    opts = RunOptions(
        speakers=speakers,
        lang=args.lang,
        formats=args.formats,
        vocab=load_vocab(vocab.expanduser()) if vocab else (),
        voices={} if args.no_voices or speakers == "off" else load_voices(voices_path()),
    )
    failed = False
    for source in args.inputs:
        try:
            result = run(source, dest, opts)
        except (RunError, OSError, UnicodeError) as exc:
            print(f"transcribe: error: {source}: {exc}", file=sys.stderr)
            failed = True
            continue
        sys.stdout.write(result.files[0].read_text(encoding="utf-8"))
        done, length = result.transcript, format_duration(result.duration_s)
        print(f"✓ {done.speakers} спикер(ов) · {length} · {done.language}", file=sys.stderr)
        for path in result.files:
            print(f"  {path}", file=sys.stderr)
        if done.diarization and done.diarization.error:
            print(f"  ⚠ diarization failed: {done.diarization.error}", file=sys.stderr)
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        match argv:
            case ["doctor"]:
                _doctor()
            case ["voice", *rest]:
                _voice(rest)
            case _:
                return _transcribe(argv)
    except RunError as exc:
        print(f"transcribe: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
