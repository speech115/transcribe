"""Local offline transcription CLI. Also: transcribe doctor | voice."""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from . import RunError, config, gigaam
from .fluid import enroll_voice, scan_voices
from .media import run_cmd
from .run import Options, run
from .vocab import load_vocab
from .voices import load_voices, remove_voice


def _doctor() -> None:
    """Run both engines on a second of silence."""
    with tempfile.TemporaryDirectory() as tmp:
        silence = Path(tmp) / "silence.wav"
        source = ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "1"]
        run_cmd(["ffmpeg", "-loglevel", "error", *source, silence])
        scan_voices(str(silence))
        print("diarization=ok")
        gigaam.transcribe(silence, "ru")
        print("gigaam_mlx=ok")


def _voice(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog="transcribe voice")
    actions = parser.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="запомнить голос")
    add.add_argument("name")
    add.add_argument("source", help="папка расшифровки, сохранённый scan или запись")
    add.add_argument("--speaker")
    scan = actions.add_parser("scan", help="JSON: кто говорит в записи, без расшифровки")
    scan.add_argument("source")
    actions.add_parser("remove", help="забыть голос").add_argument("name")
    args = parser.parse_args(argv)
    match args.action:
        case "scan":
            print(json.dumps(scan_voices(args.source), ensure_ascii=False))
        case "remove":
            remove_voice(args.name)
            print(f"removed: {args.name}")
        case _:
            label, samples = enroll_voice(args.name, args.source, args.speaker)
            print(f"{args.name} <- {label} ({samples} sample(s))")


def _speakers(value: str) -> str:
    if not re.fullmatch(r"auto|off|[1-9][0-9]?", value):
        raise argparse.ArgumentTypeError("укажите auto, off или число")
    return value


def _transcribe(argv: list[str]) -> int:
    saved = config("out_root")
    root = (
        saved.read_text(encoding="utf-8").strip() if saved.is_file() else "~/Downloads/transcripts"
    )
    p = argparse.ArgumentParser(prog="transcribe", description=__doc__)
    p.add_argument("inputs", nargs="+", help="локальные медиафайлы или ссылки")
    p.add_argument("--speakers", type=_speakers, default="auto", help="auto | off | N")
    p.add_argument(
        "--lang", default="auto", type=str.lower, choices=("auto", *sorted(gigaam.LANGS))
    )
    p.add_argument("--out", type=Path, help="папка вывода (один источник)")
    p.add_argument("--out-root", type=Path, default=root, help="корень (default %(default)s)")
    p.add_argument("--srt", action="store_true", help="добавить субтитры")
    args = p.parse_args(argv)
    if len(args.inputs) > 1 and args.out:
        p.error("--out нельзя использовать с несколькими источниками; укажите --out-root")
    opts = Options(
        args.speakers, args.lang, args.srt, load_vocab(config("vocab.txt")), load_voices()
    )
    out = args.out and args.out.expanduser().resolve()
    failed = False
    for source in args.inputs:
        try:
            files, summary = run(source, out, args.out_root.expanduser().resolve(), opts)
        except (RunError, OSError) as exc:
            print(f"transcribe: error: {source}: {exc}", file=sys.stderr)
            failed = True
        else:
            print(files[0].read_text(encoding="utf-8"), end="")
            print(summary, *files, sep="\n  ", file=sys.stderr)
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
