#!/usr/bin/env python3
"""Reference set for transcription quality: cut clips, correct drafts, score runs.

Clips and references are private and live outside the repository, in
~/Documents/transcribe-eval (override with TRANSCRIBE_EVAL).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import permutations
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("TRANSCRIBE_EVAL", "~/Documents/transcribe-eval")).expanduser()
FLUID = Path(__file__).resolve().parents[1] / "vendor/fluidaudiocli"
PAGE = Path(__file__).with_name("eval_review.html")
Token = tuple[str, str]  # normalized word, speaker


def tokenize(turns: Sequence[dict[str, Any]]) -> list[Token]:
    ordered = sorted(turns, key=lambda t: t["start"])
    return [
        (word, str(t.get("speaker") or "S1"))
        for t in ordered
        for word in re.findall(r"\w+", t["text"].lower().replace("ё", "е"))
    ]


def align(ref: Sequence[Token], hyp: Sequence[Token]) -> list[tuple[Token | None, Token | None]]:
    """Minimum-edit word alignment; None marks an insertion or a deletion."""
    rows = [list(range(len(hyp) + 1))]
    for i, (word, _) in enumerate(ref, 1):
        prev, row = rows[-1], [i]
        for j, (other, _) in enumerate(hyp, 1):
            row.append(min(prev[j - 1] + (word != other), prev[j] + 1, row[-1] + 1))
        rows.append(row)
    pairs: list[tuple[Token | None, Token | None]] = []
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and rows[i][j] == rows[i - 1][j - 1] + (ref[i - 1][0] != hyp[j - 1][0]):
            i, j = i - 1, j - 1
            pairs.append((ref[i], hyp[j]))
        elif i and rows[i][j] == rows[i - 1][j] + 1:
            i -= 1
            pairs.append((ref[i], None))
        else:
            j -= 1
            pairs.append((None, hyp[j]))
    return pairs[::-1]


def best_speaker_matches(pairs: Counter[tuple[str, str]]) -> int:
    """Words with the right speaker under the best one-to-one label mapping."""
    refs, hyps = sorted({r for r, _ in pairs}), sorted({h for _, h in pairs})
    if len(refs) > len(hyps):
        pairs = Counter({(h, r): n for (r, h), n in pairs.items()})
        refs, hyps = hyps, refs
    return max(
        sum(pairs[pair] for pair in zip(refs, perm, strict=True))
        for perm in permutations(hyps, len(refs))
    )


def score(ref: Sequence[dict[str, Any]], hyp: Sequence[dict[str, Any]]) -> dict[str, int]:
    ref_tokens, hyp_tokens = tokenize(ref), tokenize(hyp)
    pairs = align(ref_tokens, hyp_tokens)
    both = [(r, h) for r, h in pairs if r and h]
    latin = [(r, h) for r, h in pairs if r and re.search("[a-z]{2}", r[0])]
    speakers = Counter((r[1], h[1]) for r, h in both)
    return {
        "words": len(ref_tokens),
        "substituted": sum(r[0] != h[0] for r, h in both),
        "missed": sum(h is None for _, h in pairs),
        "extra": sum(r is None for r, _ in pairs),
        "aligned": len(both),
        "wrong_speaker": len(both) - (best_speaker_matches(speakers) if both else 0),
        "latin": len(latin),
        "latin_ok": sum(h is not None and r[0] == h[0] for r, h in latin),
        "speakers_ref": len({s for _, s in ref_tokens}),
        "speakers_hyp": len({s for _, s in hyp_tokens}),
    }


def transcribe(binary: str, clip: Path, args: Sequence[str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="transcribe-eval-") as tmp:
        cmd = [binary, str(clip), "--no-voices", *args, "--out", tmp]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode:
            raise SystemExit(f"{clip.parent.name}: {proc.stderr.strip()}")
        return json.loads((Path(tmp) / "transcript.json").read_text(encoding="utf-8"))


def parakeet_words(clip: Path) -> list[dict[str, Any]]:
    """A second opinion on the draft, shown next to it on the review page."""
    with tempfile.TemporaryDirectory(prefix="transcribe-eval-") as tmp:
        out = Path(tmp) / "reply.json"
        cmd = [FLUID, "transcribe", clip, "--word-timestamps", "--model-version", "ultra"]
        subprocess.run([*cmd, "--output-json", out], check=True, capture_output=True)
        timings = read_json(out)["wordTimings"]
    return [{"start": w["startTime"], "end": w["endTime"], "text": w["word"]} for w in timings]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def add_clip(name: str, source: Path, start: float, length: float, note: str) -> None:
    folder = ROOT / name
    if (folder / "ref.json").exists():
        raise SystemExit(f"{name}: уже есть, правки не перезаписываю")
    folder.mkdir(parents=True, exist_ok=True)
    clip = folder / "clip.flac"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-t", str(length)]
    subprocess.run([*cmd, "-i", str(source), "-map", "0:a:0", str(clip)], check=True)
    draft = transcribe("transcribe", clip, [])
    turns = [
        {"speaker": t["speaker"] or "S1", "start": round(t["start"], 2), "text": t["text"]}
        for t in draft["turns"]
    ]
    write_json(
        folder / "meta.json",
        {"note": note, "source": str(source), "start": start, "second": parakeet_words(clip)},
    )
    write_json(folder / "ref.json", {"done": False, "turns": turns})
    print(f"{name}: {len(turns)} реплик, спикеров {draft['speakers']}")


def clips() -> list[Path]:
    return sorted(p.parent for p in ROOT.glob("*/ref.json"))


def score_all(binary: str, label: str, args: Sequence[str]) -> None:
    done = [c for c in clips() if read_json(c / "ref.json")["done"]]
    if not done:
        raise SystemExit("нет выверенных фрагментов: сначала scripts/eval_set.py review")
    results = {
        c.name: score(
            read_json(c / "ref.json")["turns"], transcribe(binary, c / "clip.flac", args)["turns"]
        )
        for c in done
    }
    total = Counter[str]()
    for res in results.values():
        total.update(res)
    print(f"{'фрагмент':<22}{'слов':>6}{'WER':>8}{'спикер':>8}{'латиница':>10}{'спикеров':>10}")
    for name, r in [*results.items(), ("ВСЕГО", dict(total))]:
        wer = (r["substituted"] + r["missed"] + r["extra"]) / max(r["words"], 1)
        speaker = r["wrong_speaker"] / max(r["aligned"], 1)
        latin = f"{r['latin_ok']}/{r['latin']}"
        count = "" if name == "ВСЕГО" else f"{r['speakers_hyp']}/{r['speakers_ref']}"
        print(f"{name:<22}{r['words']:>6}{wer:>8.1%}{speaker:>8.1%}{latin:>10}{count:>10}")
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    write_json(runs / f"{label}.json", {"args": list(args), "total": total, "clips": results})


class Review(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def reply(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def clip(self) -> Path | None:
        # The Host check stops other sites from reaching private clips by DNS rebinding.
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        name = self.path.rsplit("/", 1)[-1]
        found = next((c for c in clips() if c.name == name), None)
        return found if host in ("127.0.0.1", "localhost") else None

    def do_GET(self) -> None:
        if self.path == "/":
            self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/clips":
            names = [{"name": c.name, "done": read_json(c / "ref.json")["done"]} for c in clips()]
            self.reply(json.dumps(names).encode(), "application/json")
        elif (clip := self.clip()) is None:
            self.reply(b"", "text/plain", 404)
        elif self.path.startswith("/audio/"):
            self.reply((clip / "clip.flac").read_bytes(), "audio/flac")
        else:
            data = {**read_json(clip / "meta.json"), **read_json(clip / "ref.json")}
            self.reply(json.dumps(data).encode(), "application/json")

    def do_POST(self) -> None:
        clip = self.clip()
        if clip is None or self.headers.get("Content-Type") != "application/json":
            self.reply(b"", "text/plain", 403)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        turns = [
            {"speaker": str(t["speaker"]), "start": float(t["start"]), "text": str(t["text"])}
            for t in data["turns"]
        ]
        write_json(clip / "ref.json", {"done": bool(data["done"]), "turns": turns})
        self.reply(b"{}", "application/json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    add = sub.add_parser("add", help="вырезать фрагмент и сделать черновик")
    add.add_argument("name")
    add.add_argument("source", type=Path)
    add.add_argument("start", type=float)
    add.add_argument("--length", type=float, default=180.0)
    add.add_argument("--note", default="")
    review = sub.add_parser("review", help="открыть страницу для правки")
    review.add_argument("--port", type=int, default=8765)
    run = sub.add_parser("score", help="посчитать ошибки; флаги transcribe пишите после --")
    run.add_argument("--label", default="latest")
    run.add_argument("--bin", default="transcribe")
    argv, extra = sys.argv[1:], []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    a = p.parse_args(argv)
    if a.action == "add":
        add_clip(a.name, a.source.expanduser(), a.start, a.length, a.note)
    elif a.action == "score":
        score_all(a.bin, a.label, extra)
    else:
        print(f"http://127.0.0.1:{a.port}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", a.port), Review).serve_forever()


if __name__ == "__main__":
    main()
