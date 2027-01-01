import math
from collections.abc import Sequence
from itertools import groupby
from typing import NotRequired, TypedDict

from . import Word
from .voices import Segment

MAX_NEAREST_GAP_S = 5.0


class Turn(TypedDict):
    speaker: str | None
    start: float
    end: float
    text: str
    overlap: NotRequired[list[str]]  # who else speaks meanwhile


def assign_speakers(words: Sequence[Word], segments: Sequence[Segment]) -> list[str | None]:
    """Who shares most of each word, else the nearest speaker."""
    waiting, near = list(reversed(segments)), list[Segment]()
    speakers: list[str | None] = []
    for word in words:

        def shared(seg: Segment, start: float = word["start"], end: float = word["end"]) -> float:
            return min(end, seg.end) - max(start, seg.start)

        while waiting and waiting[-1].start <= word["end"] + MAX_NEAREST_GAP_S:
            near.append(waiting.pop())
        near = [seg for seg in near if seg.end >= word["start"] - MAX_NEAREST_GAP_S]
        best = max(near, key=shared, default=None)
        speakers.append(best.speaker if best else None)
    return _smooth(words, speakers)


def _smooth(words: Sequence[Word], speakers: list[str | None]) -> list[str | None]:
    """Give a stray word or two inside someone's sentence back to that person."""
    runs = [list(run) for _, run in groupby(range(len(words)), key=lambda i: speakers[i])]
    smoothed = list(speakers)
    for before, run, after in zip(runs, runs[1:], runs[2:], strict=False):
        prev, first, last, following = (words[i] for i in (before[-1], run[0], run[-1], after[0]))
        pause = max(first["start"] - prev["end"], following["start"] - last["end"])
        is_stray = len(run) <= 2 and last["end"] - first["start"] < 0.8 and pause <= 0.6
        sentence_ends = any(w["text"].endswith((".", "!", "?", "…")) for w in (prev, last))
        if speakers[before[0]] == speakers[after[0]] and is_stray and not sentence_ends:
            smoothed[run[0] : after[0]] = [speakers[before[0]]] * len(run)
    return smoothed


def _talks_over(turn: Turn, seg: Segment) -> bool:
    shared = min(turn["end"], seg.end) - max(turn["start"], seg.start)
    mostly_inside = shared >= 0.25 and shared >= 0.5 * (seg.end - seg.start)
    return seg.speaker != turn["speaker"] and (shared >= 0.35 or mostly_inside)


def build_turns(
    words: Sequence[Word],
    segments: Sequence[Segment],
    max_chars: int = 600,
    max_duration: float = math.inf,
) -> list[Turn]:
    """Join words into turns. Words and segments are ordered by start."""
    turns: list[Turn] = []
    for word, speaker in zip(words, assign_speakers(words, segments), strict=True):
        turn = turns[-1] if turns else None
        if (
            turn
            and turn["speaker"] == speaker
            and word["start"] - turn["end"] <= 1.5
            and len(turn["text"]) + 1 + len(word["text"]) <= max_chars
            and word["end"] - turn["start"] <= max_duration
        ):
            turn["text"] += " " + word["text"]
            turn["end"] = max(turn["end"], word["end"])
        else:
            turns.append({"speaker": speaker, **word})
    for turn in turns:
        if over := dict.fromkeys(seg.speaker for seg in segments if _talks_over(turn, seg)):
            turn["overlap"] = list(over)
    return turns
