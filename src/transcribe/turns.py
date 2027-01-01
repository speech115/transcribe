from __future__ import annotations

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
    overlap: NotRequired[list[str]]


def _overlap(start: float, end: float, seg: Segment) -> float:
    """Shared seconds; negative is the gap between the two."""
    return min(end, seg.end) - max(start, seg.start)


def assign_speaker(word: Word, segments: Sequence[Segment]) -> str | None:
    """The best-quality speaker among those covering the word, else the nearest one."""
    shared = [(_overlap(word["start"], word["end"], seg), seg) for seg in segments]
    needed = 0.35 * max(word["end"] - word["start"], 0.001)
    if covering := [(seg.quality, sec, seg.speaker) for sec, seg in shared if sec >= needed]:
        return max(covering, key=lambda item: item[:2])[2]
    seconds, nearest = max(shared, key=lambda item: item[0], default=(-math.inf, None))
    return nearest.speaker if nearest and seconds >= -MAX_NEAREST_GAP_S else None


def assign_speakers(words: Sequence[Word], segments: Sequence[Segment]) -> list[str | None]:
    """Speakers of time-ordered words; only segments near a word are compared with it."""
    waiting = sorted(segments, key=lambda seg: seg.start, reverse=True)
    near: list[Segment] = []
    speakers: list[str | None] = []
    for word in words:
        while waiting and waiting[-1].start <= word["end"] + MAX_NEAREST_GAP_S:
            near.append(waiting.pop())
        near = [seg for seg in near if seg.end >= word["start"] - MAX_NEAREST_GAP_S]
        speakers.append(assign_speaker(word, near))
    return _smooth(words, speakers)


def _smooth(words: Sequence[Word], speakers: list[str | None]) -> list[str | None]:
    """Give a stray word or two inside someone's sentence back to that person."""
    runs = [list(run) for _, run in groupby(range(len(words)), key=lambda i: speakers[i])]
    smoothed = list(speakers)
    for before, run, after in zip(runs, runs[1:], runs[2:], strict=False):
        prev, first, last, following = (words[i] for i in (before[-1], run[0], run[-1], after[0]))
        sentence_ends = any(w["text"].strip()[-1:] in tuple(".!?…") for w in (prev, last))
        pause = max(first["start"] - prev["end"], following["start"] - last["end"])
        is_stray = len(run) <= 2 and last["end"] - first["start"] < 0.8 and pause <= 0.6
        owner = speakers[before[0]]
        if owner and owner == speakers[after[0]] and is_stray and not sentence_ends:
            smoothed[run[0] : run[-1] + 1] = [owner] * len(run)
    return smoothed


def _talks_over(turn: Turn, seg: Segment) -> bool:
    shared = _overlap(turn["start"], turn["end"], seg)
    mostly_inside = shared >= 0.25 and shared >= 0.5 * (seg.end - seg.start)
    return seg.speaker != turn["speaker"] and (shared >= 0.35 or mostly_inside)


def build_turns(
    words: Sequence[Word],
    segments: Sequence[Segment],
    max_chars: int = 600,
    max_duration: float = math.inf,
) -> list[Turn]:
    """Join words into turns. Words tagged per channel do not interrupt the other channel."""
    by_channel = any("speaker" in word for word in words)
    speakers = (
        [word.get("speaker") for word in words] if by_channel else assign_speakers(words, segments)
    )
    turns: list[Turn] = []
    current: dict[str | None, Turn] = {}
    for word, speaker in zip(words, speakers, strict=True):
        lane, text = speaker if by_channel else None, word["text"].strip()
        turn = current.get(lane)
        if (
            turn
            and turn["speaker"] == speaker
            and word["start"] - turn["end"] <= 1.5
            and len(turn["text"]) + 1 + len(text) <= max_chars
            and word["end"] - turn["start"] <= max_duration
        ):
            turn["text"] += " " + text
            turn["end"] = max(turn["end"], word["end"])
        else:
            current[lane] = {
                "speaker": speaker,
                "start": word["start"],
                "end": word["end"],
                "text": text,
            }
            turns.append(current[lane])
    ordered = sorted(segments, key=lambda seg: seg.start)
    for turn in turns:
        if over := dict.fromkeys(seg.speaker for seg in ordered if _talks_over(turn, seg)):
            turn["overlap"] = list(over)
    return sorted(turns, key=lambda turn: turn["start"])
