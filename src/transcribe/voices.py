"""Voiceprints: telling speakers apart and remembering them by name."""

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from itertools import combinations
from typing import Any, NamedTuple

from . import RunError, config, parsing

type Vector = tuple[float, ...]

# The closest pair of different people among 18 enrolled voices scores 0.61, and one person
# whose sound changed mid-call scored 0.73 against themselves.
SAME_VOICE_MIN = 0.70
KNOWN_VOICE_MIN = 0.68


class Segment(NamedTuple):
    start: float
    end: float
    speaker: str
    embedding: Vector = ()


class Voice(NamedTuple):
    vector: Vector
    samples: int


def normalize(vec: Iterable[float]) -> Vector:
    values = tuple(vec)
    norm = math.hypot(*values)
    return tuple(v / norm for v in values)


def similarity(a: Vector, b: Vector) -> float:
    """Voices saved by another engine have another length and match nobody."""
    return math.sumprod(a, b) if len(a) == len(b) else 0.0


def speaker_vectors(segments: Iterable[Segment]) -> dict[str, Vector]:
    """Mean voice of every speaker, weighted by segment length."""
    sums: dict[str, list[float]] = {}
    for seg in segments:
        total = sums.get(seg.speaker, [0.0] * len(seg.embedding))
        pairs = zip(total, seg.embedding, strict=True)
        sums[seg.speaker] = [acc + (seg.end - seg.start) * v for acc, v in pairs]
    return {speaker: normalize(total) for speaker, total in sums.items() if any(total)}


def merge_same_voice(segments: Sequence[Segment]) -> Sequence[Segment]:
    """Join speakers whose voices are too alike to be two people.

    The engine splits one person in two when their sound changes mid-call, for example
    after they move away from the microphone.
    """
    vectors = speaker_vectors(segments)
    pairs = [(similarity(vectors[a], vectors[b]), a, b) for a, b in combinations(vectors, 2)]
    score, keep, drop = max(pairs, default=(0.0, "", ""))
    if score < SAME_VOICE_MIN:
        return segments
    return merge_same_voice(
        [seg._replace(speaker=keep) if seg.speaker == drop else seg for seg in segments]
    )


def match_speakers(vectors: Mapping[str, Vector], store: Mapping[str, Voice]) -> dict[str, str]:
    """One-to-one speaker names, the closest pairs first."""
    scored = (
        (similarity(vec, voice.vector), speaker, name)
        for speaker, vec in vectors.items()
        for name, voice in store.items()
    )
    names: dict[str, str] = {}
    for score, speaker, name in sorted(scored, reverse=True):
        if score >= KNOWN_VOICE_MIN and speaker not in names and name not in names.values():
            names[speaker] = name
    return names


def load_voices() -> dict[str, Voice]:
    path = config("voices.json")
    if not path.is_file():
        return {}
    with parsing(f"некорректный файл голосов {path}"):
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        return {
            name: Voice(normalize(item["embedding"]), int(item["samples"]))
            for name, item in data["voices"].items()
        }


def add_voice(name: str, vector: Vector) -> int:
    """Average a new sample into the named voice; returns how many samples it has now."""
    store = load_voices()
    old = store.get(name)
    if not old or len(old.vector) != len(vector):
        old = Voice((0.0,) * len(vector), 0)
    mean = normalize(a * old.samples + b for a, b in zip(old.vector, vector, strict=True))
    _save_voices({**store, name: Voice(mean, old.samples + 1)})
    return old.samples + 1


def remove_voice(name: str) -> None:
    store = load_voices()
    if name not in store:
        raise RunError(f"голос не найден: {name}")
    del store[name]
    _save_voices(store)


def _save_voices(store: Mapping[str, Voice]) -> None:
    voices = {
        name: {"embedding": [round(v, 6) for v in voice.vector], "samples": voice.samples}
        for name, voice in sorted(store.items())
    }
    path = config("voices.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    staged.touch(0o600)
    staged.write_text(json.dumps({"voices": voices}, ensure_ascii=False, indent=2), "utf-8")
    os.replace(staged, path)
