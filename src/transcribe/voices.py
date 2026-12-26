from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, cast

from . import RunError

VoiceStore = dict[str, tuple[tuple[float, ...], int]]

# The closest pair of different people among 18 enrolled voices scores 0.61, and one person
# whose sound changed mid-call scored 0.73 against themselves.
SAME_VOICE_MIN = 0.70


def default_voices_path() -> Path:
    if env := os.environ.get("TRANSCRIBE_VOICES", "").strip():
        return Path(env).expanduser()
    return Path.home() / ".config/transcribe/voices.json"


def normalize_vec(vec: Sequence[float]) -> tuple[float, ...]:
    if not vec or not all(math.isfinite(v) for v in vec):
        return ()
    norm = math.sqrt(sum(float(v) * float(v) for v in vec))
    return tuple(float(v) / norm for v in vec) if norm > 0 else ()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b, strict=True)) / (na * nb)


def _valid_embedding(raw: object) -> tuple[float, ...]:
    if not isinstance(raw, list):
        return ()
    vals = cast(list[object], raw)
    if not vals or not all(isinstance(v, int | float) and math.isfinite(v) for v in vals):
        return ()
    return tuple(float(cast(int | float, v)) for v in vals)


def _seg_weight(seg: dict[str, Any]) -> float:
    try:
        dur = float(seg["endTimeSeconds"]) - float(seg["startTimeSeconds"])
        return max(dur, 0.1) if math.isfinite(dur) else 0.1
    except (KeyError, TypeError, ValueError):
        return 0.1


def extract_speaker_embeddings(
    data: dict[str, Any], label_map: dict[str | int, str]
) -> dict[str, tuple[float, ...]]:
    raw_segs = data.get("segments")
    if not isinstance(raw_segs, list):
        return {}
    sums: dict[str, list[float]] = {}
    weights: dict[str, float] = {}
    for raw_seg in cast(list[object], raw_segs):
        if not isinstance(raw_seg, dict):
            continue
        seg = cast(dict[str, Any], raw_seg)
        spk_id = seg.get("speakerId")
        label = label_map.get(spk_id) if isinstance(spk_id, str | int) else None
        vec = _valid_embedding(seg.get("embedding"))
        if label is None or not vec:
            continue
        w = _seg_weight(seg)
        acc = sums.get(label)
        if acc is None:
            sums[label], weights[label] = [v * w for v in vec], w
        elif len(acc) == len(vec):
            for i, v in enumerate(vec):
                acc[i] += v * w
            weights[label] += w
    return {
        lbl: norm
        for lbl, acc in sums.items()
        if (norm := normalize_vec([v / weights[lbl] for v in acc]))
    }


def merge_same_voice(data: dict[str, Any]) -> dict[str, Any]:
    """Join speakers whose voices are too alike to be two people.

    The engine splits one person in two when their sound changes mid-call, for example
    after they move away from the microphone.
    """
    while True:
        raw_segs = data.get("segments")
        if not isinstance(raw_segs, list):
            return data
        segs = [
            cast(dict[str, Any], s) for s in cast(list[object], raw_segs) if isinstance(s, dict)
        ]
        voices = extract_speaker_embeddings(
            data, {s["speakerId"]: str(s["speakerId"]) for s in segs if "speakerId" in s}
        )
        score, keep, drop = max(
            ((cosine_similarity(voices[a], voices[b]), a, b) for a, b in combinations(voices, 2)),
            default=(0.0, "", ""),
        )
        if score < SAME_VOICE_MIN:
            return data
        joined = [{**s, "speakerId": keep} if str(s.get("speakerId")) == drop else s for s in segs]
        data = {**data, "segments": joined}


def _parse_voice_entry(item: object) -> tuple[tuple[float, ...], int]:
    if not isinstance(item, dict):
        raise ValueError("ожидался объект записи голоса")
    rec = cast(dict[str, Any], item)
    vec = normalize_vec(_valid_embedding(rec.get("embedding")))
    samples = rec.get("samples", 1)
    if not vec or not isinstance(samples, int) or isinstance(samples, bool) or samples < 1:
        raise ValueError("некорректный вектор или число сэмплов")
    return vec, samples


def load_voice_store(path: Path) -> VoiceStore:
    if not path.is_file():
        return {}
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("корневой JSON должен быть объектом")
        voices = cast(dict[str, Any], raw).get("voices")
        if not isinstance(voices, dict):
            raise ValueError("отсутствует словарь voices")
        store: VoiceStore = {}
        for name, item in cast(dict[object, object], voices).items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("некорректное имя голоса")
            store[name.strip()] = _parse_voice_entry(item)
        return store
    except (OSError, UnicodeError, ValueError) as exc:
        raise RunError(f"некорректный файл голосов {path}: {exc}") from exc


def save_voice_store(path: Path, store: VoiceStore) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    payload = {
        "version": 1,
        "voices": {
            name: {
                "embedding": [round(v, 6) for v in vec],
                "samples": samples,
                "updated": now,
            }
            for name, (vec, samples) in sorted(store.items())
        },
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=".voices-", dir=path.parent, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(payload, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
    os.replace(tmp_path, path)


def match_speakers(
    centroids: dict[str, tuple[float, ...]],
    store: VoiceStore,
    threshold: float = 0.68,
) -> dict[str, str]:
    pairs = sorted(
        (
            (cosine_similarity(vec, ref), spk, name)
            for spk, vec in centroids.items()
            for name, (ref, _) in store.items()
        ),
        reverse=True,
    )
    matched: dict[str, str] = {}
    used_names: set[str] = set()
    for score, spk, name in pairs:
        if score < threshold:
            break
        if spk not in matched and name not in used_names:
            matched[spk] = name
            used_names.add(name)
    return matched


def upsert_voice(path: Path, name: str, embedding: Sequence[float]) -> int:
    clean = name.strip()
    if not clean:
        raise RunError("имя голоса не может быть пустым")
    vec = normalize_vec(embedding)
    if not vec:
        raise RunError("пустой или некорректный вектор голоса")
    store = load_voice_store(path)
    if clean in store and len(store[clean][0]) == len(vec):
        prev, n = store[clean]
        merged = normalize_vec([(a * n + b) / (n + 1) for a, b in zip(prev, vec, strict=True)])
        samples = n + 1
        store[clean] = (merged or vec, samples)
    else:
        samples = 1
        store[clean] = (vec, samples)
    save_voice_store(path, store)
    return samples


def remove_voice(path: Path, name: str) -> bool:
    clean = name.strip()
    store = load_voice_store(path)
    if clean not in store:
        return False
    del store[clean]
    save_voice_store(path, store)
    return True
