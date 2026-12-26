from pathlib import Path
from typing import Literal

import pytest

import transcribe.run as tr
from transcribe import RunError
from transcribe.voices import (
    cosine_similarity,
    extract_speaker_embeddings,
    load_voice_store,
    match_speakers,
    merge_same_voice,
    normalize_vec,
    remove_voice,
    upsert_voice,
)


def test_cosine_similarity_and_normalize():
    assert normalize_vec([]) == ()
    assert normalize_vec([0.0, 0.0]) == ()
    assert normalize_vec([3.0, 4.0]) == pytest.approx((0.6, 0.8))
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_extract_weighted_embeddings_and_one_to_one_match():
    data = {
        "segments": [
            {
                "speakerId": "a",
                "startTimeSeconds": 0.0,
                "endTimeSeconds": 1.0,
                "embedding": [0.0, 1.0],
            },
            {
                "speakerId": "a",
                "startTimeSeconds": 1.0,
                "endTimeSeconds": 10.0,
                "embedding": [1.0, 0.0],
            },
            {
                "speakerId": "b",
                "startTimeSeconds": 10.0,
                "endTimeSeconds": 12.0,
                "embedding": [0.95, 0.31],
            },
        ]
    }
    centroids = extract_speaker_embeddings(data, {"a": "S1", "b": "S2"})
    assert set(centroids) == {"S1", "S2"}
    assert centroids["S1"][0] > 0.99

    store = {
        "Серёжа": (normalize_vec([1.0, 0.0]), 1),
        "Аня": (normalize_vec([0.0, 1.0]), 1),
    }
    matched = match_speakers(centroids, store, threshold=0.68)
    assert matched == {"S1": "Серёжа"}


def test_voice_store_upsert_corrupt_and_remove(tmp_path: Path):
    store_path = tmp_path / "voices.json"
    assert load_voice_store(store_path) == {}

    assert upsert_voice(store_path, "Серёжа", [1.0, 0.0]) == 1
    assert upsert_voice(store_path, "Серёжа", [0.0, 1.0]) == 2
    store = load_voice_store(store_path)
    vec, samples = store["Серёжа"]
    assert samples == 2
    assert vec == pytest.approx((0.707106, 0.707106), abs=1e-4)

    assert remove_voice(store_path, "Серёжа") is True
    assert remove_voice(store_path, "Серёжа") is False

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(RunError, match="некорректный файл голосов"):
        load_voice_store(bad)


def _diar(*segs: tuple[str | int, list[float]]) -> dict[str, object]:
    return {
        "segments": [
            {"startTimeSeconds": i, "endTimeSeconds": i + 1, "speakerId": spk, "embedding": vec}
            for i, (spk, vec) in enumerate(segs)
        ]
    }


def test_merge_same_voice_joins_only_near_identical_speakers():
    data = _diar(("a", [1.0, 0.0]), ("b", [0.0, 1.0]), ("c", [0.75, 0.66]), ("a", [1.0, 0.0]))
    assert [s["speakerId"] for s in merge_same_voice(data)["segments"]] == ["a", "b", "a", "a"]

    different = _diar((1, [1.0, 0.0]), (2, [0.66, 0.75]))
    assert merge_same_voice(different) == different


@pytest.mark.parametrize("data", [{}, {"segments": None}, {"segments": [None, {"speakerId": 1}]}])
def test_merge_same_voice_leaves_incomplete_data_alone(data: dict[str, object]):
    assert merge_same_voice(data) == data


def test_run_diarization_merges_voices_only_for_auto_count(monkeypatch: pytest.MonkeyPatch):
    data = _diar(("a", [1.0, 0.0]), ("b", [0.9, 0.1]))
    monkeypatch.setattr(tr, "_run_fluid", lambda *a, **k: data)

    def speakers(spec: Literal["auto"] | int) -> set[str]:
        res = tr.run_diarization(Path("fluid"), Path("a.wav"), spec)
        return {s["speakerId"] for s in res["segments"]}

    assert speakers("auto") == {"a"}
    assert speakers(2) == {"a", "b"}
