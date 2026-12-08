from pathlib import Path

import pytest

from transcribe import RunError
from transcribe.voices import (
    cosine_similarity,
    extract_speaker_embeddings,
    load_voice_store,
    match_speakers,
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
