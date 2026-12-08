from pathlib import Path

import pytest

from transcribe import RunError
from transcribe.vocab import apply_vocab_to_words, load_vocab, write_parakeet_vocab


def test_load_vocab_and_write_parakeet_terms(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "# комментарий\n\nGBrain = джибрейн, жбрейн, джи брейн\nFluidAudio\nGBrain = ещё алиас\n",
        encoding="utf-8",
    )
    entries = load_vocab(vocab_file)
    assert len(entries) == 3
    assert entries[0].canonical == "GBrain"
    assert entries[0].aliases == ("джибрейн", "жбрейн", "джи брейн")

    out = write_parakeet_vocab(entries, tmp_path / "parakeet.txt")
    assert out.read_text(encoding="utf-8").splitlines() == ["GBrain", "FluidAudio"]

    with pytest.raises(RunError, match="файл словаря не найден"):
        load_vocab(tmp_path / "missing.txt")


def test_apply_vocab_multiword_punctuation_and_fuzzy(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "GBrain = джи брейн, жбрейн\nAntigravity\nСережа\n",
        encoding="utf-8",
    )
    entries = load_vocab(vocab_file)
    words = [
        {"start": 0.0, "end": 0.3, "text": "«джи"},
        {"start": 0.3, "end": 0.6, "text": "брейн»,"},
        {"start": 0.7, "end": 1.1, "text": "Antigraviti!"},
        {"start": 1.2, "end": 1.5, "text": "Сережо"},
        {"start": 1.6, "end": 1.9, "text": "дом"},
    ]
    res = list(apply_vocab_to_words(words, entries))
    assert res == [
        {"start": 0.0, "end": 0.6, "text": "«GBrain»,"},
        {"start": 0.7, "end": 1.1, "text": "Antigravity!"},
        {"start": 1.2, "end": 1.5, "text": "Сережа"},
        {"start": 1.6, "end": 1.9, "text": "дом"},
    ]
