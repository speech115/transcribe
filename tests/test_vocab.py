from pathlib import Path

import pytest

from transcribe import RunError
from transcribe.vocab import apply_vocab_to_words, load_vocab


def test_load_vocab(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "# комментарий\n\nGBrain = джибрейн, жбрейн, джи брейн\nFluidAudio\nGBrain = ещё алиас\n",
        encoding="utf-8",
    )
    entries = load_vocab(vocab_file)
    assert len(entries) == 3
    assert entries[0].canonical == "GBrain"
    assert entries[0].aliases == ("джибрейн", "жбрейн", "джи брейн")

    with pytest.raises(RunError, match="файл словаря не найден"):
        load_vocab(tmp_path / "missing.txt")


def test_apply_vocab_multiword_punctuation_and_case(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("GBrain = джи брейн, жбрейн\nAntigravity\n", encoding="utf-8")
    words = [
        {"start": 0.0, "end": 0.3, "text": "«джи"},
        {"start": 0.3, "end": 0.6, "text": "брейн»,"},
        {"start": 0.7, "end": 1.1, "text": "antigravity!"},
        {"start": 1.6, "end": 1.9, "text": "дом"},
    ]
    assert list(apply_vocab_to_words(words, load_vocab(vocab_file))) == [
        {"start": 0.0, "end": 0.6, "text": "«GBrain»,"},
        {"start": 0.7, "end": 1.1, "text": "Antigravity!"},
        {"start": 1.6, "end": 1.9, "text": "дом"},
    ]


def test_ordinary_words_close_to_a_term_are_kept(tmp_path: Path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("GBrain\nClaude\nNotion\n1Password\npstack\nтайминги\n", encoding="utf-8")
    text = "The brain clause, motion nation password stack тайминга"
    words = [{"start": float(i), "end": i + 0.5, "text": t} for i, t in enumerate(text.split())]
    res = apply_vocab_to_words(words, load_vocab(vocab_file))
    assert " ".join(w["text"] for w in res) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Уголовный кодекс и опус Баха", "Уголовный кодекс и опус Баха"),
        ("Агентство читает трудовой кодекс", "Агентство читает трудовой кодекс"),
        ("Запусти агента в «кодексе», пожалуйста", "Запусти агента в «Codex», пожалуйста"),
        ("Клод или кодекс?", "Claude или Codex?"),
        ("Кодекс " + "слово " * 29 + "модель", "Codex " + "слово " * 29 + "модель"),
        ("Кодекс " + "слово " * 30 + "модель", "Кодекс " + "слово " * 30 + "модель"),
    ],
)
def test_question_mark_alias_needs_ai_context(tmp_path: Path, text: str, expected: str):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "Codex = Codecs, кодекс?, кодексе?\nOpus = опус?\nClaude = клод\n", encoding="utf-8"
    )
    words = [{"start": float(i), "end": i + 0.5, "text": t} for i, t in enumerate(text.split())]
    res = apply_vocab_to_words(words, load_vocab(vocab_file))
    assert " ".join(w["text"] for w in res) == expected
