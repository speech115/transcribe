import pytest

from transcribe import RunError
from transcribe.vocab import apply_vocab, load_vocab

VOCAB = """
# Закомментировано = дом
GBrain = джи брейн, жбрейн
GBrain = ещё алиас
Ji = джи
Antigravity
Notion
тайминги
Codex = Codecs, кодекс?, кодексе?
Opus = опус?
Claude = клод
"""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("«джи брейн», antigravity! дом", "«GBrain», Antigravity! дом"),
        ("The brain motion тайминга", "The brain motion тайминга"),
        ("Уголовный кодекс и опус Баха", "Уголовный кодекс и опус Баха"),
        ("Агентство читает трудовой кодекс", "Агентство читает трудовой кодекс"),
        ("Запусти агента в «кодексе», пожалуйста", "Запусти агента в «Codex», пожалуйста"),
        ("Клод или кодекс?", "Claude или Codex?"),
        ("Кодекс " + "слово " * 29 + "модель", "Codex " + "слово " * 29 + "модель"),
        ("Кодекс " + "слово " * 30 + "модель", "Кодекс " + "слово " * 30 + "модель"),
    ],
)
def test_terms_are_replaced_and_ambiguous_ones_only_near_ai_words(tmp_path, text, expected):
    path = tmp_path / "vocab.txt"
    path.write_text(VOCAB, encoding="utf-8")
    spoken = [{"start": i, "end": i + 0.5, "text": t} for i, t in enumerate(text.split())]
    fixed = apply_vocab(spoken, load_vocab(path))
    assert " ".join(w["text"] for w in fixed) == expected
    assert (fixed[0]["start"], fixed[-1]["end"]) == (0, len(spoken) - 0.5)
    assert fixed[0]["end"] == (1.5 if "GBrain" in expected else 0.5)


def test_missing_vocabulary_is_a_run_error(tmp_path):
    with pytest.raises(RunError, match="missing"):
        load_vocab(tmp_path / "missing.txt")
