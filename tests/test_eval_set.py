import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "eval_set", Path(__file__).resolve().parents[1] / "scripts/eval_set.py"
)
eval_set = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eval_set)


def _score(ref, hyp, *keys):
    turns = (
        [dict(zip(("speaker", "start", "text"), t, strict=True)) for t in x] for x in (ref, hyp)
    )
    return tuple(map(eval_set.score(*turns).get, keys))


def test_score_counts_errors_but_not_case_punctuation_or_speaker_names():
    errors = "words", "substituted", "missed", "extra", "wrong_speaker", "latin_ok"
    ref = [("Аня", 0, "Всё, запускаем Docker!"), ("Олег", 2, "Хорошо.")]
    assert _score(ref, [("S2", 0, "все запускаем docker"), ("S1", 2, "хорошо")], *errors) == (
        (4, 0, 0, 0, 0, 1)
    )
    ref = [("A", 0, "один два три четыре"), ("B", 5, "пять шесть")]
    hyp = [("S1", 0, "один двести четыре пять шесть семь")]
    assert _score(ref, hyp, *errors) == (6, 1, 1, 1, 2, 0)
    assert _score([("A", 0, "да")], [], *errors) == (1, 0, 1, 0, 0, 0)
