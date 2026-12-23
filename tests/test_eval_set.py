import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "eval_set", Path(__file__).resolve().parents[1] / "scripts/eval_set.py"
)
eval_set = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(eval_set)


def turn(speaker, start, text):
    return {"speaker": speaker, "start": start, "text": text}


def test_score_ignores_case_punctuation_and_speaker_names():
    ref = [turn("Аня", 0, "Всё, запускаем Docker!"), turn("Олег", 2, "Хорошо.")]
    hyp = [turn("S2", 0, "все запускаем docker"), turn("S1", 2, "хорошо")]
    res = eval_set.score(ref, hyp)
    assert res["substituted"] == res["missed"] == res["extra"] == res["wrong_speaker"] == 0
    assert (res["words"], res["latin"], res["latin_ok"]) == (4, 1, 1)


def test_score_counts_word_and_speaker_errors():
    ref = [turn("A", 0, "один два три четыре"), turn("B", 5, "пять шесть")]
    hyp = [turn("S1", 0, "один двести четыре пять шесть семь")]
    res = eval_set.score(ref, hyp)
    assert (res["substituted"], res["missed"], res["extra"]) == (1, 1, 1)
    assert (res["wrong_speaker"], res["aligned"]) == (2, 5)
    assert (res["speakers_hyp"], res["speakers_ref"]) == (1, 2)


def test_score_handles_empty_transcript():
    res = eval_set.score([turn("A", 0, "да")], [])
    assert res["missed"] == 1 and res["wrong_speaker"] == 0
