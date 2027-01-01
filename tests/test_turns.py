from random import Random

import pytest
from conftest import words

from transcribe import turns
from transcribe.turns import assign_speaker, build_turns
from transcribe.voices import Segment


def test_speaker_window_matches_full_scan(monkeypatch):
    rnd, compared = Random(7), []
    starts = sorted(rnd.uniform(0, 500) for _ in range(300))
    diar = [
        Segment(s, s + rnd.uniform(1, 30), f"S{i % 3}", rnd.random()) for i, s in enumerate(starts)
    ]
    starts = sorted(rnd.uniform(0, 550) for _ in range(700))
    spoken = words(*((s, s + rnd.uniform(0.05, 3), "word") for s in starts))

    def check(word, near):
        compared.append(len(near))
        found = assign_speaker(word, near)
        assert found == assign_speaker(word, diar)
        return found

    monkeypatch.setattr(turns, "assign_speaker", check)
    build_turns(spoken, diar)
    assert 0 < sum(compared) < len(spoken) * len(diar) / 5


def test_best_quality_speaker_wins_then_the_nearest_one():
    (word,) = words((1.0, 2.0, "да"))
    both = [Segment(0.0, 2.0, "S1", 0.5), Segment(1.5, 3.0, "S2", 0.9)]
    assert assign_speaker(word, both) == "S2"
    assert assign_speaker(word, [Segment(6.0, 7.0, "S1"), Segment(5.0, 6.0, "S2")]) == "S2"
    assert assign_speaker(word, [Segment(8.0, 9.0, "S1")]) is None


def test_stray_word_goes_back_to_the_person_speaking():
    sentence = (
        (0.0, 0.3, "Мы"),
        (0.35, 0.65, "сегодня"),
        (0.7, 0.9, "тут"),
        (0.95, 1.4, "говорили."),
    )
    answer = (1.9, 2.2, "Да,"), (2.25, 2.6, "конечно"), (2.65, 3.1, "верно.")
    spans = (0.0, 0.68, "S1"), (0.68, 0.92, "S2"), (0.92, 1.5, "S1"), (1.85, 3.2, "S2")
    found = build_turns(words(*sentence, *answer), [Segment(*span) for span in spans])
    assert [turn["speaker"] for turn in found] == ["S1", "S2"]


def test_cues_respect_limits_but_a_long_word_stays_whole():
    spoken = words(*((i * 0.4, i * 0.4 + 0.3, "слово") for i in range(150)))
    cues = build_turns(spoken, [Segment(0, 60, "S1")], max_chars=80, max_duration=6.0)
    assert all(len(c["text"]) <= 80 and c["end"] - c["start"] <= 6 for c in cues)
    long_word = words((10.0, 18.5, "w" * 95))
    (cue,) = build_turns(long_word, [Segment(10.0, 18.5, "S1")], max_chars=80, max_duration=6.0)
    assert cue == {"speaker": "S1", **long_word[0]}


def test_long_pause_starts_a_new_turn():
    spoken = words((0.0, 1.0, "раз"), (2.5, 3.0, "два"), (4.6, 5.0, "три"))
    assert [t["text"] for t in build_turns(spoken, [Segment(0, 5, "S1")])] == ["раз два", "три"]


@pytest.mark.parametrize(
    ("start", "end", "marked"),
    [(1.6, 3.0, True), (1.7, 2.2, True), (1.7, 3.0, False), (1, 1.2, False)],
)
def test_only_noticeable_talk_over_is_marked(start, end, marked):
    diar = [Segment(0.0, 2.0, "S1", 1.0), Segment(start, end, "S2", 0.5)]
    (turn,) = build_turns(words((0.0, 2.0, "говорю")), diar)
    assert turn.get("overlap") == (["S2"] if marked else None)
