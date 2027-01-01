import pytest
from conftest import words

from transcribe.turns import assign_speakers, build_turns
from transcribe.voices import Segment


def _speakers(span, *diar):
    return assign_speakers(words((*span, "да")), [Segment(*item) for item in diar])


def test_speaker_who_shares_most_of_the_word_wins_then_the_nearest_one():
    assert _speakers((1.0, 2.0), (0.0, 1.4, "S1"), (1.3, 3.0, "S2")) == ["S2"]
    assert _speakers((1.0, 2.0), (0.0, 2.0, "S2"), (0.5, 3.0, "S1")) == ["S2"]
    assert _speakers((6.5, 7.0), (0.0, 5.0, "S1"), (9.0, 10.0, "S2")) == ["S1"]
    assert _speakers((1.0, 2.0), (8.0, 9.0, "S1")) == [None]
    assert _speakers((8.0, 9.0), (1.0, 2.0, "S1")) == [None]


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
    (turn,) = build_turns(
        words((0.0, 2.0, "говорю")), [Segment(0.0, 2.0, "S1"), Segment(start, end, "S2")]
    )
    assert turn.get("overlap") == (["S2"] if marked else None)
