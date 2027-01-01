from random import Random

from transcribe import turns
from transcribe.turns import assign_speaker, build_turns
from transcribe.voices import Segment


def _words(*items):
    return [{"start": start, "end": end, "text": text} for start, end, text in items]


def test_speaker_window_matches_full_scan(monkeypatch):
    rnd = Random(7)
    starts = sorted(rnd.uniform(0, 500) for _ in range(300))
    diar = [
        Segment(s, s + rnd.uniform(1, 30), f"S{i % 3}", rnd.random()) for i, s in enumerate(starts)
    ]
    starts = sorted(rnd.uniform(0, 550) for _ in range(700))
    words = _words(*((s, s + rnd.uniform(0.05, 3), "word") for s in starts))
    checked = 0

    def check(word, near):
        nonlocal checked
        checked += len(near)
        assert assign_speaker(word, near) == assign_speaker(word, diar)
        return assign_speaker(word, near)

    monkeypatch.setattr(turns, "assign_speaker", check)
    build_turns(words, diar)
    assert 0 < checked < len(words) * len(diar) / 5


def test_best_quality_speaker_wins_then_the_nearest_one():
    word = _words((1.0, 2.0, "да"))[0]
    both = [Segment(0.0, 2.0, "S1", 0.5), Segment(1.5, 3.0, "S2", 0.9)]
    assert assign_speaker(word, both) == "S2"
    assert assign_speaker(word, [Segment(6.0, 7.0, "S1"), Segment(5.0, 6.0, "S2")]) == "S2"
    assert assign_speaker(word, [Segment(8.0, 9.0, "S1")]) is None


def test_stray_word_goes_back_to_the_person_speaking():
    words = _words(
        (0.0, 0.3, "Мы"),
        (0.35, 0.65, "сегодня"),
        (0.70, 0.90, "тут"),
        (0.95, 1.40, "говорили."),
        (1.90, 2.20, "Да,"),
        (2.25, 2.60, "конечно"),
        (2.65, 3.10, "верно."),
    )
    diar = [
        Segment(0.0, 0.68, "S1"),
        Segment(0.68, 0.92, "S2"),
        Segment(0.92, 1.50, "S1"),
        Segment(1.85, 3.20, "S2"),
    ]
    assert [t["speaker"] for t in build_turns(words, diar)] == ["S1", "S2"]


def test_cues_respect_limits_but_a_long_word_stays_whole():
    words = _words(*((i * 0.4, i * 0.4 + 0.3, "слово") for i in range(150)))
    cues = build_turns(words, [Segment(0, 60, "S1")], max_chars=80, max_duration=6.0)
    assert all(len(c["text"]) <= 80 and c["end"] - c["start"] <= 6 for c in cues)
    long_word = _words((10.0, 18.5, "w" * 95))
    assert build_turns(long_word, [Segment(10.0, 18.5, "S1")], max_chars=80, max_duration=6.0) == [
        {"speaker": "S1", "start": 10.0, "end": 18.5, "text": "w" * 95}
    ]


def test_crosstalk_is_marked():
    words = _words((0.0, 0.5, "Привет,"), (0.6, 1.2, "как"), (1.3, 2.0, "дела?"), (2.5, 3.0, "Да!"))
    diar = [Segment(0.0, 2.1, "S1"), Segment(1.0, 1.8, "S2"), Segment(2.4, 3.1, "S2")]
    first, second = build_turns(words, diar)
    assert (first["speaker"], first["overlap"]) == ("S1", ["S2"])
    assert "overlap" not in second
