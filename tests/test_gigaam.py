import shutil
import sys
import types
import wave
from pathlib import Path

import pytest

from transcribe import gigaam
from transcribe.gigaam import detect_language

RUSSIAN = (
    "Давай откроем GitHub и посмотрим последние изменения, а потом обсудим сроки и бюджет, "
    "чтобы завтра спокойно начать работу"
)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("And so my fellow Americans ask not what your country can do for you.", "en"),
        ("Мы сегодня тестировали наш пайплайн транскрибации и диаризации.", "ru"),
        ("Мы деплоили сервис в Kubernetes и проверяли latency через Grafana.", "mixed"),
        ("Das ist ein deutscher Satz mit vielen schönen Wörtern über Straßen.", "auto"),
        ("Bonjour tout le monde, c'est très bien pour la démonstration.", "auto"),
        ("hi", "auto"),
    ],
)
def test_language_detection(text, language):
    assert detect_language(text) == language


def _row(start, end, text):
    words = [{"start": start, "end": end, "text": word} for word in text.split()]
    return {"start": start, "end": end, "text": text, "words": words}


@pytest.fixture
def fake_model(monkeypatch):
    """`rows` for the whole file, then one Russian word per retried clip."""
    fake = types.SimpleNamespace(rows=[], calls=[])

    def transcribe_file(path, **options):
        with wave.open(path, "rb") as wf:
            fake.calls.append((options["language"], wf.getnframes() / wf.getframerate()))
        return [_row(0.25, 0.5, "Ага.")] if options["language"] == "ru" else fake.rows

    engine = types.SimpleNamespace(transcribe_file=transcribe_file)
    runtime = gigaam._Runtime(engine, None, None, None, ru_hint="ru-en")
    monkeypatch.setattr(gigaam, "_runtime", lambda: runtime)
    return fake


def test_short_english_insert_in_russian_speech_is_recognized_again(fake_model, write_wav):
    wav = write_wav("call.wav", [0] * 16000 * 20)
    fake_model.rows = [_row(0.0, 5.0, RUSSIAN), _row(6.0, 7.0, "Mm-hmm."), _row(8, 11, "Ship it")]
    words, _ = gigaam.transcribe(wav, "ru")
    assert " ".join(w["text"] for w in words) == f"{RUSSIAN} Ага. Ship it"
    assert fake_model.calls == [("ru-en", 20.0), ("ru", 1.0)]
    assert next(w for w in words if w["text"] == "Ага.")["start"] == 6.25


def test_english_replies_in_a_bilingual_call_are_kept(fake_model, write_wav):
    english = "I have shared the report with the whole team already"
    fake_model.rows = [
        _row(0.0, 5.0, "Давай посмотрим отчёт вместе"),
        _row(6.0, 7.0, "Yeah."),
        _row(8.0, 14.0, english),
    ]
    assert "Yeah." in [w["text"] for w in gigaam.transcribe(write_wav("call.wav"), "ru")[0]]
    assert len(fake_model.calls) == 1


@pytest.mark.parametrize(
    ("text", "seconds", "probed", "hint", "language"),
    [
        (RUSSIAN, 60, 24.0, "ru-en", "ru"),
        ("Мы деплоили сервис в Kubernetes и проверяли latency", 10, 8.0, "ru-en", "ru"),
        ("And so my fellow Americans ask not what you can do", 10, 8.0, "en", "en"),
        ("hi", 10, 8.0, "auto", "auto"),
    ],
)
def test_language_is_probed_on_short_clips(
    fake_model, write_wav, text, seconds, probed, hint, language
):
    fake_model.rows = [_row(0.0, 5.0, text)]
    wav = write_wav("call.wav", [0] * 16000 * seconds)
    assert gigaam.transcribe(wav, "auto")[1] == language
    assert fake_model.calls == [("auto", probed), (hint, seconds)]


def test_hf_snapshot_is_downloaded_only_when_not_cached(monkeypatch):
    def snapshot_download(repo_id, local_files_only=False):
        if local_files_only and repo_id == "miss/repo":
            raise FileNotFoundError("not cached")
        return f"/{'cache' if local_files_only else 'net'}/{repo_id}"

    hub = types.SimpleNamespace(snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert gigaam._hf_snapshot("hit/repo") == Path("/cache/hit/repo")
    assert gigaam._hf_snapshot("miss/repo") == Path("/net/miss/repo")


def test_conv1_sees_silence_instead_of_the_upstream_zero_pad():
    mx, nn = pytest.importorskip("mlx.core"), pytest.importorskip("mlx.nn")
    conv = nn.Conv2d(1, 4, kernel_size=3)
    mel = mx.random.normal((2, 5, 6, 1))
    pad = [(0, 0), (2, 0), (1, 1), (0, 0)]
    expected = conv(mx.pad(mel, pad, constant_values=gigaam.LOG_MEL_FLOOR))
    for _ in range(2):  # patching twice must not stack
        gigaam._pad_conv1_with_silence(conv, mx, nn)
        assert mx.array_equal(conv(mx.pad(mel, pad)), expected)
    assert type(conv).__mro__[1] is nn.Conv2d


def test_missing_model_files_are_restored_without_touching_the_others(monkeypatch, tmp_path):
    src, target = tmp_path / "hub", tmp_path / "cache" / "multilingual_v2"
    src.mkdir()
    names = ("tokenizer.model", "config.json", gigaam.WEIGHTS)
    for name in names[:2]:
        (src / name).write_text("stock")
    monkeypatch.setattr(gigaam, "_hf_snapshot", lambda repo_id: src)
    monkeypatch.setattr(gigaam, "_build_weights", lambda src, out, mx, nn: out.write_text("stock"))

    def restored():
        gigaam._ensure_model_files(target, None, None)
        return [(target / name).read_text() for name in names]

    assert restored() == ["stock"] * 3
    (target / gigaam.WEIGHTS).write_text("fine-tuned")
    (target / "tokenizer.model").unlink()
    assert restored() == ["stock", "stock", "fine-tuned"]
    shutil.rmtree(src)  # nothing is missing, so the stock files are not needed
    assert restored() == ["stock", "stock", "fine-tuned"]
    assert len(list(target.iterdir())) == 3
