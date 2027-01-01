import shutil
import types
import wave
from pathlib import Path

import pytest

from transcribe import RunError, gigaam
from transcribe.language import detect_language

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
    fake = types.SimpleNamespace(rows=[], retried=[])

    def transcribe_file(path, **options):
        if options["language"] == "ru-en":
            return fake.rows
        with wave.open(path, "rb") as wf:
            fake.retried.append(wf.getnframes() / wf.getframerate())
        return [_row(0.25, 0.5, "Ага.")]

    runtime = gigaam._Runtime(
        mx=types.SimpleNamespace(clear_cache=lambda: None),
        gigaam=types.SimpleNamespace(transcribe_file=transcribe_file),
        model=None,
        tokenizer=None,
        vad=None,
    )
    monkeypatch.setattr(gigaam, "_runtime", lambda: runtime)
    monkeypatch.setattr(gigaam, "_ru_language_hint", lambda model, mx: "ru-en")
    return fake


def test_short_english_insert_in_russian_speech_is_recognized_again(fake_model, write_wav):
    wav = write_wav("call.wav", [0] * 16000 * 20)
    fake_model.rows = [_row(0.0, 5.0, RUSSIAN), _row(6.0, 7.0, "Mm-hmm."), _row(8, 11, "Ship it")]
    words = gigaam.transcribe(wav, "ru")
    assert " ".join(w["text"] for w in words) == f"{RUSSIAN} Ага. Ship it"
    assert fake_model.retried == [1.0]
    assert next(w for w in words if w["text"] == "Ага.")["start"] == 6.25


def test_english_replies_in_a_bilingual_call_are_kept(fake_model, write_wav):
    english = "I have shared the report with the whole team already"
    fake_model.rows = [
        _row(0.0, 5.0, "Давай посмотрим отчёт вместе"),
        _row(6.0, 7.0, "Yeah."),
        _row(8.0, 14.0, english),
    ]
    assert "Yeah." in [w["text"] for w in gigaam.transcribe(write_wav("call.wav"), "ru")]
    assert fake_model.retried == []


def test_model_failure_is_a_run_error(monkeypatch, write_wav):
    def broken():
        raise ValueError("Metal OOM")

    monkeypatch.setattr(gigaam, "_runtime", broken)
    for call in (gigaam.probe_language, lambda wav: gigaam.transcribe(wav, "ru")):
        with pytest.raises(RunError, match="Metal OOM"):
            call(write_wav("a.wav"))


def test_language_probe_listens_to_the_loud_parts(write_wav):
    rate, samples = 16000, [0] * 16000 * 60
    for second in (12, 30, 48):
        samples[second * rate : (second + 1) * rate] = [8000, -8000] * (rate // 2)
    offsets = gigaam._probe_offsets(write_wav("long.wav", samples))
    for offset, second in zip(offsets, (12, 30, 48), strict=True):
        assert abs(offset / rate - (second - 4)) <= 3.5
    assert gigaam._probe_offsets(write_wav("short.wav")) == [0]


def test_hf_snapshot_prefers_local_cache(monkeypatch):
    calls = []

    def snapshot_download(repo_id, local_files_only=False):
        calls.append((repo_id, local_files_only))
        if local_files_only and repo_id == "miss/repo":
            raise FileNotFoundError("not cached")
        return f"/cache/{repo_id}"

    hub = types.SimpleNamespace(snapshot_download=snapshot_download)
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", hub)
    assert gigaam._hf_snapshot("hit/repo") == Path("/cache/hit/repo")
    assert gigaam._hf_snapshot("miss/repo") == Path("/cache/miss/repo")
    assert calls == [("hit/repo", True), ("miss/repo", True), ("miss/repo", False)]


def test_ru_language_hint_skips_double_mix_for_preblended_weights():
    mx = pytest.importorskip("mlx.core")

    def hint(rows):
        embedding = types.SimpleNamespace(weight=mx.array(rows))
        return gigaam._ru_language_hint(types.SimpleNamespace(language_embedding=embedding), mx)

    assert hint([[0.5, 0.5], [0.5, 0.5], [0.0, 1.0]]) == "ru"
    assert hint([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]) == "ru-en"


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
    for name in ("tokenizer.model", "config.json"):
        (src / name).write_text("stock")
    built = []

    def fake_build(src, out, mx, nn):
        built.append(out.name)
        out.write_text("stock")

    monkeypatch.setattr(gigaam, "_hf_snapshot", lambda repo_id: src)
    monkeypatch.setattr(gigaam, "_build_weights", fake_build)
    mx = types.SimpleNamespace(clear_cache=lambda: None)

    def files():
        return {f.name: f.read_text() for f in target.iterdir()}

    gigaam._ensure_model_files(target, mx, None)
    assert files() == dict.fromkeys(gigaam.MODEL_FILES, "stock")
    assert built == [gigaam.WEIGHTS]

    # Only the tokenizer is gone: fine-tuned weights stay and nothing is rebuilt.
    (target / gigaam.WEIGHTS).write_text("personal")
    (target / "tokenizer.model").unlink()
    gigaam._ensure_model_files(target, mx, None)
    assert files()[gigaam.WEIGHTS] == "personal" and len(built) == 1
    assert files()["tokenizer.model"] == "stock"

    # The weights are gone or cut short: the neighbours survive the rebuild.
    (target / "weights_int8.safetensors").write_text("old personal")
    (target / gigaam.WEIGHTS).write_text("")
    gigaam._ensure_model_files(target, mx, None)
    assert files()["weights_int8.safetensors"] == "old personal" and len(built) == 2

    shutil.rmtree(src)  # nothing is missing, so the stock files are not needed
    gigaam._ensure_model_files(target, mx, None)
    assert [p.name for p in target.parent.iterdir()] == ["multilingual_v2"]
