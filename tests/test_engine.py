import json
from pathlib import Path

import pytest

from transcribe.engine import (
    EngineError,
    FluidAudioEngine,
    _normalize_diar,
    _normalize_gigaam_words,
    _normalize_words,
    _resolve_hf_snapshot,
    resolve_asr_target,
    resolve_gigaam_precision,
)


@pytest.mark.parametrize("speakers, mode, expected", [
    ("off", "streaming", ["transcribe"]), ("auto", "offline", ["transcribe", "process"])])
def test_engine_reads_asr_and_diar(monkeypatch, tmp_path, speakers, mode, expected):
    calls = []
    def fake_run(cmd, **kwargs):
        calls.append(cmd[1])
        out = Path(cmd[cmd.index("--output-json" if "transcribe" in cmd else "--output") + 1])
        out.write_text(json.dumps({"wordTimings": [{"startTime": 0, "endTime": 1, "word": "hello"}], "text": "hello"}
                                  if "transcribe" in cmd else {"segments": []}))
    monkeypatch.setattr("subprocess.run", fake_run)
    tr = FluidAudioEngine(binary=Path("engine"), diar_mode=mode).transcribe(
        tmp_path / "in.wav", speakers=speakers)
    assert tr.words[0]["text"] == "hello"
    assert calls == expected
    assert tr.diar_status == ("skipped" if speakers == "off" else "success")


def test_engine_reports_subprocess_failure(monkeypatch):
    import subprocess
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="boom")
    monkeypatch.setattr("subprocess.run", fail)
    with pytest.raises(EngineError, match="boom"):
        FluidAudioEngine(binary=Path("engine")).transcribe(Path("in.wav"), speakers="off")


def test_auto_diarization_failure_returns_asr_once(monkeypatch, tmp_path):
    calls = {"asr": 0, "diar": 0}
    engine = FluidAudioEngine(binary=Path("engine"))

    def asr(wav, lang):
        calls["asr"] += 1
        return {"wordTimings": [{"startTime": 0, "endTime": 1, "word": "hello"}], "text": "hello"}

    def diar(wav, num, **kwargs):
        calls["diar"] += 1
        raise EngineError("diar", "CoreML boom")

    monkeypatch.setattr(engine, "_run_transcribe", asr)
    monkeypatch.setattr(engine, "_run_process", diar)
    result = engine.transcribe(tmp_path / "in.wav", speakers="auto")
    assert calls == {"asr": 1, "diar": 1}
    assert result.words and result.diar_status == "failed"
    assert result.diar_error == "CoreML boom"


def test_explicit_diarization_failure_remains_fatal(monkeypatch, tmp_path):
    engine = FluidAudioEngine(binary=Path("engine"))
    monkeypatch.setattr(engine, "_run_transcribe", lambda wav, lang: {
        "wordTimings": [{"startTime": 0, "endTime": 1, "word": "hello"}], "text": "hello"})
    monkeypatch.setattr(engine, "_run_process", lambda wav, num, **kwargs: (_ for _ in ()).throw(
        EngineError("diar", "CoreML boom")))
    with pytest.raises(EngineError, match="CoreML boom"):
        engine.transcribe(tmp_path / "in.wav", speakers="2")


@pytest.mark.parametrize("speakers", ["autp", "0", "-1", "²", "2.5", "", "1" * 5000])
def test_invalid_speakers_fail_before_asr(monkeypatch, speakers):
    engine = FluidAudioEngine(binary=Path("engine"))
    def unexpected(*args):
        pytest.fail("ASR must not start with invalid arguments")
    monkeypatch.setattr(engine, "_run_transcribe", unexpected)
    with pytest.raises(EngineError, match="--speakers"):
        engine.transcribe(Path("in.wav"), speakers=speakers)


@pytest.mark.parametrize("word", [None, {}, {"startTime": None, "endTime": 1, "word": "hi"},
                                  {"startTime": 2, "endTime": 1, "word": "hi"},
                                  {"startTime": float("nan"), "endTime": 1, "word": "hi"},
                                  {"startTime": 0, "endTime": 1, "word": None}])
def test_malformed_words_are_engine_errors(word):
    with pytest.raises(EngineError, match="wordTimings"):
        _normalize_words({"wordTimings": [word]})


def test_malformed_diarization_uses_auto_fallback(monkeypatch, tmp_path):
    engine = FluidAudioEngine(binary=Path("engine"))
    monkeypatch.setattr(engine, "_run_transcribe", lambda *args: {
        "wordTimings": [{"startTime": 0, "endTime": 1, "word": "hello"}]})
    monkeypatch.setattr(engine, "_run_process", lambda *args, **kwargs: {"segments": [{"startTimeSeconds": None}]})
    result = engine.transcribe(tmp_path / "in.wav", speakers="auto")
    assert result.words and result.diar_status == "failed"
    assert "segments" in result.diar_error
    with pytest.raises(EngineError, match="segments"):
        engine.transcribe(tmp_path / "in.wav", speakers="2")


def test_engine_json_is_checked_and_removed(monkeypatch, tmp_path):
    outputs = []
    def fake_run(cmd, **kwargs):
        output = Path(cmd[-1])
        outputs.append(output)
        output.write_text("[]")
    monkeypatch.setattr("subprocess.run", fake_run)
    with pytest.raises(EngineError, match="JSON-объект"):
        FluidAudioEngine(binary=Path("engine")).transcribe(tmp_path / "in.wav")
    assert outputs and not outputs[0].exists()


def test_normalization_orders_words_and_speakers():
    words = _normalize_words({"wordTimings": [
        {"startTime": 2, "endTime": 3, "word": "later"},
        {"startTime": 0, "endTime": 1, "word": "first"}]})
    diar, count = _normalize_diar({"segments": [
        {"startTimeSeconds": 2, "endTimeSeconds": 3, "speakerId": "b"},
        {"startTimeSeconds": 0, "endTimeSeconds": 1, "speakerId": "a"}]})
    assert [w["text"] for w in words] == ["first", "later"]
    assert count == 2 and [s[2] for s in diar] == ["S1", "S2"]


def test_resolve_asr_target_routing():
    assert resolve_asr_target("auto", "auto", "auto") == ("gigaam", "multilingual_v2")
    assert resolve_asr_target("auto", "auto", "ru") == ("gigaam", "multilingual_v2")
    assert resolve_asr_target("auto", "auto", "en") == ("parakeet", "v3")
    assert resolve_asr_target("auto", "v4_rnnt", "auto") == ("gigaam", "v4_rnnt")
    assert resolve_asr_target("auto", "ultra", "ru") == ("parakeet", "ultra")
    assert resolve_asr_target("gigaam", "auto", "en") == ("gigaam", "multilingual_v2")
    assert resolve_asr_target("parakeet", "auto", "ru") == ("parakeet", "v3")
    with pytest.raises(EngineError, match="несовместима"):
        resolve_asr_target("gigaam", "ultra", "ru")
    with pytest.raises(EngineError, match="несовместима"):
        resolve_asr_target("parakeet", "v4_rnnt", "ru")


def test_gigaam_words_normalization_and_parallel_offline_ane(monkeypatch, tmp_path):
    engine = FluidAudioEngine(
        binary=Path("engine"),
        model="multilingual_v2",
        diar_mode="offline",
        asr_engine="gigaam",
    )
    seen_diar_kwargs = {}

    def fake_gigaam(wav, model_name, lang):
        assert model_name == "multilingual_v2"
        return {
            "segments": [
                {"words": [{"start": 1.0, "end": 1.4, "text": "мир"}, {"start": 0.2, "end": 0.8, "text": "Привет,"}]}
            ]
        }

    def fake_process(wav, num, **kwargs):
        seen_diar_kwargs.update(kwargs)
        return {"segments": [
            {"startTimeSeconds": 0.0, "endTimeSeconds": 1.0, "speakerId": "a"},
            {"startTimeSeconds": 1.0, "endTimeSeconds": 2.0, "speakerId": "b"},
        ]}

    monkeypatch.setattr(engine, "_run_gigaam", fake_gigaam)
    monkeypatch.setattr(engine, "_run_process", fake_process)
    tr = engine.transcribe(tmp_path / "in.wav", lang="ru", speakers="auto")
    assert [w["text"] for w in tr.words] == ["Привет,", "мир"]
    assert seen_diar_kwargs.get("compute_units") == "ane"
    assert seen_diar_kwargs.get("cancel") is not None
    assert tr.engine == "gigaam-mlx-multilingual_v2 + fluidaudio-offline"


def test_malformed_gigaam_words_are_engine_errors():
    with pytest.raises(EngineError, match="gigaam-mlx"):
        _normalize_gigaam_words({"segments": [{"words": [{"start": 2.0, "end": 1.0, "text": "bad"}]}]})


def test_resolve_hf_snapshot_prefers_local_cache(monkeypatch):
    import sys
    import types
    calls = []

    def fake_snapshot(repo_id, local_files_only=False):
        calls.append((repo_id, local_files_only))
        if local_files_only and repo_id == "miss/repo":
            raise FileNotFoundError("not cached")
        return f"/cache/{repo_id}"

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot))
    assert _resolve_hf_snapshot("hit/repo") == "/cache/hit/repo"
    assert _resolve_hf_snapshot("miss/repo") == "/cache/miss/repo"
    assert calls == [
        ("hit/repo", True),
        ("miss/repo", True),
        ("miss/repo", False),
    ]


def test_resolve_gigaam_precision():
    assert resolve_gigaam_precision("multilingual_v2", "auto") == "int8"
    assert resolve_gigaam_precision("v4_rnnt", "auto") == "fp16"
    assert resolve_gigaam_precision("multilingual_v2", "fp16") == "fp16"
    with pytest.raises(EngineError, match="точность"):
        resolve_gigaam_precision("multilingual_v2", "int4")
