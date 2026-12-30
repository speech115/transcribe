import json
import os
import shutil
import sys
import types
import wave
from array import array
from pathlib import Path
from random import Random

import pytest

import transcribe.run as tr
from transcribe.run import (
    AutoProbe,
    DiarFailed,
    DiarOk,
    DiarSkipped,
    GigaAm,
    Parakeet,
    RunError,
    RunOptions,
    SpeakerRange,
    _build_artifacts,
    _fetch_youtube_audio,
    _hf_snapshot,
    _parse_diar_full,
    _parse_words,
    _publish_artifacts,
    _render_subtitles,
    _select_probe_offsets,
    _transcribe,
    assign_speaker,
    default_out_root,
    detect_language,
    format_duration,
    merge_words_to_turns,
    normalize_formats,
    parse_speakers,
    resolve_asr_plan,
    run,
    run_diarization,
    safe_folder_name,
)


def test_resolve_asr_plan_and_language_detection():
    assert resolve_asr_plan("auto", "auto") == AutoProbe()
    assert resolve_asr_plan("auto", "ru") == GigaAm(lang="ru")
    assert resolve_asr_plan("auto", "en") == GigaAm(lang="en")
    assert resolve_asr_plan("parakeet", "en") == Parakeet(lang="en")
    assert resolve_asr_plan("gigaam", "en") == GigaAm(lang="en")
    assert resolve_asr_plan("parakeet", "ru") == Parakeet(lang="ru")
    with pytest.raises(RunError, match="неподдерживаемый"):
        resolve_asr_plan("whisper", "auto")

    assert (
        detect_language("And so my fellow Americans ask not what your country can do for you.")
        == "en"
    )
    assert (
        detect_language("Мы сегодня тестировали наш пайплайн транскрибации и диаризации.") == "ru"
    )
    assert (
        detect_language("Мы деплоили сервис в Kubernetes и проверяли latency через Grafana.")
        == "mixed"
    )
    assert (
        detect_language("Das ist ein deutscher Satz mit vielen schönen Wörtern über Straßen.")
        == "auto"
    )
    assert (
        detect_language("Bonjour tout le monde, c'est très bien pour la démonstration.") == "auto"
    )
    assert detect_language("hi") == "auto"


@pytest.mark.parametrize("speakers", ["autp", "0", "-1", "²", "2.5", "", "1" * 5000])
def test_invalid_speakers_fail_before_asr(monkeypatch, speakers):
    monkeypatch.setattr(tr, "_run_asr", lambda *a: pytest.fail("ASR must not run"))
    with pytest.raises(RunError, match="--speakers"):
        run(Path("missing.wav"), out=Path("out"), opts=RunOptions(speakers=speakers))
    with pytest.raises(RunError, match="--speakers"):
        parse_speakers(speakers)


@pytest.mark.parametrize(
    "item",
    [
        (None, 1, "hi"),
        (2, 1, "hi"),
        (float("nan"), 1, "hi"),
        (0, 1, None),
        (0, 1, "   "),
    ],
)
def test_malformed_words_and_diar_raise_run_error(item):
    with pytest.raises(RunError, match="wordTimings"):
        _parse_words([item], "wordTimings")
    with pytest.raises(RunError, match="segments"):
        _parse_diar_full({"segments": [{"startTimeSeconds": None}]})


def test_normalization_orders_words_and_speakers():
    words = _parse_words([(2, 3, "later"), (0, 1, "first")], "words")
    diar, count, _ = _parse_diar_full(
        {
            "segments": [
                {"startTimeSeconds": 2, "endTimeSeconds": 3, "speakerId": "b"},
                {"startTimeSeconds": 0, "endTimeSeconds": 1, "speakerId": "a"},
            ]
        }
    )
    assert [w["text"] for w in words] == ["first", "later"]
    assert count == 2 and [s[2] for s in diar] == ["S1", "S2"]


def test_hf_snapshot_prefers_local_cache(monkeypatch):
    calls = []

    def fake_snapshot(repo_id, local_files_only=False):
        calls.append((repo_id, local_files_only))
        if local_files_only and repo_id == "miss/repo":
            raise FileNotFoundError("not cached")
        return f"/cache/{repo_id}"

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake_snapshot)
    )
    assert _hf_snapshot("hit/repo") == "/cache/hit/repo"
    assert _hf_snapshot("miss/repo") == "/cache/miss/repo"
    assert calls == [("hit/repo", True), ("miss/repo", True), ("miss/repo", False)]


def test_run_fluid_validates_json_and_removes_tempfile(monkeypatch, tmp_path):
    outputs = []

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            outputs.append(Path(cmd[-1]))
            outputs[-1].write_text("[]")
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            return "", ""

    monkeypatch.setattr("subprocess.Popen", FakeProc)
    with pytest.raises(RunError, match="JSON-объект"):
        tr._run_fluid(["engine", "transcribe", str(tmp_path / "in.wav")], "--output-json")
    assert outputs and not outputs[0].exists()


@pytest.mark.parametrize("speakers", ["auto", 2, SpeakerRange(2, 4)])
def test_diarization_failure_keeps_the_transcript(monkeypatch, tmp_path, speakers):
    wav = tmp_path / "in.wav"

    def fake_run_asr(binary, path, target):
        return (({"start": 0.0, "end": 1.0, "text": "hello"},), "en")

    def fake_diar(binary, path, speakers, **kwargs):
        raise RunError("FluidAudio: CoreML boom")

    monkeypatch.setattr(tr, "_run_asr", fake_run_asr)
    monkeypatch.setattr(tr, "run_diarization", fake_diar)

    words, target, diar, lang, _ = _transcribe(
        wav, binary=Path("engine"), plan=Parakeet(), speakers=speakers
    )
    assert words and target.kind == "parakeet" and lang == "en"
    assert isinstance(diar, DiarFailed) and "CoreML boom" in diar.error


def _fake_gigaam(monkeypatch, tmp_path, first_pass):
    """GigaAM stand-in: `first_pass` for the whole file, then one Russian word per retried clip."""
    wav = tmp_path / "call.wav"
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 16000 * 20)
    retried = []

    def transcribe_file(path, **kwargs):
        if kwargs["language"] == "ru-en":
            return [
                {
                    "start": start,
                    "end": end,
                    "text": text,
                    "words": [{"start": start, "end": end, "text": w} for w in text.split()],
                }
                for start, end, text in first_pass
            ]
        with wave.open(path, "rb") as wf:
            retried.append(wf.getnframes() / wf.getframerate())
        return [{"text": "Ага.", "words": [{"start": 0.25, "end": 0.5, "text": "Ага."}]}]

    monkeypatch.setattr(tr, "_load_gigaam", lambda: (None, None, None))
    monkeypatch.setattr(tr, "_ru_language_hint", lambda model, mx: "ru-en")
    monkeypatch.setitem(
        sys.modules, "gigaam_mlx", types.SimpleNamespace(transcribe_file=transcribe_file)
    )
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", types.SimpleNamespace(clear_cache=lambda: None))
    return wav, retried


def test_short_english_insert_in_russian_speech_is_recognized_again(monkeypatch, tmp_path):
    russian = (
        "Давай откроем GitHub и посмотрим последние изменения, а потом обсудим сроки и бюджет, "
        "чтобы завтра спокойно начать работу"
    )
    first_pass = [(0.0, 5.0, russian), (6.0, 7.0, "Mm-hmm."), (8.0, 11.0, "Ship it")]
    wav, retried = _fake_gigaam(monkeypatch, tmp_path, first_pass)
    words = tr._run_gigaam(wav, "ru")
    assert " ".join(w["text"] for w in words) == f"{russian} Ага. Ship it"
    assert retried == [1.0]
    assert next(w for w in words if w["text"] == "Ага.")["start"] == 6.25


def test_english_replies_in_a_bilingual_call_are_kept(monkeypatch, tmp_path):
    first_pass = [
        (0.0, 5.0, "Давай посмотрим отчёт вместе"),
        (6.0, 7.0, "Yeah."),
        (8.0, 14.0, "I have shared the report with the whole team already"),
    ]
    wav, retried = _fake_gigaam(monkeypatch, tmp_path, first_pass)
    assert "Yeah." in [w["text"] for w in tr._run_gigaam(wav, "ru")]
    assert retried == []


def test_ru_language_hint_skips_double_mix_for_preblended_weights():
    mx = pytest.importorskip("mlx.core")

    def hint(rows):
        embedding = types.SimpleNamespace(weight=mx.array(rows))
        return tr._ru_language_hint(types.SimpleNamespace(language_embedding=embedding), mx)

    assert hint([[0.5, 0.5], [0.5, 0.5], [0.0, 1.0]]) == "ru"
    assert hint([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]) == "ru-en"


def test_conv1_sees_silence_instead_of_the_upstream_zero_pad():
    mx, nn = pytest.importorskip("mlx.core"), pytest.importorskip("mlx.nn")
    conv = nn.Conv2d(1, 4, kernel_size=3)
    mel = mx.random.normal((2, 5, 6, 1))
    pad = [(0, 0), (2, 0), (1, 1), (0, 0)]
    expected = conv(mx.pad(mel, pad, constant_values=tr.LOG_MEL_FLOOR))
    for _ in range(2):  # patching twice must not stack
        tr._pad_conv1_with_silence(conv, mx, nn)
        assert mx.array_equal(conv(mx.pad(mel, pad)), expected)
    assert type(conv).__mro__[1] is nn.Conv2d


def test_missing_model_files_are_restored_without_touching_the_others(monkeypatch, tmp_path):
    src, target = tmp_path / "hub", tmp_path / "cache" / "multilingual_v2"
    src.mkdir()
    for name in ("tokenizer.model", "config.json"):
        (src / name).write_text("stock")
    built = []

    def fake_build(src, dest, mx, nn):
        built.append(dest.name)
        dest.write_text("stock")

    monkeypatch.setattr(tr, "_hf_snapshot", lambda repo_id: str(src))
    monkeypatch.setattr(tr, "_build_gigaam_weights", fake_build)
    mx = types.SimpleNamespace(clear_cache=lambda: None)

    def files():
        return {f.name: f.read_text() for f in target.iterdir()}

    tr._ensure_gigaam_files(target, mx, None)
    assert files() == dict.fromkeys(tr.GIGAAM_FILES, "stock")
    assert built == [tr.GIGAAM_INT8_WEIGHTS]

    # Only the tokenizer is gone: fine-tuned weights stay and nothing is rebuilt.
    (target / tr.GIGAAM_INT8_WEIGHTS).write_text("personal")
    (target / "tokenizer.model").unlink()
    tr._ensure_gigaam_files(target, mx, None)
    assert files()[tr.GIGAAM_INT8_WEIGHTS] == "personal" and len(built) == 1
    assert files()["tokenizer.model"] == "stock"

    # The weights are gone or cut short: the neighbours survive the rebuild.
    (target / "weights_int8.safetensors").write_text("old personal")
    (target / tr.GIGAAM_INT8_WEIGHTS).write_text("")
    tr._ensure_gigaam_files(target, mx, None)
    assert files()["weights_int8.safetensors"] == "old personal" and len(built) == 2

    monkeypatch.setattr(tr, "_hf_snapshot", lambda repo_id: pytest.fail("nothing is missing"))
    tr._ensure_gigaam_files(target, mx, None)
    assert [p.name for p in target.parent.iterdir()] == ["multilingual_v2"]


def test_auto_probe_routes_en_and_ru_to_gigaam_with_ane(monkeypatch, tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"wav")

    diar_en = []
    monkeypatch.setattr(tr, "_probe_language", lambda p: "en")
    monkeypatch.setattr(
        tr, "_run_gigaam", lambda p, lang: ({"start": 0.0, "end": 1.0, "text": "hello"},)
    )
    monkeypatch.setattr(
        tr,
        "run_diarization",
        lambda b, p, s, **kw: (
            diar_en.append(kw)
            or {"segments": [{"startTimeSeconds": 0, "endTimeSeconds": 1, "speakerId": "a"}]}
        ),
    )
    _, target_en, diar_res_en, lang_en, _ = _transcribe(
        wav, binary=Path("engine"), plan=AutoProbe(), speakers="auto"
    )
    assert target_en == GigaAm(lang="en") and lang_en == "en"
    assert isinstance(diar_res_en, DiarOk) and diar_en[0]["compute_units"] == "ane"

    diar_ru = []
    monkeypatch.setattr(tr, "_probe_language", lambda p: "ru")
    monkeypatch.setattr(
        tr,
        "_run_gigaam",
        lambda p, lang: ({"start": 0.0, "end": 0.5, "text": "Привет"},),
    )
    monkeypatch.setattr(
        tr,
        "run_diarization",
        lambda b, p, s, **kw: (
            diar_ru.append(kw)
            or {"segments": [{"startTimeSeconds": 0, "endTimeSeconds": 1, "speakerId": "a"}]}
        ),
    )
    words_ru, target_ru, _, _, _ = _transcribe(
        wav, binary=Path("engine"), plan=AutoProbe(), speakers="auto"
    )
    assert target_ru == GigaAm(lang="ru") and [w["text"] for w in words_ru] == ["Привет"]
    assert diar_ru[0]["compute_units"] == "ane" and diar_ru[0]["cancel"] is not None


def test_naming_format_and_youtube(monkeypatch, tmp_path):
    assert safe_folder_name("Ты товар соцсети") == "Ты товар соцсети"
    assert safe_folder_name("A/B: C") == "A - B - C"
    assert safe_folder_name("///", "youtube") == "youtube"
    assert format_duration(754) == "12:34" and format_duration(3661) == "1:01:01"
    assert normalize_formats("srt,vtt,srt") == ("srt", "vtt")
    with pytest.raises(RunError):
        normalize_formats("ass")

    monkeypatch.setattr("transcribe.run.shutil.which", lambda tool: "/usr/bin/yt-dlp")
    cmds = []
    monkeypatch.setattr(
        tr,
        "_run_cmd",
        lambda cmd, label: (
            cmds.append(cmd)
            or ((tmp_path / "yt_audio.webm").write_bytes(b"audio") and "A real title\n")
        ),
    )
    path, title = _fetch_youtube_audio("https://youtu.be/id?list=PL1", tmp_path)
    assert path.name == "yt_audio.webm" and title == "A real title"
    assert "--no-playlist" in cmds[0]
    with pytest.raises(RunError, match="плейлисты"):
        tr.parse_source("https://www.youtube.com/playlist?list=PL1")


def test_youtube_audio_is_downloaded_once(monkeypatch, tmp_path):
    downloads = []

    def fake_run_cmd(cmd, label, cancel=None):
        if cmd[0] == "yt-dlp":
            downloads.append(cmd)
            (tmp_path / "yt_audio.webm").write_bytes(b"audio")
            return "A real title\n"
        with wave.open(cmd[-1], "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\0\0" * 16000)
        return ""

    monkeypatch.setattr("transcribe.run.shutil.which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(tr, "_run_cmd", fake_run_cmd)
    source = tr.YouTubeUrl(url="https://youtu.be/id")
    media = tr._prepare_media(source, tmp_path, channels="auto", denoise=False)
    assert len(downloads) == 1
    assert media.title == "A real title" and media.duration == 1.0


@pytest.mark.parametrize("plan", [AutoProbe(), GigaAm(lang="ru")])
def test_gigaam_load_failure_is_a_run_error(monkeypatch, tmp_path, plan):
    def broken():
        raise ValueError("Metal OOM")

    monkeypatch.setattr(tr, "_load_gigaam", broken)
    with pytest.raises(RunError, match="Metal OOM"):
        _transcribe(tmp_path / "a.wav", binary=Path("engine"), plan=plan, speakers="off")


def test_frontmatter_source_is_quoted(tmp_path):
    source = tmp_path / 'Созвон: "итоги" #1.mp4'
    asr = (({"start": 0.0, "end": 1.0, "text": "да"},), GigaAm(lang="ru"), DiarSkipped(), "ru", 0.1)
    artifacts, _, _ = _build_artifacts(
        tr.LocalFile(path=source), tmp_path, 1.0, asr, opts=RunOptions(), timing=(0.0, 0.0)
    )
    line = artifacts["transcript.md"].splitlines()[1]
    assert json.loads(line.removeprefix("source: ")) == source.name


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_stereo_call_with_long_opening_monologue_is_split(tmp_path):
    rate, tone = 8000, 6000
    left, right = [], []
    for i in range(rate * 120):
        sample = tone if (i // 8) % 2 == 0 else -tone
        on_left = i < rate * 45 or (i // (rate * 5)) % 2 == 0
        left.append(sample if on_left else 0)
        right.append(0 if on_left else sample)
    call = tmp_path / "call.wav"
    _write_stereo_wav(call, left, right, rate)
    assert tr._should_split(call, "auto", tmp_path, False) is True


@pytest.mark.parametrize("artifact", tr.ARTIFACT_NAMES)
def test_explicit_out_rejects_existing_artifact(monkeypatch, tmp_path, artifact):
    source = tmp_path / "call.m4a"
    source.write_bytes(b"audio")
    out = tmp_path / "out"
    out.mkdir()
    (out / artifact).write_text("old")
    (tmp_path / "engine").write_text("x")
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/" + tool)
    with pytest.raises(RunError, match="output already exists; use --overwrite"):
        run(source, out=out)
    assert (out / artifact).read_text() == "old"


def test_run_overwrite_stages_and_diar_fallback(monkeypatch, tmp_path):
    source = tmp_path / "call.m4a"
    source.write_bytes(b"audio")
    out = tmp_path / "out"
    out.mkdir()
    (out / "transcript.md").write_text("old")
    (tmp_path / "engine").write_text("x")
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(tr, "_prepare_audio", lambda src, wd: (wd / "a.wav", "call", 0.0, 1.0))

    stages = []

    def fake_transcribe(wav, *, binary, plan, speakers="auto", on_stage=None):
        if on_stage:
            on_stage("asr")
            if speakers != "off":
                on_stage("diar")
        diar = (
            DiarSkipped() if speakers == "off" else DiarFailed(error="CoreML boom", elapsed_s=0.2)
        )
        return (
            ({"start": 0.0, "end": 1.0, "text": "hello"},),
            Parakeet(lang="en"),
            diar,
            "en",
            1.0,
        )

    monkeypatch.setattr(tr, "_transcribe", fake_transcribe)
    res = run(
        source,
        out=out,
        opts=RunOptions(speakers="off", overwrite=True),
        on_stage=stages.append,
    )
    assert res.transcript_md.read_text() != "old" and stages == ["preparing", "asr", "writing"]

    res2 = run(source, out=tmp_path / "out2", opts=RunOptions(speakers="auto"))
    manifest = json.loads(res2.manifest.read_text())
    assert manifest["diarization"] == {
        "requested": True,
        "status": "failed",
        "fallback": "single-speaker",
        "error": "CoreML boom",
    }


def test_publication_preserves_unrelated_cwd_fifo_and_readonly_parent(monkeypatch, tmp_path):
    parent = tmp_path / "ro-parent"
    out = parent / "out"
    out.mkdir(parents=True)
    for name in ("transcript.md", "manifest.json", "transcript.srt"):
        (out / name).write_text("old")
    (out / "notes").mkdir()
    (out / "notes/transcript.md").write_text("unrelated")
    fifo = out / "pipe"
    os.mkfifo(fifo)
    src = tmp_path / "orig.txt"
    src.write_text("original")
    (out / "link").symlink_to(src)
    dir_ino, fifo_ino = out.stat().st_ino, fifo.stat().st_ino
    monkeypatch.chdir(out)
    parent.chmod(0o555)
    try:
        _publish_artifacts(out, {"transcript.md": "new", "manifest.json": "{}"}, overwrite=True)
        assert (out / "transcript.md").read_text() == "new"
        assert not (out / "transcript.srt").exists()
        assert (out / "notes/transcript.md").read_text() == "unrelated"
        assert (out / "link").is_symlink() and src.read_text() == "original"
        assert Path.cwd() == out and out.stat().st_ino == dir_ino
        assert fifo.stat().st_ino == fifo_ino
        assert not list(out.glob(".transcribe-*"))
    finally:
        parent.chmod(0o755)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/youtube.com",
        "https://youtube.com.example.org/watch",
        "ftp://youtu.be/id",
    ],
)
def test_rejects_non_youtube_and_source_overwrite(monkeypatch, tmp_path, url):
    (tmp_path / "engine").touch()
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/synthetic/tool")
    with pytest.raises(RunError, match="YouTube"):
        run(url, out=tmp_path / "out")

    src = tmp_path / "transcript.md"
    src.write_bytes(b"synthetic media")
    with pytest.raises(RunError, match="overwrite the source"):
        run(src, out=tmp_path, opts=RunOptions(overwrite=True))
    assert src.read_bytes() == b"synthetic media"


def test_speaker_window_matches_full_scan(monkeypatch):
    rnd = Random(7)
    diar = sorted(
        [(rnd.uniform(0, 500), rnd.uniform(1, 30), f"S{i % 3}", rnd.random()) for i in range(300)]
    )
    diar = [(s, s + d, spk, q) for s, d, spk, q in diar]
    words = [
        {"start": s, "end": s + rnd.uniform(0.05, 3), "text": "word"}
        for s in sorted(rnd.uniform(0, 550) for _ in range(700))
    ]
    checked = 0

    def check(st, en, cands, gap):
        nonlocal checked
        checked += len(cands)
        res = assign_speaker(st, en, cands, gap)
        assert res == assign_speaker(st, en, diar, gap)
        return res

    monkeypatch.setattr(tr, "assign_speaker", check)
    merge_words_to_turns(words, diar)
    assert checked < len(words) * len(diar) / 5


def test_subtitles_and_jitter_smoothing():
    sub_words = [{"start": i * 0.4, "end": i * 0.4 + 0.3, "text": "слово"} for i in range(150)]
    cues = merge_words_to_turns(sub_words, [(0, 60, "S1", 1.0)], max_chars=80, max_duration=6.0)
    assert all(len(c["text"]) <= 80 and c["end"] - c["start"] <= 6 for c in cues)
    srt, vtt = (_render_subtitles(cues, True, fmt) for fmt in ("srt", "vtt"))
    assert srt.startswith("1\n00:00:00,000 --> ") and "S1: слово" in srt
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> ")

    long_word = [{"start": 10.0, "end": 18.5, "text": "w" * 95}]
    assert merge_words_to_turns(
        long_word, [(10.0, 18.5, "S1", 1.0)], max_chars=80, max_duration=6.0
    ) == [{"speaker": "S1", "start": 10.0, "end": 18.5, "text": "w" * 95}]

    jitter_words = [
        {"start": 0.0, "end": 0.3, "text": "Мы"},
        {"start": 0.35, "end": 0.65, "text": "сегодня"},
        {"start": 0.70, "end": 0.90, "text": "тут"},
        {"start": 0.95, "end": 1.40, "text": "говорили."},
        {"start": 1.90, "end": 2.20, "text": "Да,"},
        {"start": 2.25, "end": 2.60, "text": "конечно"},
        {"start": 2.65, "end": 3.10, "text": "верно."},
    ]
    jitter_diar = [
        (0.0, 0.68, "S1", 1.0),
        (0.68, 0.92, "S2", 1.0),
        (0.92, 1.50, "S1", 1.0),
        (1.85, 3.20, "S2", 1.0),
    ]
    turns = merge_words_to_turns(jitter_words, jitter_diar)
    assert [t["speaker"] for t in turns] == ["S1", "S2"]


def test_default_out_root_and_wav_ffmpeg_skip(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TRANSCRIBE_OUT_ROOT", raising=False)
    assert default_out_root() == tmp_path / "Downloads/transcripts"
    cfg = tmp_path / ".config/transcribe/out_root"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("~/Custom/Transcripts\n")
    assert default_out_root() == tmp_path / "Custom/Transcripts"
    monkeypatch.setenv("TRANSCRIBE_OUT_ROOT", "~/EnvRoot")
    assert default_out_root() == tmp_path / "EnvRoot"

    src = tmp_path / "ready.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 16000)
    (tmp_path / "engine").write_text("x")
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/" + tool)
    monkeypatch.setattr(tr, "_run_cmd", lambda *a, **k: pytest.fail("ffmpeg must be skipped"))
    seen_wavs = []

    def fake_tr(wav, *, binary, plan, speakers="auto", on_stage=None):
        seen_wavs.append(wav)
        return (
            ({"start": 0.0, "end": 1.0, "text": "тест"},),
            GigaAm(lang="ru"),
            DiarSkipped(),
            "ru",
            0.5,
        )

    monkeypatch.setattr(tr, "_transcribe", fake_tr)
    res = run(src, out=tmp_path / "out", opts=RunOptions(speakers="off"))
    assert seen_wavs == [src]
    assert json.loads(res.manifest.read_text())["timings_s"]["prep_s"] == 0.0


def test_speaker_range_parsing_and_diarization_flags(monkeypatch, tmp_path):
    assert parse_speakers("2-4") == SpeakerRange(2, 4)
    assert parse_speakers("3-3") == 3
    assert parse_speakers("2+") == SpeakerRange(2, None)
    for bad in ("0-3", "5-2", "-4", "0+", "2-"):
        with pytest.raises(RunError, match="--speakers"):
            parse_speakers(bad)

    seen_cmds = []
    monkeypatch.setattr(
        tr, "_run_fluid", lambda cmd, flag, cancel=None: seen_cmds.append(cmd) or {}
    )
    wav = tmp_path / "a.wav"
    run_diarization(Path("/bin/fluid"), wav, SpeakerRange(2, 4), compute_units="ane")
    run_diarization(Path("/bin/fluid"), wav, SpeakerRange(2, None))
    assert seen_cmds[0][-4:] == ["--min-speakers", "2", "--max-speakers", "4"]
    assert "--compute-units" in seen_cmds[0]
    assert seen_cmds[1][-2:] == ["--min-speakers", "2"]


def test_multilingual_routing_and_speech_aware_probe_offsets(tmp_path):
    assert resolve_asr_plan("auto", "DE") == GigaAm(lang="de")
    assert resolve_asr_plan("auto", "kk") == GigaAm(lang="kk")
    assert resolve_asr_plan("auto", "cs") == Parakeet(lang="cs")

    wav = tmp_path / "long.wav"
    rate, dur = 16000, 60
    samples = array("h", [0] * (rate * dur))
    for burst_sec in (12, 30, 48):
        start = burst_sec * rate
        for i in range(rate):
            samples[start + i] = 8000 if i % 2 == 0 else -8000
    with wave.open(str(wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.tobytes())

    offsets = _select_probe_offsets(wav, win_sec=8)
    assert len(offsets) == 3
    secs = [pos / rate for pos in offsets]
    assert all(abs(sec - (burst - 4)) <= 3.5 for sec, burst in zip(secs, (12, 30, 48), strict=True))


def test_crosstalk_overlap_markers_in_turns_and_artifacts(tmp_path):
    words = [
        {"start": 0.0, "end": 0.5, "text": "Привет,"},
        {"start": 0.6, "end": 1.2, "text": "как"},
        {"start": 1.3, "end": 2.0, "text": "дела?"},
        {"start": 2.5, "end": 3.0, "text": "Отлично!"},
    ]
    diar = [
        (0.0, 2.1, "S1", 1.0),
        (1.0, 1.8, "S2", 1.0),
        (2.4, 3.1, "S2", 1.0),
    ]
    turns = merge_words_to_turns(words, diar)
    assert turns[0]["speaker"] == "S1"
    assert turns[0]["overlap"] == ["S2"]
    assert "overlap" not in turns[1]

    artifacts, n_spk, _ = _build_artifacts(
        tr.LocalFile(path=tmp_path / "call.wav"),
        tmp_path / "out",
        3.1,
        (tuple(words), GigaAm(lang="ru"), DiarOk(segments=tuple(diar), speakers=2), "ru", 0.4),
        opts=RunOptions(),
        timing=(0.0, 0.0),
    )
    assert n_spk == 2
    assert "**[00:00 · S1 (+S2)]** Привет, как дела?" in artifacts["transcript.md"]
    assert json.loads(artifacts["transcript.json"])["turns"][0]["overlap"] == ["S2"]


def test_vocab_and_voiceprint_integration(monkeypatch, tmp_path):
    voices_path = tmp_path / "voices.json"
    vocab_path = tmp_path / "vocab.txt"
    vocab_path.write_text("GBrain = джи брейн\nFluidAudio\n", encoding="utf-8")
    src = tmp_path / "call.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 16000)
    (tmp_path / "engine").write_text("x")
    monkeypatch.setenv("TRANSCRIBE_VOICES", str(voices_path))
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/" + tool)

    from transcribe.voices import upsert_voice

    upsert_voice(voices_path, "Серёжа", [1.0, 0.0, 0.0, 0.0])

    def fake_fluid(cmd, flag, cancel=None):
        if cmd[1] == "transcribe":
            return {
                "language": "en",
                "wordTimings": [
                    {"startTime": 0.0, "endTime": 0.2, "word": "джи"},
                    {"startTime": 0.2, "endTime": 0.4, "word": "брейн"},
                    {"startTime": 0.5, "endTime": 0.9, "word": "fluidaudio."},
                ],
            }
        return {
            "segments": [
                {
                    "startTimeSeconds": 0.0,
                    "endTimeSeconds": 0.9,
                    "speakerId": "spk0",
                    "qualityScore": 1.0,
                    "embedding": [0.99, 0.05, 0.0, 0.0],
                }
            ]
        }

    monkeypatch.setattr(tr, "_run_fluid", fake_fluid)
    res = run(
        src,
        out=tmp_path / "out",
        opts=RunOptions(asr_engine="parakeet", lang="en", vocab=vocab_path),
    )
    manifest = json.loads(res.manifest.read_text(encoding="utf-8"))
    assert manifest["vocab_terms"] == 2
    assert "Серёжа" in manifest["speaker_embeddings"]
    tx = json.loads(res.transcript_json.read_text(encoding="utf-8"))
    assert [w["text"] for w in tx["words"]] == ["GBrain", "FluidAudio."]

    out_dir = tmp_path / "out"
    lbl, samples = tr.enroll_voice("Коллега", out_dir, store_path=voices_path)
    assert lbl == "Серёжа" and samples == 1

    res_no_voice = run(
        src,
        out=tmp_path / "out_nv",
        opts=RunOptions(asr_engine="parakeet", lang="en", no_vocab=True, voices=False),
    )
    raw = json.loads(res_no_voice.transcript_json.read_text(encoding="utf-8"))
    assert [w["text"] for w in raw["words"]] == ["джи", "брейн", "fluidaudio."]
    manifest_nv = json.loads(res_no_voice.manifest.read_text(encoding="utf-8"))
    assert "S1" in manifest_nv["speaker_embeddings"]
    assert "vocab_terms" not in manifest_nv


def _write_stereo_wav(path: Path, left: list[int], right: list[int], rate: int = 16000) -> None:
    interleaved = array("h", [s for pair in zip(left, right, strict=True) for s in pair])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(interleaved.tobytes())


def test_independent_stereo_detection_and_split_errors(tmp_path):
    rate = 16000
    tone = [6000 if (i // 8) % 2 == 0 else -6000 for i in range(rate * 4)]
    dual_mono = tmp_path / "dual_mono.wav"
    _write_stereo_wav(dual_mono, tone, tone, rate)
    assert tr._is_independent_stereo(dual_mono) is False

    right_soft = [int(x * 0.8) for x in tone]
    correlated = tmp_path / "corr.wav"
    _write_stereo_wav(correlated, tone, right_soft, rate)
    assert tr._is_independent_stereo(correlated) is False

    half = rate * 2
    ind_l = tone[:half] + [0] * half
    ind_r = [0] * half + tone[:half]
    indep = tmp_path / "indep.wav"
    _write_stereo_wav(indep, ind_l, ind_r, rate)
    assert tr._is_independent_stereo(indep) is True

    mono = tmp_path / "mono.wav"
    with wave.open(str(mono), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\0\0" * rate)
    with pytest.raises(RunError, match="2-канальное стерео"):
        tr._should_split(mono, "split", tmp_path, False)


def test_channels_split_and_denoise(monkeypatch, tmp_path):
    src = tmp_path / "ready.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * 16000)
    (tmp_path / "engine").write_text("x")
    monkeypatch.setattr(tr, "FLUID", tmp_path / "engine")
    monkeypatch.setattr("shutil.which", lambda tool: "/usr/bin/" + tool)

    ff_cmds = []

    def fake_run_cmd(cmd, label, cancel=None):
        ff_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(src.read_bytes())
        return ""

    monkeypatch.setattr(tr, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(
        tr,
        "_transcribe",
        lambda wav, **kw: (
            ({"start": 0.0, "end": 1.0, "text": "чистый звук"},),
            GigaAm(lang="ru"),
            DiarSkipped(),
            "ru",
            0.2,
        ),
    )
    res_dn = run(src, out=tmp_path / "dn", opts=RunOptions(speakers="off", denoise=True))
    assert any(tr.DENOISE_FILTER in c for c in ff_cmds)
    assert json.loads(res_dn.manifest.read_text())["denoise"] is True

    left = tmp_path / "l.wav"
    right = tmp_path / "r.wav"
    left.write_bytes(b"l")
    right.write_bytes(b"r")
    monkeypatch.setattr(
        tr,
        "_prepare_media",
        lambda s, wd, channels="auto", denoise=False: tr.PreparedAudio(
            left, right, "call", 0.1, 3.0
        ),
    )
    monkeypatch.setattr(tr, "_resolve_target", lambda wav, plan: GigaAm(lang="ru"))
    monkeypatch.setattr(
        tr,
        "_run_asr",
        lambda binary, wav, target: (
            (
                (
                    {"start": 0.0, "end": 0.8, "text": "Левый"},
                    {"start": 1.0, "end": 1.5, "text": "говорит"},
                    {"start": 1.8, "end": 2.4, "text": "дальше."},
                )
                if wav == left
                else (
                    {"start": 0.9, "end": 1.3, "text": "Правый"},
                    {"start": 1.4, "end": 2.8, "text": "перебил."},
                )
            ),
            None,
        ),
    )
    res_split = run(src, out=tmp_path / "split", opts=RunOptions(speakers="off", channels="auto"))
    md = res_split.transcript_md.read_text(encoding="utf-8")
    tx = json.loads(res_split.transcript_json.read_text(encoding="utf-8"))
    man = json.loads(res_split.manifest.read_text(encoding="utf-8"))
    assert man["channels"] == "split" and man["speakers"] == 2
    assert "**[00:00 · CH1 (+CH2)]** Левый говорит дальше." in md
    assert "**[00:01 · CH2 (+CH1)]** Правый перебил." in md
    assert tx["turns"][0]["overlap"] == ["CH2"]
    assert tx["turns"][1]["overlap"] == ["CH1"]
    assert man["diarization"]["status"] == "success"

    def broken_diar(*args, **kwargs):
        raise RunError("CoreML boom")

    monkeypatch.setattr(tr, "run_diarization", broken_diar)
    res_failed = run(src, out=tmp_path / "failed", opts=RunOptions(speakers="auto"))
    diar = json.loads(res_failed.manifest.read_text(encoding="utf-8"))["diarization"]
    assert diar["status"] == "failed" and diar["fallback"] == "channels"
    assert "CoreML boom" in diar["error"] and res_failed.diar_error == diar["error"]
    assert "· CH2 (+CH1)]** Правый перебил." in res_failed.transcript_md.read_text(encoding="utf-8")


def _finished_transcript(out_dir: Path) -> None:
    words = tuple(
        {"start": s, "end": s + 0.9, "text": x}
        for s, x in ((0.0, "S1: привет"), (1.0, "S2"), (5.0, "ответ"))
    )
    diar = tr.DiarOk(
        segments=((0.0, 2.0, "S1", 1.0), (1.4, 2.0, "S2", 0.5), (5.0, 6.0, "S2", 1.0)),
        speakers=2,
        embeddings=(("S1", (1.0, 0.0)), ("S2", (0.0, 1.0))),
    )
    source = tr.LocalFile(path=out_dir / "call.wav")
    asr = (words, tr.GigaAm("gigaam", "ru"), diar, "ru", 0.1)
    opts = tr.RunOptions(formats="srt,vtt")
    artifacts, _, _ = tr._build_artifacts(source, out_dir, 6.0, asr, opts=opts, timing=(0.0, 0.0))
    tr._publish_artifacts(out_dir, artifacts, overwrite=False)


def test_enrolling_from_transcript_names_the_speaker_in_it(tmp_path):
    out, store = tmp_path / "call", tmp_path / "voices.json"
    _finished_transcript(out)
    md = (out / "transcript.md").read_text()
    assert "· S1 (+S2)]** S1: привет S2" in md

    assert tr.enroll_voice("Аня", out, "S2", store_path=store) == ("S2", 1)
    assert tr.enroll_voice(" Серёжа ", out, "S1", store_path=store) == ("S1", 1)

    md = (out / "transcript.md").read_text()
    assert "· Серёжа (+Аня)]** S1: привет S2" in md
    assert "· Аня]** ответ" in md
    turns = json.loads((out / "transcript.json").read_text())["turns"]
    assert [t["speaker"] for t in turns] == ["Серёжа", "Аня"]
    assert turns[0]["overlap"] == ["Аня"]
    for name in ("transcript.srt", "transcript.vtt"):
        cues = (out / name).read_text()
        assert "\nСерёжа: S1: привет S2" in cues
        assert "\nАня: ответ" in cues
    assert set(json.loads((out / "manifest.json").read_text())["speaker_embeddings"]) == {
        "Серёжа",
        "Аня",
    }


def test_enrolling_a_name_already_in_transcript_changes_nothing(tmp_path):
    out, store = tmp_path / "call", tmp_path / "voices.json"
    _finished_transcript(out)
    tr.enroll_voice("Аня", out, "S2", store_path=store)
    before = store.read_text(), (out / "transcript.md").read_text()
    with pytest.raises(RunError, match="уже есть спикер Аня"):
        tr.enroll_voice("Аня", out, "S1", store_path=store)
    assert (store.read_text(), (out / "transcript.md").read_text()) == before


def test_scan_names_known_voices_and_saved_scan_can_be_enrolled(monkeypatch, tmp_path):
    from transcribe.voices import upsert_voice

    store, audio, saved = (tmp_path / n for n in ("voices.json", "call.wav", "scan.json"))
    audio.write_bytes(b"audio")
    upsert_voice(store, "Серёжа", [1.0, 0.0])
    segs = ((0.0, 30.0, "S1", 1.0), (30.0, 70.0, "S2", 1.0), (70.0, 80.0, "S1", 1.0))
    monkeypatch.setattr(
        tr, "_diarize_media", lambda *_: (segs, {"S1": (1.0, 0.0), "S2": (0.0, 1.0)})
    )
    first = tr.scan_voices(audio, store_path=store)
    assert first["speakers"] == {
        "S1": {"name": "Серёжа", "seconds": 40.0},
        "S2": {"name": None, "seconds": 40.0},
    }
    assert first["segments"] == [[0.0, 30.0, "S1"], [30.0, 70.0, "S2"], [70.0, 80.0, "S1"]]
    saved.write_text(json.dumps(first))
    tr.enroll_voice("Аня", saved, "S2", store_path=store)
    audio.unlink()
    again = tr.scan_voices(saved, store_path=store)
    assert again["speakers"]["S2"] == {"name": "Аня", "seconds": 40.0}
    assert again["known_voices"] == ["Аня", "Серёжа"]


def test_scan_of_silence_has_no_speakers(monkeypatch, tmp_path):
    audio = tmp_path / "quiet.wav"
    audio.write_bytes(b"audio")

    def silent(*_):
        raise RunError("noSpeechDetected")

    monkeypatch.setattr(tr, "_diarize_media", silent)
    assert tr.scan_voices(audio, store_path=tmp_path / "v.json")["speakers"] == {}
