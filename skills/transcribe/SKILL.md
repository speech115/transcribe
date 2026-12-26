---
name: transcribe
description: "Transcribe local audio/video files and YouTube URLs offline with GigaAM MLX (RU/multilingual) and FluidAudio (Cohere Transcribe 2 Nano for EN, Parakeet for other languages + offline VBx diarization), with SRT/VTT subtitles. Use for requests to transcribe, расшифровать, сделать транскрибацию или субтитры, or find out who said what in a call, interview, podcast, lecture or video. Not for media that already has a finished transcript (process that transcript instead) or for Even Conversate recordings (use conversate-sync)."
---

# Transcribe

## Before running

Check existing transcripts first: inspect `manifest.json` `source` fields in
the default output root (shown in `transcribe --help`) and reuse a match instead
of transcribing again.

## Run

```bash
transcribe <file-or-youtube-url> --speakers auto > /dev/null
```

For single-speaker lectures, monologues, or solo YouTube talks, skip diarization
with `--speakers off`.

Redirect stdout: the CLI prints the whole transcript there and floods context;
artifact paths and the summary go to stderr.

Invoke the installed `transcribe` directly — never run from a source checkout,
set `PYTHONPATH`, or call `python -m transcribe`. If missing, reinstall with
`uv tool install git+https://github.com/speech115/transcribe.git` and check
health with `transcribe doctor`.

Language, engine, and speaker count are automatic; run `transcribe --help` for
flags (`--speakers 2-4`, `--channels auto|mono|split`, `--vocab PATH`, `--denoise`).
Enroll/manage speaker voiceprints (`~/.config/transcribe/voices.json`) with
`transcribe voice add|list|scan|remove` (`scan` prints who speaks in a recording as JSON). `transcribe voice add NAME <transcript-dir> --speaker S1`
also replaces `S1` with the name in that finished transcript, and later calls get the
name automatically. Enroll a voice only when the user confirms who it is.
Domain aliases live in `~/.config/transcribe/vocab.txt`; an alias ending in `?` (`Codex = кодекс?`)
is applied only when AI words occur within 30 words.
Run long jobs in the background; with multiple sources, exit 1 means at least one
failed — report which ones.

Allow read/write access to these cache/config paths; CoreML/E5RT diarization or
HuggingFace loading can fail inside a restricted sandbox otherwise:

- `~/Library/Application Support/FluidAudio`
- `~/Library/Caches/fluidaudiocli`
- `~/.cache/huggingface`
- `~/.cache/transcribe`
- `~/.config/transcribe`

## Results

Read `manifest.json` before reporting metrics. If `diarization.status` is
`failed`, include `diarization.error` and tell the user the transcript has no speaker
labels, or only per-channel ones (`CH1`, `CH2`) when `diarization.fallback` is `channels`. Read `transcript.md` only for follow-up work with the text.

## Privacy and engines

Keep private media local. Never paste media, API keys, or a full transcript into
chat; summaries and short quotes the user asks for are fine.

Do not silently switch engines. MacWhisper (`~/bin/mw transcribe`) is allowed
only when the user explicitly requests it or approves it as a fallback, and only
after `mw version` and `mw models` succeed.
