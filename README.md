# transcribe

Local, offline transcription for macOS 14+ on Apple Silicon. Turn audio/video or a
YouTube URL into a readable transcript with optional speaker diarization.

## Install

```bash
uv tool install git+https://github.com/speech115/transcribe.git
```

Requires `ffmpeg`; install `yt-dlp` for YouTube sources.

Verify the installed executable and print the bundled agent skill with:

```bash
transcribe doctor
transcribe skill
```

## Quick start

```bash
transcribe call.m4a --speakers auto
```

Writes `transcript.md`, `transcript.json`, and `manifest.json` (plus optional
SRT/VTT subtitles). Run `transcribe --help` for flags.

## Privacy

Processing is local after the model cache is present. Media is not uploaded;
network access is used only for the initial model cache and YouTube download.
