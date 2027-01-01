import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict


class RunError(Exception):
    """A failure to show to the user as is."""


class Word(TypedDict):
    start: float
    end: float
    text: str


def config(name: str) -> Path:
    """Vocabulary, voices and the output root live in one folder."""
    return Path(os.environ.get("TRANSCRIBE_CONFIG") or "~/.config/transcribe").expanduser() / name


@contextmanager
def parsing(what: str) -> Generator[None]:
    """Report malformed outside data (JSON, files, engine replies) as a RunError."""
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RunError(f"{what}: {type(exc).__name__}: {exc}") from exc
