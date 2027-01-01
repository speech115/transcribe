from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import NotRequired, TypedDict


class RunError(Exception):
    """A failure to show to the user as is."""


class Word(TypedDict):
    start: float
    end: float
    text: str
    speaker: NotRequired[str]


@contextmanager
def parsing(what: str) -> Generator[None]:
    """Report malformed outside data (JSON, files, engine replies) as a RunError."""
    try:
        yield
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise RunError(f"{what}: {type(exc).__name__}: {exc}") from exc
