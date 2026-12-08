from __future__ import annotations

from typing import TypedDict


class RunError(Exception):
    pass


class _WordOpt(TypedDict, total=False):
    speaker: str


class WordTiming(_WordOpt):
    start: float
    end: float
    text: str
