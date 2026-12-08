from __future__ import annotations

from typing import TypedDict


class RunError(Exception):
    pass


class WordTiming(TypedDict):
    start: float
    end: float
    text: str
