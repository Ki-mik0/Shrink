"""The Strategy interface every compression mode implements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from shrink.document import Document

MIN_LEVEL = 1
MAX_LEVEL = 3
DEFAULT_LEVEL = 2

LEVEL_NAMES = {1: "light", 2: "medium", 3: "skeleton"}


class Compressor(Protocol):
    """A compression mode.

    Contract (Liskov): takes a :class:`Document`, returns a :class:`Document`.
    It may raise on input it cannot handle; the pipeline then passes the
    document through unchanged (fail-open). If only a later step failed, it
    raises :class:`PartialResult` instead, and the earlier work is kept.
    """

    name: str
    summary: str
    help: str

    def compress(self, doc: Document, level: int) -> Document: ...


@dataclass(frozen=True)
class Step:
    """The document after one named step of a compressor (for the per-step report)."""

    name: str
    after: Document


class PartialResult(Exception):  # noqa: N818 - it carries a usable result
    """Some steps failed. ``steps`` are those that worked, the last one holding
    the document to use; ``reasons`` say what was left out."""

    def __init__(self, steps: list[Step], reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.steps = steps
        self.reasons = reasons

    @property
    def doc(self) -> Document:
        return self.steps[-1].after


def level_failed(mode: str, level: int, steps: list[Step], error: Exception) -> PartialResult:
    """What a mode raises when ``level`` fails after the levels in ``steps`` worked."""
    reason = (
        f"{mode} mode level {level} failed ({type(error).__name__}: {error}); "
        f"kept the result of level {level - 1}"
    )
    return PartialResult(steps, [reason])


@runtime_checkable
class Traceable(Protocol):
    """A compressor that can show its intermediate results.

    ``trace(doc, level)[-1].after`` must equal ``compress(doc, level)``; the steps
    only explain where the savings came from.
    """

    def trace(self, doc: Document, level: int) -> list[Step]: ...


def check_level(level: int) -> None:
    if not MIN_LEVEL <= level <= MAX_LEVEL:
        raise ValueError(f"level must be between {MIN_LEVEL} and {MAX_LEVEL}, got {level}")
