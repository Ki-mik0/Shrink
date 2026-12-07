"""Run several compressors one after another, as one compressor."""

from __future__ import annotations

from collections.abc import Sequence

from shrink.compressors.base import Compressor, PartialResult, Step, Traceable
from shrink.document import Document


class ChainCompressor:
    """``a`` then ``b`` then ``c``: each gets the previous one's output.

    A member that fails is left out: the next one gets the last good document,
    and the chain raises :class:`PartialResult` with what worked.

    The chain is a compressor itself, so the pipeline does not know the
    difference (Liskov). It is also traceable: the per-step report shows what
    every member saved.
    """

    def __init__(self, members: Sequence[Compressor]) -> None:
        if not members:
            raise ValueError("a chain needs at least one compressor")
        self._members = tuple(members)
        self.name = "+".join(member.name for member in self._members)
        self.summary = " then ".join(member.name for member in self._members)
        self.help = "\n\n".join(f"[{member.name}]\n{member.help}" for member in self._members)

    def compress(self, doc: Document, level: int) -> Document:
        failures = _Failures()
        for member in self._members:
            try:
                doc = member.compress(doc, level)
                failures.worked = True
            except PartialResult as partial:
                doc = partial.doc
                failures.partly(partial)
            except Exception as exc:
                failures.wholly(member.name, exc)
        failures.report([Step(self.name, doc)])
        return doc

    def trace(self, doc: Document, level: int) -> list[Step]:
        failures = _Failures()
        steps: list[Step] = []
        for member in self._members:
            try:
                if isinstance(member, Traceable):
                    part = member.trace(doc, level)
                else:
                    part = [Step(member.name, member.compress(doc, level))]
                failures.worked = True
            except PartialResult as partial:
                part = partial.steps
                failures.partly(partial)
            except Exception as exc:
                failures.wholly(member.name, exc)
                continue
            steps.extend(part)
            if part:
                doc = part[-1].after
        failures.report(steps)
        return steps


class _Failures:
    """What went wrong while a chain ran."""

    def __init__(self) -> None:
        self.worked = False  # did any member produce something?
        self.reasons: list[str] = []
        self.first: Exception | None = None

    def partly(self, partial: PartialResult) -> None:
        self.worked = True
        self.reasons += partial.reasons

    def wholly(self, name: str, error: Exception) -> None:
        self.first = self.first or error
        self.reasons.append(f"{name} step failed ({type(error).__name__}: {error}); left out")

    def report(self, steps: list[Step]) -> None:
        """Raise what the caller has to know; return if everything worked."""
        if not self.worked and self.first is not None:
            raise self.first  # nothing to keep: the document goes through unchanged
        if self.reasons:
            raise PartialResult(steps, self.reasons)
