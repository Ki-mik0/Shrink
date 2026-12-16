"""``--keep``: functions that stay whole at the skeleton level.

A model asked to change a function it only sees as ``...`` has to guess its
code (see :mod:`shrink.restore`). Naming the functions the task changes keeps
exactly those bodies in the context and lets the rest stay skeletons.
"""

from __future__ import annotations

from dataclasses import replace

from shrink.compressors.auto import choose_mode
from shrink.compressors.base import Compressor, Step, Traceable
from shrink.compressors.python_code import functions
from shrink.document import Document


def _function_names(doc: Document) -> set[str]:
    if choose_mode(doc) != "code":
        return set()
    try:
        return {name for name, _ in functions(doc.text)}
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return set()


class KeepCompressor:
    """Another compressor, with ``names`` added to every document's ``keep``.

    ``missing`` loses every name found in a Python document, so that what is left
    after the run can be reported (a typo, a method without its class)."""

    def __init__(
        self, inner: Compressor, names: frozenset[str], missing: set[str] | None = None
    ) -> None:
        self.inner = inner
        self.names = names
        self.missing = set(names) if missing is None else missing
        self.name = inner.name
        self.summary = inner.summary
        self.help = inner.help

    def _marked(self, doc: Document) -> Document:
        if self.missing:
            self.missing -= _function_names(doc)
        return replace(doc, keep=doc.keep | self.names)

    def compress(self, doc: Document, level: int) -> Document:
        return self.inner.compress(self._marked(doc), level)

    def trace(self, doc: Document, level: int) -> list[Step]:
        if isinstance(self.inner, Traceable):
            return self.inner.trace(self._marked(doc), level)
        return [Step(self.name, self.compress(doc, level))]


class SkeletonWatch:
    """Another compressor that notes whether it turned Python bodies into ``...``,
    so the CLI can warn when an unprotected answer may invent them."""

    def __init__(self, inner: Compressor) -> None:
        self.inner = inner
        self.hidden = False
        self.name = inner.name
        self.summary = inner.summary
        self.help = inner.help

    def _note(self, doc: Document, out: Document, level: int) -> Document:
        if not self.hidden and level >= 3 and out.text != doc.text and "..." in out.text:
            self.hidden = choose_mode(doc) == "code"
        return out

    def compress(self, doc: Document, level: int) -> Document:
        return self._note(doc, self.inner.compress(doc, level), level)

    def trace(self, doc: Document, level: int) -> list[Step]:
        if isinstance(self.inner, Traceable):
            steps = self.inner.trace(doc, level)
            if steps:
                self._note(doc, steps[-1].after, level)
            return steps
        return [Step(self.name, self.compress(doc, level))]
