"""``--edit``: Markdown sections the task does not touch shrink to their heading.

Documentation is what level 3 compresses least: on a repository with a long
README it can be a third of the output, while the task needs a few sections of
it. A section stays whole when its words match the task (BM25, as ``--query``),
when its heading says it holds rules the model has to follow (conventions,
layout, formats, API), or when it is too short to be worth cutting. The rest is
left as its heading and a line saying how much was cut, so the model knows it
exists. ``shrink apply`` never writes such a shortened file back over the real one.

Nothing is cut from a file the task names, from files of instructions
(``CLAUDE.md``, ``CONTRIBUTING.md``, ...), when the task is about documentation,
or when no section matches the task at all (another language, no shared words).
"""

from __future__ import annotations

import re
from typing import NamedTuple

from shrink.compressors.base import MAX_LEVEL, Compressor, Step, Traceable
from shrink.compressors.text import fenced_segments
from shrink.document import Document
from shrink.retrieval.planner import RELEVANT_SHARE, query_relevance

MARKDOWN_EXTENSIONS = (".md", ".markdown", ".mdx")
MIN_CHARS = 2000  # a short document is not worth the risk of cutting something
SHORT_SECTION = 3  # non-blank lines under a heading
MIN_STEM = 3  # shorter file names are looked for with their extension

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)")
_UNDERLINE = re.compile(r"^ {0,3}(=+|-{2,})[ \t]*\r?$")  # "Title" over "=====" or "-----"
_NOT_A_TITLE = re.compile(r"^\s*([-*+>|#]|\d+[.)]\s|$)")
_RULES = re.compile(
    r"convention|rule|guideline|style|layout|structure|architecture|format|schema|contract"
    r"|endpoint|interface|\bapi\b|constraint|requirement|important|standard|policy"
    r"|правил|домовлен|конвенц|структур|архітектур|формат|схем|інтерфейс|вимог|обмежен"
    r"|важлив|стандарт",
    re.I,
)
_RULE_FILES = frozenset(
    {
        "claude.md",
        "agents.md",
        "gemini.md",
        "qwen.md",
        "contributing.md",
        "conventions.md",
        "copilot-instructions.md",
        "styleguide.md",
        "style-guide.md",
        "coding-standards.md",
        "rules.md",
    }
)
_DOCUMENTATION = re.compile(r"\bdocs?\b|\bdocument(ation|ing)?\b|документ", re.I)


class _Section(NamedTuple):
    level: int  # of the heading; 0 for the text before the first one
    title: str
    head: list[str]  # the heading itself
    body: list[str]


def omitted(lines: int) -> str:
    return f"[... {lines} lines omitted by shrink]"


class OutlineCompressor:
    """Another compressor, followed by cutting the Markdown sections ``task``
    does not need."""

    def __init__(self, inner: Compressor, task: str) -> None:
        self.inner = inner
        self.task = task
        self.name = inner.name
        self.summary = inner.summary
        self.help = inner.help

    def compress(self, doc: Document, level: int) -> Document:
        return self._outline(self.inner.compress(doc, level), level)

    def trace(self, doc: Document, level: int) -> list[Step]:
        if isinstance(self.inner, Traceable):
            steps = self.inner.trace(doc, level)
        else:
            steps = [Step(self.name, self.inner.compress(doc, level))]
        before = steps[-1].after if steps else doc
        after = self._outline(before, level)
        return steps if after is before else [*steps, Step("outline", after)]

    def _outline(self, doc: Document, level: int) -> Document:
        if level < MAX_LEVEL or not _cuttable(doc, self.task):
            return doc
        text = outline(doc.text, self.task)
        return doc if len(text) >= len(doc.text) else doc.with_text(text)


def _cuttable(doc: Document, task: str) -> bool:
    if doc.path is None or not doc.path.lower().endswith(MARKDOWN_EXTENSIONS):
        return False
    name = doc.path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name in _RULE_FILES or len(doc.text) < MIN_CHARS or _DOCUMENTATION.search(task):
        return False
    stem = name.rsplit(".", 1)[0]
    mention = stem if len(stem) >= MIN_STEM else name  # "a.md" is not every "a" of the task
    return not re.search(rf"(?<![A-Za-z0-9_]){re.escape(mention)}(?![A-Za-z0-9_])", task, re.I)


def outline(text: str, task: str) -> str:
    """``text`` with the sections unrelated to ``task`` cut to their headings."""
    eol = "\r\n" if "\r\n" in text else "\n"
    sections = _sections(text.split(eol))
    relevance = query_relevance([" ".join(s.head + s.body) for s in sections], task)
    if max(relevance, default=0.0) <= 0:
        return text
    out: list[str] = []
    titles: list[tuple[int, str]] = []  # the headings above the current section
    title_at = _title_section(sections)
    for index, (section, share) in enumerate(zip(sections, relevance, strict=True)):
        while titles and titles[-1][0] >= section.level:
            titles.pop()
        titles.append((section.level, section.title))
        lines = sum(1 for line in section.body if line.strip())
        out.extend(section.head)
        if (
            index <= title_at
            or lines <= SHORT_SECTION
            or share >= RELEVANT_SHARE
            or any(_RULES.search(above) for _, above in titles)
        ):
            out.extend(section.body)
            continue
        out.append(omitted(lines))
        if index + 1 < len(sections):
            out.append("")
    result = eol.join(out)
    return result + eol if text.endswith(eol) and not result.endswith(eol) else result


def _title_section(sections: list[_Section]) -> int:
    """The section holding the document's title and introduction."""
    for wanted in ((1,), (2, 3, 4, 5, 6)):
        for index, section in enumerate(sections):
            if section.level in wanted:
                return index
    return 0


def _sections(lines: list[str]) -> list[_Section]:
    """The document split at its headings; ``#`` lines inside code blocks are not."""
    sections = [_Section(0, "", [], [])]
    for is_code, segment in fenced_segments(lines):
        for line in segment:
            if is_code:
                sections[-1].body.append(line)
                continue
            heading = _HEADING.match(line)
            underline = _UNDERLINE.match(line)
            body = sections[-1].body
            if heading:
                sections.append(_Section(len(heading[1]), heading[2], [line], []))
            elif underline and body and not _NOT_A_TITLE.match(body[-1]):
                title = body.pop()
                level = 1 if underline[1][0] == "=" else 2
                sections.append(_Section(level, title, [title, line], []))
            else:
                body.append(line)
    return [section for section in sections if section.head or section.body]
