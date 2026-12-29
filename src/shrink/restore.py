"""``shrink apply``: put back what a model left out of its answer.

At level 3 the model sees function bodies as ``...`` (Python) and
``{/* ... */}`` (JavaScript). Asked to change such a file it either rewrites it
in full, inventing the bodies it never saw, or copies the shortened view. With
``--lazy`` the second is what it is asked to do: return an existing file the way
it was shown, keep a body it does not change as a stub, and leave unchanged
parts out with a ``...`` line (``/* ... */`` in JavaScript and CSS,
``<!-- ... -->`` in HTML). This module merges such an answer with the real file.

Parts are matched by name, never by their text, so a shortened docstring or a
stub body cannot make a match fail (that is what broke SEARCH/REPLACE edits at
level 3):

* Python and JavaScript: top-level definitions by name (functions, classes,
  variables), imports by module, class members by name; a stub body is
  replaced by the body of the function of the same (qualified) name.
* HTML: elements by ``id``, otherwise by a tag that occurs once (``<title>``,
  ``<nav>``, ``<main>`` ...); new scripts go before ``</body>``.
* CSS: rules by selector; an empty rule body is the stub.

Without a gap marker the answer is the whole file (stubs are still filled in);
with one, everything the answer does not mention stays as it was, so a partial
answer cannot delete code. Every result is parsed again (Python) before it is
used. This is the structure-aware edit format idea of Cheng et al. (2026, "To
Diff or Not to Diff?"), with symbols as anchors instead of copied lines.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import difflib
import io
import itertools
import json
import re
import tokenize
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace

from shrink import indent
from shrink.compressors import web

_GAP_JS = re.compile(r"^\s*(/\*\s*\.\.\.[^*]*\*/|//\s*\.\.\..*)\s*$")
_GAP_HTML = re.compile(r"^<!--\s*\.\.\.[^>]*-->$")
_STUB_JS = "/* ... */"
_UNIQUE_TAGS = ("title", "head", "body", "header", "nav", "main", "footer", "h1", "form")
_HEAD_TAGS = ("link", "meta", "style", "title", "base")
# Quoted strings: their spaces are part of the code.
_STRING = re.compile(r"""("(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`)""")
_EMPTY_STUB = re.compile(r"\{\s*/\*\s*\.\.\.\s*\*/\s*\}")
# A comment line that says code was left out. "...and so on", with a word glued to
# the dots, is a sentence going on from the line above, not a marker.
_LEFT_OUT = re.compile(r"^\s*(?://|#|--|/\*|<!--)\s*\.\.\.(?![^\W\d_])")
_GAP_COMMENT = re.compile(r"<!--\s*\.\.\.[^>]*-->")
# Files shrink does not parse, where such a comment line still stands for code.
_COMMENTED = (
    ".ts",
    ".tsx",
    ".vue",
    ".svelte",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".ps1",
    ".sql",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".swift",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".scss",
    ".less",
)
_NOT_METHODS = ("if", "for", "while", "switch", "catch", "with", "function", "await")


class RestoreError(ValueError):
    """The answer cannot be merged with the file (it does not parse, for example)."""


@dataclass
class Report:
    """What was put back into one file."""

    path: str
    status: str = "new"  # new | changed | unchanged
    replaced: int = 0  # parts of the file the answer rewrote
    inserted: int = 0  # parts the answer added
    kept: int = 0  # parts left out of the answer and taken from the file
    bodies: int = 0  # stub bodies filled in from the file
    overlaid: int = 0  # CSS rules the model saw empty, merged property by property
    unresolved: list[str] = field(default_factory=list)  # stubs with nothing to fill in
    #: functions the model only saw as stubs but answered with another body; the
    #: file's own code was kept (see ``shown`` in :func:`restore`)
    reverted: list[str] = field(default_factory=list)

    @property
    def restored(self) -> bool:
        return bool(self.kept or self.bodies or self.reverted)

    def describe(self) -> str:
        parts = []
        if self.replaced:
            parts.append(f"{self.replaced} replaced")
        if self.inserted:
            parts.append(f"{self.inserted} added")
        if self.kept:
            parts.append(f"{self.kept} kept")
        if self.bodies:
            parts.append(f"{self.bodies} bodies restored")
        if self.overlaid:
            parts.append(f"{self.overlaid} rules merged by property")
        if self.reverted:
            parts.append(
                f"{len(self.reverted)} invented bodies rejected: {', '.join(self.reverted)}"
            )
        if self.unresolved:
            parts.append(f"{len(self.unresolved)} left as stubs: {', '.join(self.unresolved)}")
        return ", ".join(parts)


@dataclass(frozen=True)
class Restored:
    text: str
    report: Report


# ------------------------------------------------------------------ generic merge


@dataclass
class Item:
    """A top-level part of a file: its text includes the blank lines and comments
    in front of it."""

    key: str | None
    text: str
    gap: bool = False
    header: bool = False  # import / module docstring: new ones go after the last import
    node: object = None
    row: int = 1  # first row of ``text`` in its file
    # For an unnamed statement: its code without comments and layout, who it is
    # (callee and first argument, or the test of a block) and what it calls.
    code: str | None = None
    head: str | None = None
    callee: str | None = None
    defines: frozenset[str] = frozenset()  # names it binds
    uses: frozenset[str] = frozenset()  # names it needs while the file loads


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _squeezed(text: str) -> str:
    """``_norm`` that keeps the spaces inside strings: for comparing JavaScript,
    CSS and HTML, where indentation means nothing."""
    parts = _STRING.split(text)
    parts[::2] = [re.sub(r"\s+", " ", part) for part in parts[::2]]
    return "".join(parts).strip()


def _nested(text: str) -> str:
    """``_squeezed`` that also keeps how deep every line is, whatever the width of
    one level: for comparing Python, where moving a line out of a loop is a change."""
    levels: list[int] = []
    brackets = 0
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        depth = "+"  # a line inside brackets: its indentation is free
        if brackets <= 0:
            width = len(line) - len(line.lstrip(" \t"))
            while levels and width < levels[-1]:
                levels.pop()
            if not levels or width > levels[-1]:
                levels.append(width)
            depth = str(len(levels) - 1)
        out.append(f"{depth} {_squeezed(line)}")
        code = "".join(_STRING.split(line)[::2]).split("#")[0]
        brackets += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
    return "\n".join(out)


def _exact(text: str) -> str:
    """For files shrink does not parse (YAML, Makefile ...): only trailing blanks
    may differ."""
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n")


_COMPARE: dict[str, Callable[[str], str]] = {
    "python": _nested,
    "js": _squeezed,
    "css": _squeezed,
    "html": _squeezed,
}


def _match(orig: list[Item], answer: list[Item]) -> list[int | None]:
    """For every answer item, the index of the original item it stands for.

    Named items by name, unnamed statements by their code without comments and
    layout; a changed statement is then paired with the one original statement of
    the same head (callee and first argument, or test), if each side has one."""
    taken: set[int] = set()
    found: list[int | None] = []
    for item in answer:
        hit = None
        if not item.gap:
            for i, old in enumerate(orig):
                if i not in taken and not old.gap and _same(old, item):
                    hit = i
                    break
        if hit is not None:
            taken.add(hit)
        found.append(hit)
    old_heads: dict[str, list[int]] = defaultdict(list)
    new_heads: dict[str, list[int]] = defaultdict(list)
    for i, old in enumerate(orig):
        if i not in taken and not old.gap and old.key is None and old.head:
            old_heads[old.head].append(i)
    for j, item in enumerate(answer):
        if found[j] is None and not item.gap and item.key is None and item.head:
            new_heads[item.head].append(j)
    for head, wanted in new_heads.items():
        if len(wanted) == 1 and len(old_heads.get(head, [])) == 1:
            at = old_heads[head][0]
            if _replaces(head, orig[at], answer[wanted[0]]):
                found[wanted[0]] = at
    return found


# Heads of blocks: ``if x:`` or ``with app.app_context():`` may open a second block.
_COMPOUND = ("If:", "While:", "For:", "With:", "Try:", "if(", "for(", "while(", "switch(", "try")
_BRANCH = ("else", "except", "finally", "} else", "} catch", "} finally", "case ", "default:")


def _replaces(head: str, old: Item, new: Item) -> bool:
    """Whether ``new`` is the changed form of ``old``, which shares its head. A wrong
    yes loses code, a wrong no only writes a statement twice, so: a Python call that
    differs in keyword arguments or an assignment to the same place, a JavaScript
    statement shown as a stub, or a block that keeps every line of the old one."""
    if head.startswith(("call:", "set:")) or "/* ... */" in new.text:
        return True
    if not head.startswith(_COMPOUND):
        return False
    before = _inner_lines(old)
    return bool(before) and before <= _inner_lines(new)


def _inner_lines(item: Item) -> set[str]:
    """The statements inside a block, without braces and ``else`` lines."""
    lines = (line.strip() for line in _lead(item.text)[1].strip().split("\n")[1:])
    return {line for line in lines if line.strip("(){}[];,") and not line.startswith(_BRANCH)}


def _share_a_line(old: Item, new: Item) -> bool:
    return bool(_inner_lines(old) & _inner_lines(new))


def _same(old: Item, item: Item) -> bool:
    if item.key is not None or old.key is not None:
        return item.key == old.key
    if item.code is not None and old.code is not None:
        return item.code == old.code
    return _norm(old.text) == _norm(item.text)


def merge_items(
    orig: list[Item],
    answer: list[Item],
    report: Report,
    combine: Callable[[Item, Item], str] | None = None,
    *,
    partial: bool = False,
    whole: bool = False,
) -> str | None:
    """The merged text, or ``None`` when the answer has no gap (it is the whole file).
    With ``partial`` the answer only ever adds to and replaces parts of the file;
    ``whole`` says such an answer was meant as the complete file.

    Answer items replace the original items they match; new ones go next to their
    neighbours in the answer (after the previous matched item, or before the next
    one, or at the end of the gap they follow), moved if needed so that names are
    defined before they are used while the file loads; everything else is kept.
    """
    if not partial and not any(item.gap for item in answer):
        return None
    matches = _match(orig, answer)
    if whole and not any(item.gap for item in answer):
        _refuse_changed_statements(orig, answer, matches)
    rewritten: dict[int, str] = {}
    current = list(orig)  # what stands at each original position, for the order
    for j, item in enumerate(answer):
        hit = matches[j]
        if item.gap or hit is None:
            continue
        old = orig[hit]
        if item.key is None and old.code is not None and old.code == item.code:
            new = old.text  # the same statement: keep the file's comments and layout
        else:
            new = combine(old, item) if combine else item.text
        rewritten[hit] = _keep_lead(old.text, new)
        current[hit] = item
    # New items by the original index they go before (``len(orig)``: at the end).
    slots: dict[int, list[str]] = defaultdict(list)
    header_end = max((i for i, item in enumerate(orig) if item.header), default=-1)
    barrier = next((i for i, item in enumerate(orig) if item.key == "main"), len(orig))
    placed: list[tuple[int, Item]] = []
    for j, item in enumerate(answer):
        if item.gap or matches[j] is not None:
            continue
        report.inserted += 1
        if partial and not item.header:
            slot = _patch_slot(orig, matches, j)
        else:
            slot = _slot(answer, matches, j, header_end, bool(orig))
        position = {"before": slot[1], "after": slot[1] + 1}.get(slot[0], len(orig))
        if not item.header:
            position = _in_order(position, item, current, placed, barrier)
        placed.append((position, item))
        slots[position].append(_spaced(item.text, _usual_gap(orig)))
    pieces: list[str] = []
    for i, old in enumerate(orig):
        pieces.extend(slots.get(i, []))
        text = rewritten.get(i, old.text)
        _count(report, old.text, text)
        pieces.append(text)
    pieces.extend(slots.get(len(orig), []))
    return _join(pieces)


def _refuse_changed_statements(
    orig: list[Item], answer: list[Item], matches: list[int | None]
) -> None:
    """With the whole file in the answer, a statement it rewrote beyond recognition
    cannot be told apart from a new one: writing both would run both."""
    unmatched = [o for i, o in enumerate(orig) if i not in matches and o.key is None]
    left = {o.callee: o for o in unmatched if o.callee}
    for item, hit in zip(answer, matches, strict=True):
        if hit is None and not item.gap and item.key is None:
            old = left.get(item.callee) if item.callee else None
            if old is None and item.head and item.head.startswith(_COMPOUND):
                # ``if debug:`` whose body or condition changed: the same block, rewritten
                old = next(
                    (o for o in unmatched if o.head == item.head or _share_a_line(o, item)), None
                )
            if old is not None:
                line = _lead(old.text)[1].strip().split("\n")[0]
                raise RestoreError(
                    f"the answer changes or drops {line!r}, which cannot be matched safely; "
                    "ask for this change as '## Patch:'"
                )


def _in_order(
    position: int,
    item: Item,
    current: list[Item],
    placed: list[tuple[int, Item]],
    barrier: int,
) -> int:
    """``position`` moved so that what ``item`` needs at load time is defined above
    it, and what needs it (or ``if __name__ == "__main__"``) stays below."""
    low = max((i + 1 for i, other in enumerate(current) if other.defines & item.uses), default=0)
    low = max([low, *(at for at, other in placed if other.defines & item.uses)])
    fresh = item.defines.difference(*(other.defines for other in current))
    high = min((i for i, other in enumerate(current) if other.uses & fresh), default=len(current))
    if item.key != "main":
        high = min(high, barrier)
    if low > high:
        line = _lead(item.text)[1].strip().split("\n")[0]
        raise RestoreError(
            f"cannot tell where to put {line!r}: the file's definitions are in another order; "
            "ask for the whole file"
        )
    return min(max(position, low), high)


def _patch_slot(orig: list[Item], matches: list[int | None], j: int) -> tuple[str, int]:
    """A new definition in a patch goes after the definition it follows, otherwise
    before the next one, otherwise to the end: placed right after an import it
    could use names defined further down."""
    for k in range(j - 1, -1, -1):
        hit = matches[k]
        if hit is not None:
            if not orig[hit].header:
                return "after", hit
            break
    for k in range(j + 1, len(matches)):
        hit = matches[k]
        if hit is not None and not orig[hit].header:
            return "before", hit
    return "end", -1


def _slot(
    answer: list[Item], matches: list[int | None], j: int, header_end: int, has_orig: bool
) -> tuple[str, int]:
    """Where the new answer item ``j`` goes in the original's order."""
    if answer[j].header and header_end >= 0:
        return "after", header_end
    prev, gap_before = _neighbour(answer, matches, range(j - 1, -1, -1))
    next_, gap_after = _neighbour(answer, matches, range(j + 1, len(answer)))
    if prev is not None and not gap_before:
        return "after", prev
    if next_ is not None and (gap_before or not gap_after):
        return "before", next_
    if gap_before or not has_orig:
        return "end", -1
    if header_end >= 0:
        return "after", header_end
    return "before", 0


def _neighbour(
    answer: list[Item], matches: list[int | None], order: range
) -> tuple[int | None, bool]:
    """The nearest matched item in ``order`` and whether a gap lies before it."""
    gap = False
    for k in order:
        if answer[k].gap:
            gap = True
        elif matches[k] is not None:
            return matches[k], gap
    return None, gap


def whole_items(
    orig: list[Item],
    answer: list[Item],
    report: Report,
    combine: Callable[[Item, Item], str] | None = None,
) -> str:
    """The answer is the whole file: matched items still go through ``combine``
    (which may take the original back), the rest is the answer's."""
    matches = _match(orig, answer)
    pieces: list[str] = []
    for item, hit in zip(answer, matches, strict=True):
        if hit is None:
            report.inserted += not item.gap
            pieces.append(item.text)
            continue
        text = _keep_lead(orig[hit].text, combine(orig[hit], item) if combine else item.text)
        _count(report, orig[hit].text, text)
        pieces.append(text)
    return _join(pieces)


_COMMENT_START = ("#", "//", "/*", "<!--")


def _lead(text: str) -> tuple[str, str]:
    """(blank and comment lines in front of an item, the rest)."""
    lines = text.splitlines(keepends=True)
    k = 0
    in_block = False
    while k < len(lines):
        stripped = lines[k].strip()
        if in_block or stripped.startswith("/*"):
            in_block = "*/" not in stripped
        elif stripped and not stripped.startswith(_COMMENT_START):
            break
        k += 1
    return "".join(lines[:k]), "".join(lines[k:])


def _keep_lead(old: str, new: str) -> str:
    """A rewritten item keeps the comments that stood in front of the original
    when the answer gives none of its own (the model never saw them)."""
    if new == old:
        return new
    old_lead, _ = _lead(old)
    new_lead, body = _lead(new)
    return new if new_lead.strip() else old_lead + body


def _usual_gap(orig: list[Item]) -> int:
    """How many blank lines usually separate the original's items."""
    gaps = [len(re.match(r"\n*", item.text).group(0)) for item in orig[1:]]  # type: ignore[union-attr]
    return max(set(gaps), key=gaps.count) if gaps else 0


def _spaced(text: str, blank: int) -> str:
    """A new item with at least the usual blank lines in front of it."""
    have = len(text) - len(text.lstrip("\n"))
    return "\n" * max(blank - have, 0) + text


def _count(report: Report, old: str, new: str) -> None:
    if _nested(new) == _nested(old):
        report.kept += 1
    else:
        report.replaced += 1


Views = dict[tuple[str, ...], set[str]]


def views_of(original: str, path: str) -> list[str]:
    """What shrink may have shown the model of this file: every level, with and
    without docstrings. An answer part equal to one of them was not changed."""
    from shrink.compressors.auto import AutoCompressor
    from shrink.compressors.base import PartialResult
    from shrink.compressors.nodocs import NoDocsCompressor
    from shrink.document import Document

    doc = Document(original, path=path)
    found: list[str] = [original]
    for level in (1, 2, 3):
        try:
            view = AutoCompressor().compress(doc, level)
        except PartialResult as partial:
            view = partial.doc
        except (SyntaxError, ValueError):  # a file the mode cannot read has no views
            continue
        # NoDocsCompressor keeps its input when it cannot drop the docs.
        found += [view.text, NoDocsCompressor().compress(view, level).text]
    return list(dict.fromkeys(found))


def _index(views: list[str], items_of: Callable[[str], list[Item]]) -> Views:
    index: Views = defaultdict(set)
    for view in views:
        try:
            items = items_of(view)
        except (SyntaxError, ValueError):
            continue
        for item in items:
            if item.key is not None:
                index[(item.key,)].add(_squeezed(item.text))
    return index


def _seen(
    views: Views, path: tuple[str, ...], item: Item, compare: Callable[[str], str] = _squeezed
) -> bool:
    if item.key is None:
        return False
    where = (*path, item.key)
    return compare(item.text) in views.get(where, set())


def _join(pieces: list[str]) -> str:
    out: list[str] = []
    for piece in pieces:
        if out and not out[-1].endswith("\n") and not piece.startswith("\n"):
            out[-1] += "\n"
        out.append(piece)
    return "".join(out)


# ------------------------------------------------------------------ Python


class _PySource:
    def __init__(self, text: str) -> None:
        self.text = text
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]
        self.tree = ast.parse(text)
        self.strings, _ = indent._python_rows(text)
        # ``from __future__ import annotations``: annotations are not run at load.
        self.lazy_annotations = any(
            isinstance(stmt, ast.ImportFrom)
            and stmt.module == "__future__"
            and any(a.name == "annotations" for a in stmt.names)
            for stmt in self.tree.body
        )

    def line_start(self, row: int) -> int:
        return self.starts[row - 1] if row - 1 < len(self.starts) else len(self.text)

    def line_end(self, row: int) -> int:
        """Offset just after the line break ending ``row``."""
        return self.starts[row] if row < len(self.starts) else len(self.text)

    def indent_of(self, row: int) -> int:
        start = self.line_start(row)
        line = self.text[start : self.line_end(row)]
        return len(line) - len(line.lstrip(" \t"))


def _first_row(stmt: ast.stmt) -> int:
    decorators: list[ast.expr] = getattr(stmt, "decorator_list", None) or []
    return min([stmt.lineno, *(d.lineno for d in decorators)])


def _is_ellipsis(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_filler(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Pass) or _is_ellipsis(stmt) or _is_docstring(stmt)


def _py_key(stmt: ast.stmt, index: int) -> tuple[str | None, bool]:
    """(key, is a header item): definitions and variables by name, imports by module."""
    key: str | None = None
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        key = f"def:{stmt.name}{_role(stmt)}"
    elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
        key = "var:" + ",".join(t.id for t in stmt.targets if isinstance(t, ast.Name))
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        key = f"var:{stmt.target.id}"
    elif isinstance(stmt, ast.If) and "__main__" in ast.unparse(stmt.test):
        key = "main"
    elif isinstance(stmt, ast.Import):
        return "import:" + ",".join(sorted(a.name for a in stmt.names)), True
    elif isinstance(stmt, ast.ImportFrom):
        return f"from:{'.' * stmt.level}{stmt.module or ''}", True
    elif index == 0 and _is_docstring(stmt):
        return "doc", True
    return key, False


def _role(stmt: ast.stmt) -> str:
    """``.setter`` / ``.deleter`` / ``.overload``: members of one property, and the
    overloads of one function, share a name with what they belong to."""
    for decorator in getattr(stmt, "decorator_list", []):
        if isinstance(decorator, ast.Attribute) and decorator.attr in ("setter", "deleter"):
            return f".{decorator.attr}"
        name = getattr(decorator, "attr", None) or getattr(decorator, "id", None)
        if name == "overload":
            return ".overload"
    return ""


def _py_head(stmt: ast.stmt) -> tuple[str | None, str | None]:  # noqa: PLR0911 - by kind
    """(head, callee) of an unnamed statement: what says which statement it is."""
    if isinstance(stmt, ast.Expr):
        value = stmt.value.value if isinstance(stmt.value, ast.Await) else stmt.value
        if isinstance(value, ast.Call):
            callee = "call:" + ast.unparse(value.func)
            positional = ", ".join(ast.unparse(arg) for arg in value.args)
            # ``f(x)`` and ``f(y)`` are two calls; ``f(x, k=1)`` can become ``f(x, k=2)``
            return f"{callee}({positional}" if value.keywords else None, callee
        return None, None
    if isinstance(stmt, (ast.If, ast.While)):
        return f"{type(stmt).__name__}:{ast.unparse(stmt.test)}", None
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return f"For:{ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}", None
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return "With:" + ",".join(ast.unparse(item) for item in stmt.items), None
    if isinstance(stmt, ast.Try):
        body = stmt.body[0]
        name = getattr(body, "name", None)
        return "Try:" + (name or ast.unparse(body)), None
    if isinstance(stmt, ast.Assign):
        return "set:" + ",".join(ast.unparse(t) for t in stmt.targets), None
    if isinstance(stmt, ast.AugAssign):  # ``+=`` twice is two statements, not a change
        return None, f"aug:{ast.unparse(stmt.target)}"
    return None, None


def _py_uses(stmt: ast.stmt, annotations: bool) -> frozenset[str]:
    """Names ``stmt`` looks up while the module loads (not inside function bodies)."""
    found: set[str] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            args = node.args
            for sub in [*getattr(node, "decorator_list", []), *args.defaults, *args.kw_defaults]:
                if sub is not None:
                    visit(sub)
            if annotations and not isinstance(node, ast.Lambda):
                every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
                for arg in every:
                    if arg is not None and arg.annotation is not None:
                        visit(arg.annotation)
                if node.returns is not None:
                    visit(node.returns)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            found.add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(stmt)
    local = {
        name.id
        for node in ast.walk(stmt)
        if isinstance(node, ast.comprehension)
        for name in ast.walk(node.target)
        if isinstance(name, ast.Name)
    }
    return frozenset(found - local)


def _py_defines(stmt: ast.stmt) -> frozenset[str]:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return frozenset({stmt.name})
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return frozenset(a.asname or a.name.split(".")[0] for a in stmt.names)
    found: set[str] = set()
    pending: list[ast.AST] = [stmt]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)  # defined under ``if`` or ``try``
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.add(node.id)
        pending += ast.iter_child_nodes(node)
    return frozenset(found)


def _py_items(src: _PySource, body: list[ast.stmt], start: int, end: int) -> list[Item]:
    """``body`` cut into items covering ``src.text[start:end]`` without a gap."""
    items: list[Item] = []
    pos = start
    for index, stmt in enumerate(body):
        assert stmt.end_lineno is not None
        stop = src.line_end(stmt.end_lineno)
        if index == len(body) - 1:
            stop = max(stop, end)
        key, header = _py_key(stmt, index)
        row = src.text.count("\n", 0, pos) + 1
        item = Item(key, src.text[pos:stop], _is_ellipsis(stmt), header, stmt, row)
        if key is None:
            item.code = ast.dump(stmt)
            item.head, item.callee = _py_head(stmt)
        item.defines = _py_defines(stmt)
        item.uses = _py_uses(stmt, not src.lazy_annotations)
        items.append(item)
        pos = stop
    return items


def _shift(src: _PySource, text: str, first_row: int, delta: int) -> str:
    """Move every line of ``text`` (which starts at ``first_row`` of ``src``) by
    ``delta`` columns, except lines inside multi-line strings."""
    if delta == 0:
        return text
    out: list[str] = []
    for offset, line in enumerate(text.splitlines(keepends=True)):
        if first_row + offset in src.strings or not line.strip():
            out.append(line)
        elif delta > 0:
            out.append(" " * delta + line)
        else:
            lead = len(line) - len(line.lstrip(" "))
            out.append(line[min(lead, -delta) :])
    return "".join(out)


def _class_parts(src: _PySource, node: ast.ClassDef, item: Item) -> tuple[str, int, int] | None:
    """(header text, offset where the members start, member indentation) of a
    class item, or ``None`` for a one-line class."""
    first = _first_row(node.body[0])
    if first <= node.lineno:
        return None
    header_end = first - 1
    while header_end > node.lineno:
        code = src.text[src.line_start(header_end) : src.line_end(header_end)].split("#")[0]
        if code.rstrip().endswith(":"):
            break
        header_end -= 1
    member_start = src.line_end(header_end)
    item_start = src.line_start(item.row)
    return src.text[item_start:member_start], member_start, src.indent_of(node.body[0].lineno)


def _py_index(views: list[str]) -> Views:
    """Normalised text of every top-level item and class member (and class header)
    in every view, by key path."""
    index: Views = defaultdict(set)
    for view in views:
        try:
            src = _PySource(view)
        except SyntaxError:
            continue
        _index_body(src, src.tree.body, (0, len(src.text)), (), index)
    return index


def _index_body(
    src: _PySource,
    body: list[ast.stmt],
    span: tuple[int, int],
    prefix: tuple[str, ...],
    index: Views,
) -> None:
    for item in _py_items(src, body, *span):
        if item.key is None:
            continue
        path = (*prefix, item.key)
        index[path].add(_nested(item.text))
        if isinstance(item.node, ast.ClassDef):
            parts = _class_parts(src, item.node, item)
            if parts is None:
                continue
            header, member_start, _ = parts
            header_path = (*path, "<header>")
            index[header_path].add(_nested(header))
            end = src.line_start(item.row) + len(item.text)
            _index_body(src, item.node.body, (member_start, end), path, index)


@dataclass
class _PyMerge:
    """Merges a Python answer with the original, body by body."""

    orig: _PySource
    answer: _PySource
    views: Views
    report: Report
    partial: bool = False  # nothing is removed: a patch, or a file with a view
    whole: bool = False  # ... and it was answered as the complete file

    def module(self) -> str:
        orig_items = _py_items(self.orig, self.orig.tree.body, 0, len(self.orig.text))
        ans_items = _py_items(self.answer, self.answer.tree.body, 0, len(self.answer.text))
        return self._body(orig_items, ans_items, ())

    def _body(self, orig_items: list[Item], ans_items: list[Item], prefix: tuple[str, ...]) -> str:
        def combine(old: Item, new: Item) -> str:
            if _seen(self.views, prefix, new, _nested):
                return old.text  # unchanged from what the model was shown
            if isinstance(old.node, ast.ClassDef) and isinstance(new.node, ast.ClassDef):
                return self._class(old, new, prefix)
            if self.partial and isinstance(old.node, ast.ImportFrom):
                return _join_imports(old, new)
            return new.text

        merged = merge_items(
            orig_items, ans_items, self.report, combine, partial=self.partial, whole=self.whole
        )
        if merged is None:
            merged = whole_items(orig_items, ans_items, self.report, combine)
        return merged

    def _class(self, old: Item, new: Item, prefix: tuple[str, ...]) -> str:
        assert isinstance(old.node, ast.ClassDef) and isinstance(new.node, ast.ClassDef)
        old_parts = _class_parts(self.orig, old.node, old)
        new_parts = _class_parts(self.answer, new.node, new)
        one_line = old_parts is not None and new_parts is None
        if self.partial and one_line and not all(map(_is_filler, old.node.body)):
            raise RestoreError(
                f"class {new.node.name} is written on one line, which would drop its "
                "members: send the changed members on lines of their own"
            )
        if old_parts is None or new_parts is None:
            return new.text
        old_header, old_start, old_indent = old_parts
        header, new_start, new_indent = new_parts
        path = (*prefix, str(new.key))
        header_path = (*path, "<header>")
        if _nested(header) in self.views.get(header_path, set()):
            header = old_header
        elif self.partial:
            header = self._header(old, new, new_indent - old_indent)
        old_end = self.orig.line_start(old.row) + len(old.text)
        new_end = self.answer.line_start(new.row) + len(new.text)
        # Original members move to the answer's indentation if it differs.
        shifted = [
            replace(
                item,
                text=_shift(self.orig, item.text, item.row, new_indent - old_indent),
                header=False,
            )
            for item in _py_items(self.orig, old.node.body, old_start, old_end)
        ]
        ans_items = _py_items(self.answer, new.node.body, new_start, new_end)
        for item in ans_items:  # a class docstring is a member like any other
            item.header = False
        return header + self._body(shifted, ans_items, path)

    def _header(self, old: Item, new: Item, delta: int) -> str:
        """The header of a patched class: the old decorators and base classes stay
        unless the patch gives its own."""
        assert isinstance(old.node, ast.ClassDef) and isinstance(new.node, ast.ClassDef)

        def split(src: _PySource, item: Item, node: ast.ClassDef) -> tuple[str, str, str]:
            parts = _class_parts(src, node, item)
            assert parts is not None
            first = src.line_start(_first_row(node))
            line = src.line_start(node.lineno)
            return (
                src.text[src.line_start(item.row) : first],
                src.text[first:line],
                src.text[line : parts[1]],
            )

        old_lead, old_decorators, old_class = split(self.orig, old, old.node)
        lead, decorators, class_line = split(self.answer, new, new.node)
        if not new.node.decorator_list and old.node.decorator_list:
            decorators = _shift(self.orig, old_decorators, _first_row(old.node), delta)
        if not (new.node.bases or new.node.keywords) and (old.node.bases or old.node.keywords):
            class_line = _shift(self.orig, old_class, old.node.lineno, delta)
        return (lead if lead.strip() else old_lead) + decorators + class_line


def _join_imports(old: Item, new: Item) -> str:
    """``from m import a`` patched with ``from m import b`` imports both."""
    assert isinstance(old.node, ast.ImportFrom) and isinstance(new.node, ast.ImportFrom)
    names = {(a.name, a.asname) for a in [*old.node.names, *new.node.names]}
    if names == {(a.name, a.asname) for a in old.node.names}:
        return old.text
    listed = ", ".join(f"{n} as {a}" if a else n for n, a in sorted(names, key=lambda x: x[0]))
    lead, _ = _lead(old.text)
    return f"{lead}from {'.' * old.node.level}{old.node.module or ''} import {listed}\n"


def _code_of(func: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """The body's syntax tree without its docstring: what the function does."""
    body = func.body[1:] if _is_docstring(func.body[0]) else func.body
    return "|".join(ast.dump(part) for part in body)


def _lost_names(
    source: ast.FunctionDef | ast.AsyncFunctionDef, func: ast.FunctionDef | ast.AsyncFunctionDef
) -> set[str]:
    """Parameters the file's body uses that the new signature no longer has."""

    def names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
        args = node.args
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
        return {arg.arg for arg in every if arg is not None}

    used = {n.id for stmt in source.body for n in ast.walk(stmt) if isinstance(n, ast.Name)}
    return (names(source) - names(func)) & used


def _is_property(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return any(
        str(getattr(d, "attr", getattr(d, "id", ""))).endswith("property")
        for d in func.decorator_list
    )


def _refuse_shadowing(
    hidden: set[str],
    originals: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    results: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
) -> None:
    """Refuse a new definition under the name of a function the model saw only as a
    stub: the last one runs, and it was written without seeing the file's."""
    bases = {
        name.split("#")[0].removesuffix(_role(originals[name]))
        for name in hidden & originals.keys()
    }
    for name, func in results.items():
        role = _role(func)
        base = name.split("#")[0].removesuffix(role)
        if name in originals or base not in bases:
            continue
        accessor = role in (".setter", ".deleter") and base in originals
        if not accessor or base + role in hidden or not _is_property(originals[base]):
            raise RestoreError(
                f"the answer defines {base} twice: the second would run instead of the "
                "code the model saw only as a stub"
            )


def _reject_python(original: str, text: str, shown: str, report: Report) -> str:
    """Put the file's own code back wherever ``text`` rewrites a function that
    ``shown`` (the model's view) had as a stub: the model never saw that code."""
    try:
        orig, merged = _PySource(original), _PySource(text)
    except SyntaxError:
        return text  # not Python before the change: nothing was shown as a skeleton
    try:
        view = _PySource(shown)
    except SyntaxError as exc:
        raise RestoreError(
            f"the file's text in the context is not valid Python (line {exc.lineno}), "
            "so the answer cannot be checked against what the model saw"
        ) from None
    hidden = {name for name, func in _functions(view).items() if _stub_body(func)}
    originals, results = _functions(orig), _functions(merged)
    _refuse_shadowing(hidden, originals, results)
    edits: list[tuple[int, int, str]] = []
    for name in sorted(hidden & originals.keys() & results.keys()):
        source, func = originals[name], results[name]
        if _code_of(source) == _code_of(func):
            continue
        assert source.end_lineno is not None and func.end_lineno is not None
        awaits = isinstance(source, ast.AsyncFunctionDef) != isinstance(func, ast.AsyncFunctionDef)
        if awaits or _lost_names(source, func):  # the old body needs the old signature
            first = _first_row(source)
            block = orig.text[orig.line_start(first) : orig.line_end(source.end_lineno)]
            if not block.endswith("\n"):
                block += "\n"
            row = _first_row(func)
            block = _shift(orig, block, first, merged.indent_of(row) - orig.indent_of(first))
            edits.append((merged.line_start(row), merged.line_end(func.end_lineno), block))
        else:  # the new signature and decorators, the file's own body
            if source.decorator_list and not func.decorator_list:
                lines = orig.text[
                    orig.line_start(_first_row(source)) : orig.line_start(source.lineno)
                ]
                delta = merged.indent_of(func.lineno) - orig.indent_of(source.lineno)
                lines = _shift(orig, lines, _first_row(source), delta)
                edits.append((merged.line_start(func.lineno),) * 2 + (lines,))
            edits.append(_body_edit(orig, source, merged, func))
        report.reverted.append(name.split("#")[0])
    return _splice(text, edits)


def _body_edit(
    orig: _PySource,
    source: ast.FunctionDef | ast.AsyncFunctionDef,
    merged: _PySource,
    func: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[int, int, str]:
    """The edit of ``merged`` that gives ``func`` the body of ``source``."""
    assert source.end_lineno is not None and func.end_lineno is not None
    inline = _inline_body(orig, source)
    body_row = source.body[0].lineno if inline else _body_row(orig, source)
    if inline:  # def f(): return 1 -> the body on its own line
        first = source.body[0]
        tail = orig.text[orig.line_start(body_row) : orig.line_end(source.end_lineno)]
        tail = tail.encode("utf-8")[first.col_offset :].decode("utf-8")
        block = " " * (orig.indent_of(source.lineno) + 4) + tail
        body_indent = orig.indent_of(source.lineno) + 4
    else:
        block = orig.text[orig.line_start(body_row) : orig.line_end(source.end_lineno)]
        body_indent = orig.indent_of(body_row)
    if not block.endswith("\n"):
        block += "\n"
    first = func.body[0]
    if _inline_body(merged, func):  # def f(): ...  -> a block of its own
        target = merged.indent_of(func.lineno) + body_indent - orig.indent_of(source.lineno)
        block = _shift(orig, block, body_row, target - body_indent)
        start = merged.line_start(first.lineno) + len(
            merged.text[merged.line_start(first.lineno) :]
            .encode("utf-8")[: first.col_offset]
            .decode("utf-8")
            .rstrip()
        )
        return start, merged.line_end(func.end_lineno), "\n" + block
    delta = merged.indent_of(first.lineno) - body_indent
    block = _shift(orig, block, body_row, delta)
    return merged.line_start(_body_row(merged, func)), merged.line_end(func.end_lineno), block


def _inline_body(src: _PySource, func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether the body starts on a line of the signature (``b): return b``)."""
    first = func.body[0]
    line = src.text[src.line_start(first.lineno) : src.line_end(first.lineno)]
    return bool(line.encode("utf-8")[: first.col_offset].strip()) and not getattr(
        first, "decorator_list", None
    )


def _body_row(src: _PySource, func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """The first line of the body: its comments and decorators belong to it."""
    row = _first_row(func.body[0])
    while row - 1 > func.lineno:
        above = src.text[src.line_start(row - 1) : src.line_end(row - 1)].strip()
        if above and not above.startswith("#"):
            break
        row -= 1
    return row


def _splice(text: str, edits: list[tuple[int, int, str]]) -> str:
    out: list[str] = []
    pos = 0
    for start, end, replacement in sorted(edits):
        if start < pos:
            continue  # inside a part already replaced
        out += [text[pos:start], replacement]
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _functions(src: _PySource) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    """Every function outside function bodies, by qualified name: under ``if`` or
    ``try`` too, ``.setter`` apart, a second one of a name as ``name#2``."""
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    def visit(body: list[ast.stmt], prefix: str) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                base = name = prefix + stmt.name + _role(stmt)
                for number in itertools.count(2):
                    if name not in found:
                        break
                    name = f"{base}#{number}"
                found[name] = stmt
            elif isinstance(stmt, ast.ClassDef):
                visit(stmt.body, f"{prefix}{stmt.name}.")
            else:
                for block in _blocks(stmt):
                    visit(block, prefix)

    visit(src.tree.body, "")
    return found


def function_spans(code: str) -> dict[str, tuple[int, int]]:
    """First and last row of every function, named as :class:`Report` names them."""
    return {
        name: (_first_row(func), func.end_lineno or func.lineno)
        for name, func in _functions(_PySource(code)).items()
    }


def _blocks(stmt: ast.stmt) -> list[list[ast.stmt]]:
    """The statement lists of a compound statement."""
    out = [getattr(stmt, name) for name in ("body", "orelse", "finalbody") if hasattr(stmt, name)]
    out += [handler.body for handler in getattr(stmt, "handlers", [])]
    out += [case.body for case in getattr(stmt, "cases", [])]
    return out


def _stub_body(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = func.body[1:] if _is_docstring(func.body[0]) and len(func.body) > 1 else func.body
    return len(body) == 1 and _is_ellipsis(body[0])


def _fill_python_stubs(orig: _PySource | None, text: str, report: Report) -> str:
    answer = _PySource(text)
    originals = _functions(orig) if orig is not None else {}
    edits: list[tuple[int, int, str]] = []
    for name, func in _functions(answer).items():
        if not _stub_body(func):
            continue
        source = originals.get(name)
        if source is None or orig is None or _stub_body(source):
            if source is None:
                report.unresolved.append(name.split("#")[0])
            continue
        edits.append(_body_edit(orig, source, answer, func))
        report.bodies += 1
    out: list[str] = []
    pos = 0
    for start, end, replacement in sorted(edits):
        out.append(text[pos:start])
        out.append(replacement)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _refuse_lost_bodies(orig: _PySource, text: str) -> None:
    """A function with code that comes out as ``...`` would be written as a stub."""
    real = {name for name, func in _functions(orig).items() if not _stub_body(func)}
    for name, func in _functions(_PySource(text)).items():
        if name in real and _stub_body(func):
            raise RestoreError(
                f"'...' in {name.split('#')[0]!r} cannot be filled in from the file; "
                "ask for that function in full"
            )


def _refuse_lost_code(orig: _PySource, text: str) -> None:
    """A patch removes nothing: every function of the file is still defined, and
    so is what stood on a line with another statement, which is replaced as one."""
    merged = _PySource(text)
    bound = frozenset().union(*(_py_defines(stmt) for stmt in merged.tree.body))
    kept = {name.split("#")[0] for name in _functions(merged)}
    lost = {name.split("#")[0] for name in _functions(orig)} - kept - bound
    if lost:
        raise RestoreError(
            f"the merge would drop {', '.join(sorted(lost))}: a patch removes nothing"
        )
    dumps = {ast.dump(node) for node in ast.walk(merged.tree) if isinstance(node, ast.stmt)}
    for stmt in _sharing_a_line(orig.tree):
        names = _py_defines(stmt)
        if ast.dump(stmt) not in dumps and not (names and names <= bound):
            raise RestoreError(
                f"line {stmt.lineno} holds several statements and the merge would drop one: "
                "send them on separate lines"
            )


def _sharing_a_line(tree: ast.Module) -> Iterator[ast.stmt]:
    """Statements of the module and of its classes that share a line with another."""
    bodies = [tree.body]
    bodies += [node.body for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    for body in bodies:
        for first, second in itertools.pairwise(body):
            if first.end_lineno == second.lineno:
                yield first
                yield second


def _refuse_repeats(orig: _PySource, answer: _PySource, text: str) -> None:
    """A call neither the file nor the answer makes twice must not run twice."""

    def calls(src: _PySource) -> Counter[str]:
        return Counter(
            ast.dump(stmt)
            for stmt in src.tree.body
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, (ast.Call, ast.Await))
        )

    merged = _PySource(text)
    if calls(merged) - (calls(orig) | calls(answer)):
        line = next(
            ast.unparse(stmt)
            for stmt in merged.tree.body
            if calls(merged)[ast.dump(stmt)] > (calls(orig) | calls(answer))[ast.dump(stmt)]
        )
        raise RestoreError(f"the merge would run {line!r} twice; ask for the whole file")


def restore_python(
    original: str | None,
    answer: str,
    report: Report,
    views: list[str] | None = None,
    partial: bool = False,
    *,
    whole: bool = False,
) -> str:
    try:
        ans = _PySource(answer)
    except SyntaxError as exc:
        raise RestoreError(
            f"the answer is not valid Python: {exc.msg} (line {exc.lineno})"
        ) from None
    orig = None
    if original is not None:
        try:
            orig = _PySource(original)
        except SyntaxError:
            orig = None
    text = answer
    if orig is not None:
        index = _py_index(views or [orig.text])
        text = _PyMerge(orig, ans, index, report, partial, whole).module()
    text = _fill_python_stubs(orig, text, report)
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise RestoreError(
            f"the merged file does not parse: {exc.msg} (line {exc.lineno})"
        ) from None
    if orig is not None:
        _refuse_lost_bodies(orig, text)
        _refuse_repeats(orig, ans, text)
        if partial:
            _refuse_lost_code(orig, text)
    return text


# ------------------------------------------------------------------ JavaScript


def _offsets(toks: list[web.Tok]) -> list[int]:
    out = []
    pos = 0
    for tok in toks:
        out.append(pos)
        pos += len(tok.text)
    return out


def _prev(toks: list[web.Tok], i: int) -> int:
    i -= 1
    while i >= 0 and toks[i].kind in ("ws", "nl", "line_comment", "block_comment"):
        i -= 1
    return i


def _next_sig(toks: list[web.Tok], i: int) -> int:
    i += 1
    while i < len(toks) and toks[i].kind in ("ws", "nl", "line_comment", "block_comment"):
        i += 1
    return i


def _open_paren(toks: list[web.Tok], close: int) -> int:
    depth = 0
    for k in range(close, -1, -1):
        if toks[k].kind == "punct" and toks[k].text == ")":
            depth += 1
        elif toks[k].kind == "punct" and toks[k].text == "(":
            depth -= 1
            if depth == 0:
                return k
    return -1


def _assigned_name(toks: list[web.Tok], i: int) -> str | None:
    """The name in ``name = <i>``, ``name: <i>`` or ``const name = <i>``."""
    k = _prev(toks, i)
    if k >= 0 and toks[k].kind == "word" and toks[k].text == "async":
        k = _prev(toks, k)
    if k >= 0 and toks[k].text in ("=", ":"):
        n = _prev(toks, k)
        if n >= 0 and toks[n].kind in ("word", "string"):
            return toks[n].text.strip("'\"`")
    return None


def _line_prefix(toks: list[web.Tok], i: int) -> str:
    k = i
    while k > 0 and toks[k - 1].kind != "nl":
        k -= 1
    return _norm("".join(t.text for t in toks[k:i]))


@dataclass(frozen=True)
class _JsBody:
    name: str  # the function's name (or the line that opens it), for reports
    path: tuple[str, ...]  # names of the enclosing classes, objects and functions, then ``name``
    start: int  # offsets of the ``{...}`` block
    end: int
    method: bool = False  # matched by its whole path only


def _js_bodies(src: str, base: int = 0) -> list[_JsBody]:
    """Every ``function`` and block-arrow body of ``src``, in order; offsets are
    shifted by ``base``."""
    toks = web.lex_js(src)
    offs = _offsets(toks)
    found = _function_blocks(toks)
    bodies: list[_JsBody] = []
    enclosing: list[str | None] = []  # one entry per open brace
    for i, tok in enumerate(toks):
        if tok.kind != "punct" or tok.text not in "{}":
            continue
        if tok.text == "}":
            if enclosing:
                enclosing.pop()
            continue
        if i in found:
            name, close, method = found[i]
            path = (*(label for label in enclosing if label is not None), name)
            bodies.append(_JsBody(name, path, base + offs[i], base + offs[close] + 1, method))
            enclosing.append(name)
        else:
            enclosing.append(_block_label(toks, i))
    return bodies


def _function_blocks(toks: list[web.Tok]) -> dict[int, tuple[str, int, bool]]:
    """Index of the ``{`` of every function body -> (name, index of its ``}``,
    whether it is a method)."""
    found: dict[int, tuple[str, int, bool]] = {}
    for i, tok in enumerate(toks):
        key: str | None = None
        body = None
        method = False
        if tok.kind == "word" and tok.text == "function":
            close = web._matching_after(toks, i, "(", ")")
            if close is None:
                continue
            body = web._block_after(toks, close)
            n = _next_sig(toks, i)
            if n < len(toks) and toks[n].text == "*":
                n = _next_sig(toks, n)
            if n < len(toks) and toks[n].kind == "word":
                key = toks[n].text
            else:
                key = _assigned_name(toks, i)
        elif tok.text == "=" and i + 1 < len(toks) and toks[i + 1].text == ">":
            body = web._block_after(toks, i + 1)
            p = _prev(toks, i)
            start = _open_paren(toks, p) if p >= 0 and toks[p].text == ")" else p
            key = _assigned_name(toks, start) if start >= 0 else None
        elif tok.kind == "punct" and tok.text == ")":
            key = _method_name(toks, i)
            method = True
            body = None if key is None else web._block_after(toks, i)
        if body is None or body[0] in found:
            continue
        open_, close_ = body
        found[open_] = (key or _line_prefix(toks, open_), close_, method)
    return found


def _method_name(toks: list[web.Tok], close: int) -> str | None:
    """``name`` when ``close`` ends the parameters of ``name(...) {``."""
    after = _next_sig(toks, close)
    if after >= len(toks) or toks[after].text != "{":
        return None
    paren = _open_paren(toks, close)
    name = _prev(toks, paren) if paren > 0 else -1
    if name < 0 or toks[name].kind != "word" or toks[name].text in _NOT_METHODS:
        return None
    before = _prev(toks, name)
    if before >= 0 and toks[before].text in ("function", "*"):
        before = _prev(toks, before)
        if before >= 0 and toks[before].text == "function":
            return None  # found from the word "function"
    # ``get x``, ``set x`` and ``static x`` are different members
    words = [toks[name].text]
    while before >= 0 and toks[before].text in ("get", "set", "static", "async", "*"):
        if toks[before].text in ("get", "set", "static"):
            words.insert(0, toks[before].text)
        before = _prev(toks, before)
    return " ".join(words)


def _block_label(toks: list[web.Tok], i: int) -> str | None:
    """The name a ``{`` that is not a function body belongs to: ``class A ... {``,
    ``name = {`` or ``name: {``."""
    k = _prev(toks, i)
    while k >= 0 and toks[k].text not in ("{", "}", ";", "(", ")", "="):
        if toks[k].kind == "word" and toks[k].text == "class":
            n = _next_sig(toks, k)
            return f"class {toks[n].text}"
        k = _prev(toks, k)
    return _assigned_name(toks, i)


def _js_originals(originals: list[_JsBody], answer: list[_JsBody]) -> list[list[int]]:
    """For every body of ``answer``, the bodies of ``originals`` it may stand for:
    one when that is certain, several when it is not, none when it is new.

    Bodies are matched by path; several with one path are told apart by their
    order, if the answer has as many of them.
    """
    by_path: dict[tuple[str, ...], list[int]] = defaultdict(list)
    by_name: dict[str, list[int]] = defaultdict(list)
    for i, body in enumerate(originals):
        by_path[body.path].append(i)
        if not body.method:
            by_name[body.name].append(i)
    asked: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for j, body in enumerate(answer):
        asked[body.path].append(j)
    found: list[list[int]] = []
    for j, body in enumerate(answer):
        # A new ``render()`` of a class is not the file's function ``render``.
        same = by_path.get(body.path) or ([] if body.method else by_name.get(body.name, []))
        if len(same) > 1 and body.path in by_path and len(asked[body.path]) == len(same):
            same = [same[asked[body.path].index(j)]]
        found.append(list(same))
    return found


def _fill_js_stubs(
    original: tuple[str, list[_JsBody]],
    text: str,
    bodies: list[_JsBody],
    report: Report,
    orig_text: str | None,
) -> str:
    """``text`` with every stub among ``bodies`` replaced by the body it stands
    for in ``original`` (its text and bodies)."""
    source, originals = original
    edits: list[tuple[int, int, str]] = []
    for found, matches in zip(bodies, _js_originals(originals, bodies), strict=True):
        start, end = found.start, found.end
        if _norm(text[start + 1 : end - 1]) != _STUB_JS:
            continue
        body = source[originals[matches[0]].start : originals[matches[0]].end] if matches else ""
        if len(matches) != 1 or _norm(body[1:-1]) == _STUB_JS:
            report.unresolved.append(found.name)  # nothing, or no telling which
            continue
        line_start = text.rfind("\n", 0, start) + 1
        here = len(text[line_start:start]) - len(text[line_start:start].lstrip(" \t"))
        edits.append((start, end, _reindent_block(body, here, orig_text)))
        report.bodies += 1
    return _splice(text, edits)


def _js_code(body: str) -> list[tuple[str, str]]:
    return [(kind, token) for kind, token, _ in web._signature(web.lex_js(body))]


def _reject_js(original: str, text: str, shown: str, report: Report) -> str:
    """:func:`_reject_python` for the ``{/* ... */}`` bodies of JavaScript."""
    try:
        views = _js_bodies(shown)
        originals = _js_bodies(original)
        results = _js_bodies(text)
    except web.LexError:
        return text
    return _revert_bodies((original, originals), (shown, views), (text, results), report)


_JS_GLOBALS = (["window"], ["globalThis"], ["self"])  # ``window.go`` is ``go``


def _named_functions(source: str, name: str) -> int:
    return len(re.findall(rf"\bfunction\s*\*?\s*{re.escape(name)}(?![\w$])", source))


def _rebinds(source: str, names: set[str]) -> Counter[str]:
    """How often each of ``names`` is assigned outside every block of a script or of
    the scripts of a page."""
    found: Counter[str] = Counter()
    scripts = [m.group(2) for m in _running_scripts(source)] or [source]
    for script in scripts:
        try:
            toks = [t.text for t in web.lex_js(script) if t.kind in ("word", "punct")]
        except web.LexError:
            continue
        depth = 0
        for i, text in enumerate(toks):
            depth += {"{": 1, "(": 1, "[": 1, "}": -1, ")": -1, "]": -1}.get(text, 0)
            assigned = toks[i + 1 : i + 2] == ["="] and toks[i + 2 : i + 3] not in (["="], [">"])
            member = toks[i - 1 : i] == ["."] and toks[i - 2 : i - 1][:1] not in _JS_GLOBALS
            itself = toks[i + 2 : i + 3] == [text]  # ``window.go = go``
            if not depth and text in names and assigned and not member and not itself:
                found[text] += 1
    return found


def _revert_bodies(
    old: tuple[str, list[_JsBody]],
    seen: tuple[str, list[_JsBody]],
    new: tuple[str, list[_JsBody]],
    report: Report,
) -> str:
    (original, originals), (shown, views), (text, results) = old, seen, new
    hidden = {
        i
        for view, matches in zip(views, _js_originals(originals, views), strict=True)
        if _norm(shown[view.start + 1 : view.end - 1]) == _STUB_JS
        for i in matches
    }
    stands_for = _js_originals(originals, results)
    if lost := sorted({originals[i].name for i in hidden.difference(*stands_for)}):
        raise RestoreError(
            f"the answer would remove the code of {', '.join(lost)}, which the model saw "
            "only as a stub: send a patch that keeps it"
        )
    present = [_js_code(text[found.start : found.end]) for found in results]
    for found, matches in zip(results, stands_for, strict=True):
        code = text[found.start : found.end]
        if len(matches) < 2 or _norm(code[1:-1]) == _STUB_JS:
            continue
        bodies = {i: _js_code(original[originals[i].start : originals[i].end]) for i in matches}
        gone = [i for i in hidden.intersection(matches) if bodies[i] not in present]
        if gone and _js_code(code) not in bodies.values():
            raise RestoreError(
                f"the answer writes a body for {found.name} that may replace code the model "
                "saw only as a stub: send it as a stub or ask for the functions in full"
            )
    names = {originals[i].name for i in hidden if not originals[i].method}
    redeclared = Counter(
        name for name in names if _named_functions(text, name) < _named_functions(original, name)
    )
    if rebound := _rebinds(text, names) - _rebinds(original, names) - redeclared:
        raise RestoreError(
            f"the answer assigns {', '.join(sorted(rebound))} again, which would replace "
            "the code the model saw only as a stub"
        )
    edits: list[tuple[int, int, str]] = []
    done = 0
    for found, matches in zip(results, stands_for, strict=True):
        start, end = found.start, found.end
        if start < done or len(matches) != 1 or matches[0] not in hidden:
            continue
        body = original[originals[matches[0]].start : originals[matches[0]].end]
        if _js_code(text[start:end]) == _js_code(body):
            continue
        line_start = text.rfind("\n", 0, start) + 1
        here = len(text[line_start:start]) - len(text[line_start:start].lstrip(" \t"))
        edits.append((start, end, _reindent_block(body, here, original)))
        report.reverted.append(found.name)
        done = end
    return _splice(text, edits)


def _reindent_block(body: str, target: int, orig_text: str | None) -> str:
    """Shift the lines after the first of a ``{...}`` body so its closing brace
    lines up with the line it now starts on."""
    lines = body.split("\n")
    if len(lines) == 1:
        return body
    last = lines[-1]
    base = len(last) - len(last.lstrip(" \t"))
    delta = target - base
    if delta == 0:
        return body
    shifted = [lines[0]]
    for line in lines[1:]:
        if not line.strip():
            shifted.append(line)
        elif delta > 0:
            shifted.append(" " * delta + line)
        else:
            lead = len(line) - len(line.lstrip(" "))
            shifted.append(line[min(lead, -delta) :])
    return "\n".join(shifted)


_JS_DECL = ("import", "export", "function", "async", "class", "const", "let", "var")


def _js_items(src: str) -> list[Item]:
    """Top-level statements, each with the comments and blank lines in front of it."""
    lines: list[list[web.Tok]] = [[]]
    for tok in web.lex_js(src):
        lines[-1].append(tok)
        if tok.kind == "nl":
            lines.append([])
    items: list[Item] = []
    for a, b in itertools.pairwise([*_js_starts(lines), len(lines)]):
        text = "".join(t.text for line in lines[a:b] for t in line)
        if not text:
            continue
        rows = [row for row in text.splitlines() if row.strip()]
        gap = any(_GAP_JS.match(row) for row in rows) and all(
            _GAP_JS.match(row) or row.strip().startswith(("//", "/*", "*")) for row in rows
        )
        key, header = (None, False) if gap else _js_key(text)
        item = Item(key, text, gap, header, None, a + 1)
        if not gap:
            with contextlib.suppress(web.LexError):
                _describe_js(item)
        items.append(item)
    return items


def _describe_js(item: Item) -> None:
    """The fields :func:`merge_items` matches and orders statements by."""
    toks = web.lex_js(item.text)
    code = [
        t for t in toks if t.kind not in ("ws", "nl", "line_comment", "block_comment", "shebang")
    ]
    if item.key is None:
        item.code = " ".join(t.text for t in code)
        item.head, item.callee = _js_head([t.text for t in code])
    elif item.key.startswith("def:"):
        item.defines = frozenset({item.key[4:]})
    elif item.key.startswith(("import:", "require:", "destr:")):
        item.defines = frozenset(_bound_names(item.text))
    offsets = _offsets(toks)
    bodies = [(b.start, b.end) for b in _js_bodies(item.text)]
    item.uses = (
        frozenset(
            tok.text
            for i, tok in enumerate(toks)
            if tok.kind == "word"
            and not any(a <= offsets[i] < b for a, b in bodies)
            and not ((p := _prev(toks, i)) >= 0 and toks[p].text == ".")
            and not _is_key(toks, i)
        )
        - item.defines
    )


def _is_key(toks: list[web.Tok], i: int) -> bool:
    """``render`` in ``{ render: null }``."""
    before, after = _prev(toks, i), _next_sig(toks, i)
    return (
        before >= 0
        and toks[before].text in ("{", ",")
        and after < len(toks)
        and toks[after].text == ":"
    )


def _js_head(words: list[str]) -> tuple[str | None, str | None]:
    """(what a statement is recognised by when it changed, the call it makes): the
    outermost call with its first argument, or the condition of a block."""
    if not words or words[0] in ("(", "!", "+", "-", "~", "[", "{", ";"):
        return None, None  # an IIFE or a bare block: never taken for another one
    if words[0] in ("try", "do"):
        return words[0], None
    depth = 0
    last = None
    for i, word in enumerate(words):
        if word in ("(", "[", "{"):
            if word == "(" and depth == 0:
                last = i
                if words[0] in ("if", "for", "while", "switch"):
                    break
            depth += 1
        elif word in (")", "]", "}"):
            depth -= 1
    if last is None:
        return None, None
    block = words[0] in ("if", "for", "while", "switch")
    argument: list[str] = []
    depth = 0
    for word in words[last + 1 :]:
        if depth == 0 and (word == ")" or (word == "," and not block)):
            break
        depth += (word in ("(", "[", "{")) - (word in (")", "]", "}"))
        argument.append(word)
    callee = _braces_elided(words[:last])
    head = f"{callee}({_braces_elided(argument)}"
    return head, None if block else callee or None


def _braces_elided(words: list[str]) -> str:
    """``words`` without what stands inside ``{...}``: objects and function bodies."""
    depth = 0
    kept = []
    for word in words:
        if word == "}":
            depth -= 1
        if depth == 0:
            kept.append(word)
        if word == "{":
            depth += 1
    return "".join(kept)


def _js_starts(lines: list[list[web.Tok]]) -> list[int]:
    """Line numbers where a top-level item starts: a declaration, a gap marker or a
    statement after a finished one; comments and blank lines join the next item."""
    starts: list[int] = [0]
    depth = 0
    last_code = ""  # last significant token of the previous code line
    pending: int | None = None  # first comment/blank line in front of the next item
    for number, line in enumerate(lines):
        text = "".join(t.text for t in line)
        code = [t for t in line if t.kind not in ("ws", "nl", "line_comment", "block_comment")]
        if depth == 0:
            gap = bool(text.strip()) and _GAP_JS.match(text.rstrip("\r\n")) is not None
            if gap or (code and (code[0].text in _JS_DECL or last_code in (";", "}", ""))):
                starts.append(pending if pending is not None else number)
                pending = None
                last_code = ";" if gap else last_code
            elif not code:
                pending = number if pending is None else pending
            else:
                pending = None
        for tok in code:
            if tok.kind == "punct" and tok.text in "([{":
                depth += 1
            elif tok.kind == "punct" and tok.text in ")]}":
                depth = max(depth - 1, 0)
        if code:
            last_code = code[-1].text
    return sorted(set(starts))


# A line that ends with one of these, or starts with one of those, goes on
_JS_GOES_ON = frozenset(
    "const let var new typeof await export default async function class extends "  # noqa: SIM905
    "import from of in instanceof else do case delete void yield as".split()
)
_JS_CARRIES_ON = frozenset("?:.&|+-*/=,)]}([{<>%^!`")
_JS_CARRYING_WORDS = frozenset(
    "else catch finally in instanceof of as from extends".split()  # noqa: SIM905
)
_JS_BLOCKS = frozenset({"function", "class", "if", "for", "while", "switch", "try"})


def _js_inserts_semicolon(part: list[str], first: str, following: str) -> bool:
    """Whether the statement read so far (``part``) ends at a line break, the next
    line starting with ``first`` then ``following``, although no ";" says so."""
    opener, last = part[0], part[-1]
    if first == "while":
        return opener != "do"
    negation = first == "!" and following != "="
    prefix = first in "+-" and following == first
    if first in _JS_CARRYING_WORDS or (first[0] in _JS_CARRIES_ON and not negation | prefix):
        return False
    if last in _JS_GOES_ON and part[-2:-1] != ["."]:  # ``options.default`` is a value
        return False
    if opener in ("if", "for", "while") and last == ")" and _closes_last(part):
        return False  # a condition without braces owns the next line
    if last not in _JS_JOINS:
        return True
    return last in "+-" and part[-2:-1] == [last]  # ``i++`` ends a statement


def _closes_last(part: list[str]) -> bool:
    """Whether the first "(" of ``part`` is closed by its last token."""
    depth = 0
    for i, text in enumerate(part):
        depth += {"(": 1, ")": -1}.get(text, 0)
        if text == ")" and not depth:
            return i == len(part) - 1
    return False


def _js_block_ended(part: list[str], following: str) -> bool:
    """Whether ``part`` is a declaration or a block statement that its "}" ended."""
    words = part[:4]
    declares = words[0] in _JS_BLOCKS or (
        words[0] in ("export", "async") and ("function" in words or "class" in words)
    )
    goes_on = following in ("else", "catch", "finally") or (following, words[0]) == ("while", "do")
    return declares and part[-1] == "}" and not goes_on


def _js_statements(text: str) -> list[str]:
    """The statements of ``text``: what a ";", the end of a block or a line break
    (where JavaScript supplies the ";") separates outside brackets."""
    skipped = ("ws", "nl", "line_comment", "block_comment", "shebang")
    toks: list[tuple[str, bool]] = []  # (text, whether a line break comes before)
    broke = False
    for tok in web.lex_js(text):
        if tok.kind in skipped:
            broke = broke or "\n" in tok.text
            continue
        toks.append((tok.text, broke))
        broke = False
    found: list[list[str]] = [[]]
    depth = 0
    for i, (word, new_line) in enumerate(toks):
        part = found[-1]
        following = toks[i + 1][0] if i + 1 < len(toks) else ""
        if depth <= 0 and part:
            ended = _js_block_ended(part, word)
            if ended or (new_line and _js_inserts_semicolon(part, word, following)):
                found.append([])
        if word in "([{":
            depth += 1
        elif word in ")]}":
            depth -= 1
        if word == ";" and depth <= 0:
            found.append([])
        else:
            found[-1].append(word)
    return [" ".join(part) for part in found if part]


def _dropped_neighbour(old: str, new: list[str]) -> str | None:
    """A statement sharing its lines with the first one of ``old`` for which the
    ``new`` texts hold none that acts on the same thing: replacing those lines
    would remove it. A rewritten one (``log(x)`` into ``log(y)``) is not lost."""
    try:
        first, *neighbours = _js_statements(old) or [""]
        have = Counter(_js_subject(s) for text in new for s in _js_statements(text))
    except web.LexError:
        return None
    have[_js_subject(first)] -= 1  # its own replacement
    for statement in neighbours:
        subject = _js_subject(statement)
        if have[subject] <= 0:
            return re.split(r" [(=]", statement, maxsplit=1)[0].replace(" . ", ".")
        have[subject] -= 1
    return None


def _js_subject(statement: str) -> str:
    """What a statement does, to tell a rewritten one from another: the name it
    declares, what it assigns to, the function it calls, the condition it stands
    on. Where in doubt two statements differ: the answer is then refused."""
    words = [word for word in statement.split() if word != "?"]  # ``a?.b`` is ``a.b``
    while words[1:] and words[0] in ("await", "void"):
        del words[0]
    if words[2:] and words[0] in "+-" and words[1] == words[0]:  # ``++n``
        del words[:2]
    if words[2:] and words[-1] in "+-" and words[-2] == words[-1]:  # ``n++``
        del words[-2:]
    head = words[0] if words else ""
    if head in ("(", "!"):  # nothing says what it is about but the whole of it
        return " ".join(words)
    if head in ("const", "let", "var", "function", "class", "async"):
        return " ".join(words[:2])
    if head in ("if", "while", "for", "switch"):
        depth = 0
        for i, word in enumerate(words):
            depth += {"(": 1, ")": -1}.get(word, 0)
            if word == ")" and not depth:
                return " ".join(words[: i + 1])
    end = next((i for i, word in enumerate(words) if word in ("(", "=")), None)
    if end is None:
        return " ".join(words)
    target = words[:end]
    named = words[end] == "(" and words[end + 1 : end + 2] and words[end + 1][0] in "'\"`"
    after = words[end + 2 : end + 4]
    if named and (after[:1] == [","] or after == [")", "."]):  # ``on("click", f)``, ``$("#a").x()``
        target = words[: end + 2]
    while words[end] == "=" and target[1:] and target[-1] in "+-*/%&|^<>":  # ``n += 1``
        del target[-1]
    return " ".join(target)


_IMPORT = re.compile(
    r"import\s+(?:(?P<clause>[^'\";]+?)\s+from\s*)?(?P<quote>['\"])(?P<module>[^'\"]+)(?P=quote)"
    r"\s*(?P<semi>;?)$",
    re.S,
)
_DESTRUCTURE = re.compile(
    r"(?P<kind>const|let|var)\s*\{(?P<names>[^{}]*)\}\s*=\s*(?P<source>[^;]+?)\s*(?P<semi>;?)$",
    re.S,
)
_REQUIRE = re.compile(r"""require\s*\(\s*['"]([^'"]+)['"]\s*\)""")
_DECLARATION = re.compile(r"(?:export\s+(?:default\s+)?)?(?:const|let|class)\s+([\w$]+)")


def _uncommented(text: str) -> str:
    """``text`` without comments (strings are lexed, so ``//`` in a URL stays)."""
    try:
        toks = web.lex_js(text)
    except web.LexError:
        return re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S).strip()
    return "".join(
        " " if t.kind in ("line_comment", "block_comment") else t.text for t in toks
    ).strip()


def _listed(braces: str) -> list[str]:
    return [_norm(part) for part in braces.split(",") if part.strip()]


def _import_parts(clause: str) -> tuple[str, str, list[str]]:
    """(default, namespace, named) of the part between ``import`` and ``from``."""
    named = []
    if "{" in clause:
        clause, rest = clause.split("{", 1)
        named = _listed(rest.rsplit("}", 1)[0])
    pieces = _listed(clause)
    namespace = next((p for p in pieces if p.startswith("*")), "")
    default = next((p for p in pieces if not p.startswith("*")), "")
    return default, namespace, named


def _bound_names(text: str) -> list[str]:
    """The names an import or a destructuring ``const`` binds."""
    code = _uncommented(text)
    imported = _IMPORT.match(code)
    if imported:
        default, namespace, named = _import_parts(imported.group("clause") or "")
        entries = [default, namespace, *named]
    else:
        found = _DESTRUCTURE.match(code)
        entries = _listed(found.group("names")) if found else []
    # ``a as b`` and ``a: b = 1`` bind ``b``
    return [re.split(r"\bas\b|:", e)[-1].split("=")[0].strip(" .*") for e in entries if e]


def _join_js_imports(old: Item, new: Item) -> str:
    """``import { a } from 'm'`` patched with ``import { b } from 'm'`` imports both
    (``const { a } = require('m')`` likewise)."""
    before, after = _uncommented(old.text), _uncommented(new.text)
    lead, rest = _lead(old.text)
    lead += rest[: len(rest) - len(rest.lstrip())]
    a, b = _DESTRUCTURE.match(before), _DESTRUCTURE.match(after)
    if a and b:
        names = _listed(a.group("names"))
        added = [n for n in _listed(b.group("names")) if n not in names]
        if not added:
            return old.text
        joined = ", ".join([*names, *added])
        return f"{lead}{a['kind']} {{ {joined} }} = {a['source']}{a['semi']}\n"
    x, y = _IMPORT.match(before), _IMPORT.match(after)
    if x is None or y is None:
        return old.text if before == after else new.text
    default, namespace, named = _import_parts(x.group("clause") or "")
    other_default, other_namespace, other_named = _import_parts(y.group("clause") or "")
    both = old.text.rstrip("\n") + "\n" + new.text.lstrip("\n")
    if (default and other_default and default != other_default) or (
        namespace != other_namespace and (namespace or other_namespace)
    ):
        return both  # cannot be one statement: two imports of the module
    added = [n for n in other_named if n not in named]
    if not added and (default or not other_default):
        return old.text
    default = default or other_default
    listed = [default] if default else []
    if namespace:
        listed.append(namespace)
    if named or added:
        listed.append("{ " + ", ".join([*named, *added]) + " }")
    quote = x["quote"]
    return f"{lead}import {', '.join(listed)} from {quote}{x['module']}{quote}{x['semi']}\n"


def _declared(items: list[Item]) -> Counter[str]:
    """Names declared by top-level ``const``, ``let``, ``class`` and ``import``."""
    found: Counter[str] = Counter()
    for item in items:
        code = _uncommented(item.text)
        if item.key and item.key.startswith(("import:", "require:", "destr:")):
            found.update(_bound_names(item.text))
        elif declared := _DECLARATION.match(code):
            found[declared.group(1)] += 1
    return found


def _refuse_redeclared(original: list[Item], answer: list[Item], text: str) -> None:
    try:
        merged = _declared(_js_items(text))
    except web.LexError:
        return
    allowed = _declared(original) | _declared(answer)
    for name, count in merged.items():
        if count > 1 and count > allowed[name]:
            raise RestoreError(
                f"the merged file would declare {name!r} twice; ask for the whole file"
            )


def _js_key(text: str) -> tuple[str | None, bool]:  # noqa: PLR0911 - by kind
    code = _uncommented(text)
    imported = re.match(r"import\b[^;]*?['\"]([^'\"]+)['\"]", code, re.S)
    if imported:
        return f"import:{imported.group(1)}", True
    required = _DESTRUCTURE.match(code)
    if required:
        source = required.group("source")
        module = _REQUIRE.fullmatch(source)
        if module:
            return f"require:{module.group(1)}", True
        return f"destr:{_norm(source)}", False
    words = re.findall(r"[\w$*]+|\S", code[:200])
    while words and words[0] in ("export", "async", "default"):
        if words[0] == "default" and (len(words) == 1 or words[1] not in ("function", "class")):
            return "default", False
        words.pop(0)
    if len(words) >= 2 and words[0] in ("function", "function*", "class"):
        name = words[2] if words[1] == "*" and len(words) > 2 else words[1]
        return f"def:{name}", False
    if len(words) >= 2 and words[0] in ("const", "let", "var") and re.match(r"[\w$]+$", words[1]):
        return f"def:{words[1]}", False
    return None, False


def _whole_jsx(original: str, answer: str, partial: bool) -> str:
    """JSX cannot be merged by name: only a complete file can be written."""
    marks = re.compile(r"/\*\s*\.\.\.|//\s*\.\.\.")
    if partial or len(marks.findall(answer)) > len(marks.findall(original)):
        raise RestoreError(
            "JSX cannot be merged: ask for the whole file as '## File:', with nothing left out"
        )
    return answer


def restore_js(
    original: str | None,
    answer: str,
    report: Report,
    views: list[str] | None = None,
    partial: bool = False,
    *,
    whole: bool = False,
) -> str:
    try:
        ans_items = _js_items(answer)
    except web.JsxError:
        return _whole_jsx(original or "", answer, partial)
    except web.LexError as exc:
        raise RestoreError(f"the answer cannot be read as JavaScript: {exc}") from None
    for item in ans_items if partial else ():
        if not item.gap and (alone := _js_method_alone(item.text)):
            raise RestoreError(f"`{alone}` is sent without its class: send the whole class")
    text = answer
    originals: list[_JsBody] = []
    if original is not None:
        try:
            orig_items = _js_items(original)
            originals = _js_bodies(original)
        except web.LexError:
            orig_items = []
        index = _index(views or [original], _js_items)

        def combine(old: Item, new: Item) -> str:
            if _seen(index, (), new):
                return old.text
            if dropped := _dropped_neighbour(old.text, [item.text for item in ans_items]):
                raise RestoreError(
                    f"`{dropped}` shares its line with code the answer replaces, and would "
                    "be removed with it: send the whole line"
                )
            # unlike Python, a JavaScript class is replaced whole, not member by member
            had = _js_members(old.text) if partial else None
            if had and (lost := sorted(had - (_js_members(new.text) or set()))):
                raise RestoreError(
                    f"the answer's class lacks {', '.join(lost)}: "
                    "a JavaScript class is replaced whole, send all its members"
                )
            bindings = old.key is not None and old.key.startswith(("import:", "require:", "destr:"))
            if (partial or whole) and bindings and new.key == old.key:
                return _join_js_imports(old, new)
            return new.text

        if orig_items:
            merged = merge_items(
                orig_items, ans_items, report, combine, partial=partial, whole=whole
            )
            text = (
                merged
                if merged is not None
                else whole_items(orig_items, ans_items, report, combine)
            )
            _refuse_redeclared(orig_items, ans_items, text)
    return _fill_js_stubs((original or "", originals), text, _js_bodies(text), report, original)


# ------------------------------------------------------------------ HTML


@dataclass(frozen=True)
class _Element:
    name: str
    attrs: str
    start: int
    end: int  # after the closing tag (or the start tag of a void element)
    depth: int


def _html_elements(src: str) -> list[_Element]:
    masked = list(src)
    for match in re.finditer(r"(<(script|style)\b[^>]*>)(.*?)(</\2\s*>)", src, re.I | re.S):
        for k in range(match.start(3), match.end(3)):
            masked[k] = " "
    for match in re.finditer(r"<!--.*?-->", src, re.S):
        for k in range(match.start(), match.end()):
            masked[k] = " "
    text = "".join(masked)
    elements: list[_Element] = []
    stack: list[tuple[str, str, int]] = []
    for match in re.finditer(r"<(/?)([a-zA-Z][\w:-]*)\b([^<>]*?)(/?)>", text):
        slash, name, attrs, self_closing = match.groups()
        name = name.lower()
        if slash:
            for k in range(len(stack) - 1, -1, -1):
                if stack[k][0] == name:
                    open_name, open_attrs, open_start = stack[k]
                    del stack[k:]
                    elements.append(_Element(open_name, open_attrs, open_start, match.end(), k))
                    break
        elif self_closing or name in indent._VOID:
            elements.append(_Element(name, attrs, match.start(), match.end(), len(stack)))
        else:
            stack.append((name, attrs, match.start()))
    return sorted(elements, key=lambda e: e.start)


def _attr(attrs: str, name: str) -> str | None:
    found = re.search(rf"""\b{name}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", attrs, re.I)
    if not found:
        return None
    return next(group for group in found.groups() if group is not None)


def _html_top(src: str) -> list[tuple[str, _Element | None, str]]:
    """Top-level nodes of an answer fragment: (text, element or None, kind)."""
    elements = [e for e in _html_elements(src) if e.depth == 0]
    nodes: list[tuple[str, _Element | None, str]] = []
    pos = 0
    for element in elements:
        between = src[pos : element.start]
        for comment in re.finditer(r"<!--.*?-->", between, re.S):
            kind = "gap" if _GAP_HTML.match(comment.group(0)) else "comment"
            nodes.append((comment.group(0), None, kind))
        nodes.append((src[element.start : element.end], element, "element"))
        pos = element.end
    for comment in re.finditer(r"<!--.*?-->", src[pos:], re.S):
        kind = "gap" if _GAP_HTML.match(comment.group(0)) else "comment"
        nodes.append((comment.group(0), None, kind))
    return nodes


def _line_indent(src: str, pos: int) -> str:
    start = src.rfind("\n", 0, pos) + 1
    line = src[start:pos]
    return line[: len(line) - len(line.lstrip(" \t"))]


def _place(fragment: str, pad: str) -> str:
    lines = fragment.strip("\n").split("\n")
    base = min((len(line) - len(line.lstrip(" ")) for line in lines[1:] if line.strip()), default=0)
    first = lines[0].lstrip(" ")
    rest = [
        pad + line[min(base, len(line) - len(line.lstrip(" "))) :] if line.strip() else line
        for line in lines[1:]
    ]
    return "\n".join([first, *rest])


def restore_html(
    original: str | None,
    answer: str,
    report: Report,
    views: list[str] | None = None,
    partial: bool = False,  # "## Patch:": merged by element, never the new file
    *,
    whole: bool = False,
) -> str:
    text = answer
    if original is not None:
        full_page = re.search(r"<html\b|<!doctype", answer, re.I) is not None
        whole_orig = re.search(r"<html\b|<!doctype", original, re.I) is not None
        nodes = _html_top(answer)
        gap = any(kind == "gap" for _, _, kind in nodes)
        if gap or ((partial or whole_orig) and not full_page):
            text = _merge_html(original, nodes, report)
    source = original or ""
    text = _fill_js_stubs(
        (source, _script_bodies(source)), text, _script_bodies(text), report, None
    )
    return _unchanged_styles(source, text, views or [])


# the first alternative takes a script whole, so a "<style>" in its text is not one
_STYLE_BLOCK = re.compile(
    r"<script\b.*?</script\s*>|(<style\b[^>]*>)(.*?)(</style\s*>)", re.I | re.S
)


def _style_blocks(page: str) -> list[re.Match[str]]:
    return [block for block in _STYLE_BLOCK.finditer(page) if block.group(2) is not None]


def _tight_css(css: str) -> str:
    """``css`` without the layout: not the spaces that separate selectors."""
    return re.sub(r" ?([{};:,]) ?", r"\1", _squeezed(css))


def _unchanged_styles(original: str, text: str, views: list[str]) -> str:
    """``text`` with every ``<style>`` that is just as a view showed it given the
    file's own rules back: the views drop declarations and comments."""
    old = _style_blocks(original)
    seen = [_style_blocks(view) for view in views]
    edits: list[tuple[int, int, str]] = []
    for number, (block, mine) in enumerate(zip(_style_blocks(text), old, strict=False)):
        css = _tight_css(block.group(2))
        if any(
            len(blocks) == len(old) and _tight_css(blocks[number].group(2)) == css
            for blocks in seen
        ):
            edits.append((block.start(2), block.end(2), mine.group(2)))
    for start, end, css in reversed(edits):
        text = text[:start] + css + text[end:]
    return text


def _script_bodies(src: str) -> list[_JsBody]:
    """The function bodies of every inline script, with offsets in the page."""
    found: list[_JsBody] = []
    for match in _running_scripts(src):
        with contextlib.suppress(web.LexError):  # an unreadable script is left alone
            found += _js_bodies(match.group(2), match.start(2))
    return found


def _running_scripts(page: str) -> Iterator[re.Match[str]]:
    """The inline scripts of ``page`` that a browser runs: group 2 is the code."""
    pattern = r"<!--.*?-->|<script\b([^>]*)>(.*?)</script\s*>"
    for match in re.finditer(pattern, page, re.I | re.S):
        attrs = match.group(1)
        if attrs is None or re.search(r"(?<![\w-])src\s*=", attrs, re.I):
            continue
        kind = re.search(r"""(?<![\w-])type\s*=\s*["']?([^"'\s>]*)""", attrs, re.I)
        if kind is None or kind.group(1).lower() in web._SCRIPT_TYPES:
            yield match


def _html_target(
    original: str, elements: list[_Element], text: str, element: _Element
) -> _Element | None:
    """The element of the original an answer element stands for, if any."""
    ident = _attr(element.attrs, "id")
    if ident is not None:
        same_id = [e for e in elements if _attr(e.attrs, "id") == ident]
        if same_id:
            return same_id[0]
    same_tag = [e for e in elements if e.name == element.name]
    if element.name == "script" and (_attr(element.attrs, "type") or "").lower() == "importmap":
        maps = [e for e in same_tag if (_attr(e.attrs, "type") or "").lower() == "importmap"]
        if len(maps) == 1:  # a page has one
            return maps[0]
    unique = element.name in _UNIQUE_TAGS and len(same_tag) == 1
    if unique and (ident is None or _attr(same_tag[0].attrs, "id") in (None, ident)):
        return same_tag[0]
    if element.name != "script":
        return None
    src_attr = _attr(element.attrs, "src")
    for candidate in same_tag:
        same_src = src_attr is not None and _attr(candidate.attrs, "src") == src_attr
        if same_src or _norm(original[candidate.start : candidate.end]) == _norm(text):
            return candidate
    return None


def _script_parts(src: str) -> tuple[str, str, str] | None:
    """(start tag, code, end tag) of one inline ``<script>`` element."""
    found = re.match(r"\s*(<script\b(?![^>]*\bsrc=)[^>]*>)(.*)(</script\s*>)\s*$", src, re.I | re.S)
    return None if found is None else (found.group(1), found.group(2), found.group(3))


def _is_javascript(element: _Element) -> bool:
    """Not JSON, a template or an import map."""
    kind = (_attr(element.attrs, "type") or "").lower()
    return kind in ("", "module", "text/javascript", "application/javascript")


def _inline_target(
    original: str, elements: list[_Element], element: _Element, code: str
) -> _Element | None:
    """The inline script of the page a new version of one belongs in: the only one of
    its type, or the only one that declares a name the new code declares."""
    kind = (_attr(element.attrs, "type") or "").lower()
    inline = [
        e
        for e in elements
        if e.name == "script"
        and _attr(e.attrs, "src") is None
        and (_attr(e.attrs, "type") or "").lower() == kind
        and _attr(element.attrs, "id") in (None, _attr(e.attrs, "id"))
    ]
    if len(inline) <= 1:
        return inline[0] if inline else None
    try:
        wanted = set(_declared(_js_items(code))) | {b.name for b in _js_bodies(code)}
        sharing = []
        for candidate in inline:
            parts = _script_parts(original[candidate.start : candidate.end])
            if parts is None:
                continue
            names = set(_declared(_js_items(parts[1]))) | {b.name for b in _js_bodies(parts[1])}
            if wanted & names:
                sharing.append(candidate)
    except web.LexError:
        return None
    return sharing[0] if len(sharing) == 1 else None


def _loses_members(before: list[Item], after: list[Item]) -> bool:
    """Whether a class or object declared again has fewer members than it had."""
    members = {item.key: _js_members(item.text) or set() for item in after if item.key}
    return any(
        item.key in members and (_js_members(item.text) or set()) - members[item.key]
        for item in before
    )


def _rewrites(old: str, new: str) -> bool:
    """Whether ``new`` is the whole script written again, leaving nothing of ``old``
    out: it declares every name of it (so it could not stand beside it) and holds
    every other statement, unchanged or as the same call."""
    if "/* ..." in new or "// ..." in new:
        return False
    try:
        before, after = _js_items(old), _js_items(new)
    except web.LexError:
        return False
    names = frozenset().union(*(item.defines for item in before))
    declared = names <= frozenset().union(*(item.defines for item in after))
    texts = [item.text for item in after]
    dropped = any(_dropped_neighbour(item.text, texts) for item in before)
    if not names or not declared or dropped or _loses_members(before, after):
        return False
    keys = {item.key for item in after if item.key}
    codes = {item.code for item in after if item.code}
    heads = Counter(item.head for item in after if item.head)

    for item in before:
        if item.gap or item.defines or not item.text.strip():
            continue
        if item.key:
            if item.key not in keys:
                return False
        elif item.code not in codes:
            if not (item.head and heads[item.head]):
                return False
            heads[item.head] -= 1
    return True


def _merge_script(original: str, fragment: str, report: Report) -> str | None:
    """The new text of the inline script element ``original`` with the statements of
    ``fragment`` merged in by name, or ``None`` if either cannot be read."""
    old, new = _script_parts(original), _script_parts(fragment)
    if old is None or new is None:
        return None
    rows = [r for r in old[1].split("\n") if r.strip()]
    pad = min((len(r) - len(r.lstrip(" ")) for r in rows), default=0)
    fresh = new[1].strip("\n").split("\n")
    base = min((len(r) - len(r.lstrip(" ")) for r in fresh if r.strip()), default=0)
    code = "".join(" " * pad + r[base:] + "\n" if r.strip() else "\n" for r in fresh)
    head, _, closing = old[1].rpartition("\n")
    if not closing.strip():  # the indentation in front of </script>
        body, tail = head + "\n", closing
    else:
        body, tail = old[1], ""
    if _rewrites(old[1], new[1]):
        report.replaced += 1
        return old[0] + "\n" + code + tail + old[2]
    scratch = Report(report.path)
    try:
        merged = restore_js(body, code, scratch, partial=True)
    except RestoreError:
        return None
    report.replaced += scratch.replaced
    report.inserted += scratch.inserted
    report.bodies += scratch.bodies
    report.unresolved += scratch.unresolved
    return old[0] + merged.rstrip("\n") + "\n" + tail + old[2]


def _html_insert(original: str, element: _Element, last_end: int | None) -> tuple[int, str]:
    """(position, indentation) for a new element: scripts before ``</body>``, head
    tags before ``</head>``, anything else after the last element it followed."""
    if element.name != "script" and element.name not in _HEAD_TAGS and last_end is not None:
        return last_end, ""
    tag = "head" if element.name in _HEAD_TAGS else "body"
    found = re.search(rf"</{tag}\s*>", original, re.I)
    where = found.start() if found else len(original)
    return original.rfind("\n", 0, where) + 1, _line_indent(original, where) + "  "


def _script_target(
    original: str, elements: list[_Element], text: str, element: _Element
) -> tuple[_Element | None, tuple[str, str, str] | None]:
    """The page's element ``element`` stands for, and the parts of ``text`` when it
    is an inline script to be merged into it rather than replace it."""
    target = _html_target(original, elements, text, element)
    if element.name != "script" or not _is_javascript(element):
        return target, None
    script = _script_parts(text)
    if script is None:
        return target, None
    if target is None:
        return _inline_target(original, elements, element, script[1]), script
    if _script_parts(original[target.start : target.end]) is None:
        return target, None  # the page's element holds no code: replaced whole
    return target, script


def _merge_html(
    original: str, nodes: list[tuple[str, _Element | None, str]], report: Report
) -> str:
    elements = _html_elements(original)
    changes: list[tuple[int, int, str]] = []
    last_end: int | None = None
    replaced: list[tuple[int, int]] = []
    for text, element, kind in nodes:
        if kind != "element" or element is None:
            continue
        target, script = _script_target(original, elements, text, element)
        if target is not None and any(a <= target.start < b for a, b in replaced):
            continue  # inside an element the answer already gave in full
        if target is not None and script is not None:
            merged = _merge_script(original[target.start : target.end], text, report)
            if merged is not None:
                replaced.append((target.start, target.end))
                changes.append((target.start, target.end, merged))
                last_end = target.end
                continue
            raise RestoreError(
                "the inline script cannot be merged with the page's; ask for the whole file"
            )
        if target is not None:
            replaced.append((target.start, target.end))
            new = _place(text, _line_indent(original, target.start))
            report.replaced += _norm(new) != _norm(original[target.start : target.end])
            changes.append((target.start, target.end, new))
            last_end = target.end
            continue
        report.inserted += 1
        position, pad = _html_insert(original, element, last_end)
        if pad:
            changes.append((position, position, pad + _place(text, pad) + "\n"))
        else:
            pad = _line_indent(original, position)
            changes.append((position, position, "\n" + pad + _place(text, pad)))
    report.kept += 1  # everything the fragment does not mention
    # Replacements first by position, the outermost of overlapping ones wins.
    out: list[str] = []
    pos = 0
    for start, end, replacement in sorted(changes, key=lambda c: (c[0], -c[1])):
        if start < pos:
            continue
        out += [original[pos:start], replacement]
        pos = end
    out.append(original[pos:])
    return "".join(out)


# ------------------------------------------------------------------ CSS


def _css_items(src: str) -> list[Item]:
    items: list[Item] = []
    depth = 0
    pos = 0
    current = 0
    for kind, text in web._lex_css(src):
        end = pos + len(text)
        if kind == "punct" and text == "{":
            depth += 1
        elif kind == "punct" and text == "}":
            depth -= 1
            if depth == 0:
                items.append(_css_item(src[current:end], current, src))
                current = end
        elif kind == "punct" and text == ";" and depth == 0:
            items.append(_css_item(src[current:end], current, src))
            current = end
        elif kind == "comment" and depth == 0 and _norm(text).startswith("/* ..."):
            gap_end = end
            items.append(Item(None, src[current:gap_end], True))
            current = gap_end
        pos = end
    if current < len(src):
        if items:
            items[-1].text += src[current:]
        elif src[current:].strip():
            items.append(Item(None, src[current:]))
    return items


def _css_item(text: str, _start: int, _src: str) -> Item:
    code = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    prelude = code.split("{", 1)[0] if "{" in code else code
    name = re.sub(r"\s*([>,+~])\s*", r"\1", _norm(prelude))
    # ``(max-width: 600px)`` as minified views write it; ``a :hover`` stays apart
    name = re.sub(r"\([^()]*\)", lambda m: re.sub(r"\s*:\s*", ":", m.group()), name)
    return Item("rule:" + name, text, False, prelude.strip().startswith("@import"))


def restore_css(
    original: str | None,
    answer: str,
    report: Report,
    views: list[str] | None = None,
    partial: bool = False,
    *,
    whole: bool = False,
) -> str:
    if original is None:
        return answer
    index = _index(views or [original], _css_items)
    try:
        orig_items = _css_items(original)
        ans_items = _css_items(answer)
    except web.LexError as exc:
        raise RestoreError(f"the answer cannot be read as CSS: {exc}") from None

    def body(item: Item) -> str:
        code = re.sub(r"/\*.*?\*/", "", item.text, flags=re.S)
        return _norm(code.split("{", 1)[1].rsplit("}", 1)[0]) if "{" in code else "x"

    def combine(old: Item, new: Item) -> str:
        if _seen(index, (), new):
            return old.text
        if body(new) == "" and body(old) != "":
            report.bodies += 1
            return old.text
        if partial and _lost_rules(old.text, new.text):  # merged rule by rule instead
            lead, rule = _lead(new.text)
            return lead + _css_overlay(_lead(old.text)[1], rule)
        return new.text

    merged = merge_items(orig_items, ans_items, report, combine, partial=partial)
    return merged if merged is not None else whole_items(orig_items, ans_items, report, combine)


def _css_split(rule: str) -> tuple[str, str, str]:
    """(what stands before the block with its ``{``, the block, ``}`` and after)."""
    head, brace, rest = rule.partition("{")
    body, close, tail = rest.rpartition("}")
    return head + brace, body, close + tail


def _declarations(body: str) -> list[str]:
    """``prop: value`` of a flat rule body."""
    found: list[str] = []
    current: list[str] = []
    depth = 0
    for kind, text in web._lex_css(body):
        if kind == "comment":
            continue
        if kind == "punct" and text in "()":
            depth += 1 if text == "(" else -1
        if kind == "punct" and text == ";" and depth <= 0:
            found.append("".join(current))
            current = []
        else:
            current.append(text)
    found.append("".join(current))
    return [_norm(d) for d in found if d.strip()]


def _property(declaration: str) -> str:
    return declaration.split(":", 1)[0].strip()


def _css_unseen(shown: str, original: str) -> bool:
    """Whether the view ``shown`` of a rule left out some of ``original``."""
    _, short, _ = _css_split(shown)
    _, full, _ = _css_split(original)
    if _has_block(full):
        inner = {i.key: i for i in _css_items(short)}
        return any(
            item.key not in inner or _css_unseen(inner[item.key].text, item.text)
            for item in _css_items(full)
        )
    seen = {_squeezed(d).replace(" ", "") for d in _declarations(short)}
    return any(_squeezed(d).replace(" ", "") not in seen for d in _declarations(full))


def _css_overlay(old: str, new: str) -> str:
    """``old`` with the declarations of ``new`` on top: what only ``old`` has stays."""
    head, body, tail = _css_split(old)
    _, changed, _ = _css_split(new)
    if _has_block(body):  # @media and friends: rule by rule
        theirs = {i.key: i.text for i in _css_items(changed) if i.key}
        items = _css_items(body)
        pieces = [
            _css_overlay(i.text, theirs.pop(i.key)) if i.key in theirs else i.text for i in items
        ]
        added = "".join("\n  " + t.strip() for t in theirs.values())
        inner = "".join(pieces)
        if added:
            inner = inner.rstrip() + added + ("\n" if "\n" in body else " ")
        return head + inner + tail
    mine = _declarations(body)
    fresh = _declarations(changed)
    names = {_property(d) for d in fresh}
    kept = [d for d in mine if _property(d) not in names]
    merged = [*kept, *fresh]
    if "\n" not in body:
        return f"{head} {'; '.join(merged)}; {tail}"
    lines = body.split("\n")
    pad = next((line[: len(line) - len(line.lstrip())] for line in lines if line.strip()), "  ")
    closing = lines[-1] if not lines[-1].strip() else ""
    return head + "".join(f"\n{pad}{d};" for d in merged) + "\n" + closing + tail


def _reject_css(original: str, text: str, shown: str, report: Report) -> str:
    """A rule the view showed empty or cut may have properties the model does not
    know: its version is laid over the file's instead of replacing it."""
    try:
        views = _css_by_key(shown)
        originals = _css_by_key(original)
        items = _css_items(text)
    except web.LexError as exc:
        raise RestoreError(f"the answer cannot be read as CSS: {exc}") from None
    # The file's rules that are not in the merged text as they were: the replaced ones.
    left = {key: list(range(len(group))) for key, group in originals.items()}
    changed = []
    for n, item in enumerate(items):
        key = item.key or ""
        same = next(
            (i for i in left.get(key, []) if _squeezed(originals[key][i]) == _squeezed(item.text)),
            None,
        )
        if same is None:
            changed.append(n)
        else:
            left[key].remove(same)
    pieces = [item.text for item in items]
    for n in changed:
        key = items[n].key or ""
        if not left.get(key):
            continue  # a rule the answer adds
        i = left[key].pop(0)
        old, piece = originals[key][i], pieces[n]
        view = views.get(key, [])
        if i < len(view) and "{" in old and "{" in piece and _css_unseen(view[i], old):
            lead, _ = _lead(piece)
            pieces[n] = lead + _css_overlay(_lead(old)[1], _lead(piece)[1])
            report.overlaid += 1
    return "".join(pieces)


def _css_by_key(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = defaultdict(list)
    for item in _css_items(text):
        found[item.key or ""].append(item.text)
    return found


def _lost_rules(old: str, new: str) -> bool:
    """Whether a rule inside the block of ``old`` (``@media``) is not in ``new``."""
    before, after = _css_split(old)[1], _css_split(new)[1]
    if not _has_block(before):
        return False
    kept = _css_by_key(after)
    return any(key and key not in kept for key in _css_by_key(before))


def _has_block(body: str) -> bool:
    """Whether a rule body holds rules (``@media``), not just ``{`` in a string."""
    return any(kind == "punct" and text == "{" for kind, text in web._lex_css(body))


# ------------------------------------------------------------------ fragments


def is_fragment(block: str, path: str) -> bool:
    """A patch block of lines from inside a function: Python or JavaScript whose
    first line is indented (top-level definitions start at the left edge)."""
    if indent.kind_of(path) not in ("python", "js"):
        return False
    first = next((line for line in block.splitlines() if line.strip()), "")
    return first[:1] in (" ", "\t")


def _width(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def add_lines(original: str, block: str, path: str) -> str:
    """:func:`insert_fragment`, checked. Lines are only added, so a definition the
    file already has is accepted only if it comes out exactly as sent: a changed or
    cut-down one would leave the old code beside the new. Nothing is guessed."""
    python = indent.kind_of(path) == "python"
    known = _python_redefined(original, block) if python else _js_redefined(original, block)
    try:
        merged = insert_fragment(original, block)
    except RestoreError:
        if not known:
            raise
        merged = None
    if merged is not None:
        if python:
            if not known or _python_as_sent(original, block, merged, known):
                return merged
        elif _js_as_sent(original, block, merged, known):
            return merged
    name = f"`{known[0]}` is already in the file and " if known else ""
    raise RestoreError(
        f"{name}these indented lines cannot be added without breaking the code: send "
        "the whole definition, a method under its `class Name:` line"
    )


_PY_DEF = re.compile(r"^\s*(?:async\s+)?def\s+(\w+)", re.M)


def _doc_words(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str] | None:
    doc = ast.get_docstring(func)
    return None if doc is None else doc.split()


def _python_named(tree: ast.AST, name: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    return [n for n in ast.walk(tree) if isinstance(n, kinds) and n.name == name]


def _python_redefined(original: str, block: str) -> list[str]:
    """The functions ``block`` defines that the file already has."""
    try:
        tree = ast.parse(original)
    except SyntaxError:
        return []
    return [name for name in _PY_DEF.findall(block) if _python_named(tree, name)]


def _python_as_sent(original: str, block: str, merged: str, known: list[str]) -> bool:
    """Whether each function of ``known`` stands in ``merged`` as ``block`` has it,
    with no other of that name changed."""
    try:
        sent = ast.parse("if 1:\n" + block)
        old = ast.parse(original)
        new = ast.parse(merged)
    except SyntaxError:
        return False

    def same(wanted: ast.FunctionDef | ast.AsyncFunctionDef, got: ast.AST) -> bool:
        assert isinstance(got, (ast.FunctionDef, ast.AsyncFunctionDef))
        wanted, got = copy.copy(wanted), copy.copy(got)
        if not wanted.decorator_list:  # not repeating them keeps the file's
            got.decorator_list = []
        # so does leaving the docstring out, and only its words count
        ours, theirs = _doc_words(wanted), _doc_words(got)
        if theirs is not None and (ours is None or ours == theirs):
            got.body = got.body[1:] or got.body
            wanted.body = wanted.body if ours is None else wanted.body[1:] or wanted.body
        return ast.dump(wanted) == ast.dump(got)

    for name in known:
        wanted = _python_named(sent, name)
        before = {ast.dump(n) for n in _python_named(old, name)}
        after = _python_named(new, name)
        if not wanted or not all(any(same(w, a) for a in after) for w in wanted):
            return False
        if not all(ast.dump(a) in before or any(same(w, a) for w in wanted) for a in after):
            return False
    return True


def _js_text(code: str, body: _JsBody) -> str:
    skip = ("ws", "nl", "line_comment", "block_comment")
    return " ".join(t.text for t in web.lex_js(code[body.start : body.end]) if t.kind not in skip)


def _js_balanced(code: str) -> bool:
    braces = [t.text for t in web.lex_js(code) if t.kind == "punct" and t.text in "{}"]
    return braces.count("{") == braces.count("}")


def _js_redefined(original: str, block: str) -> list[str]:
    """The functions and methods ``block`` holds whole that the file already has."""
    try:
        known = {body.name for body in _js_bodies(original)}
        return [body.name for body in _js_bodies(block) if body.name in known]
    except web.LexError:
        return []


def _js_as_sent(original: str, block: str, merged: str, known: list[str]) -> bool:
    try:
        if _js_balanced(original) and not _js_balanced(merged):
            return False
        sent, old, new = _js_bodies(block), _js_bodies(original), _js_bodies(merged)
        for name in known:
            wanted = {_js_text(block, b) for b in sent if b.name == name}
            before = {_js_text(original, b) for b in old if b.name == name}
            after = {_js_text(merged, b) for b in new if b.name == name}
            if not wanted <= after or not after <= before | wanted:
                return False
    except web.LexError:
        return False
    return True


_JS_JOINS = frozenset("=+-*/?:&|,.<>!%^~")  # a line ending so goes on in the next


def _js_method_alone(text: str) -> str | None:
    """``name`` when the statement is ``name(...) {``: a method without its class.

    ``#name``, ``"name"`` and ``[computed]`` names count too. ``name(...)`` with ``{``
    on the next line does not: at the top level that is a call and then a block.
    """
    toks = [t for t in web.lex_js(text) if t.kind not in ("ws", "line_comment", "block_comment")]
    while toks and toks[0].kind == "nl":
        toks = toks[1:]
    while len(toks) > 1 and (
        toks[0].text == "*"
        or (toks[0].text in ("static", "async", "get", "set") and toks[1].text != "(")
    ):
        toks = toks[1:]
    if not toks:
        return None
    end = 0  # the last token of the name
    if toks[0].text == "[":
        end = web._matching_after(toks, -1, "[", "]") or 0
    elif toks[0].text == "#" and len(toks) > 1:
        end = 1
    if end + 1 >= len(toks) or toks[end + 1].text != "(":
        return None
    close = web._matching_after(toks, end, "(", ")")
    if close is None or close + 1 >= len(toks) or toks[close + 1].text != "{":
        return None
    named = toks[0].text == "[" or toks[0].kind == "string" or toks[end].kind == "word"
    name = "".join(t.text for t in toks[: end + 1])
    return name if named and name not in _NOT_METHODS and name != "function" else None


def _js_member_name(toks: list[web.Tok], i: int) -> str | None:
    """The member starting at ``toks[i]``: ``static x``, ``get x``, ``set x`` apart."""
    words: list[str] = []
    while i + 1 < len(toks):
        tok, after = toks[i], toks[i + 1]
        modifier = tok.text in ("static", "get", "set", "async") and (
            after.kind == "word" or after.text in ("*", "#", "[")
        )
        if not modifier and tok.text not in ("*", "#"):
            break
        if tok.text in ("static", "get", "set"):
            words.append(tok.text)
        i += 1
    if toks[i].text == "[":  # ``[Symbol.iterator]()``
        rest = [t.text for t in toks[i:]]
        return " ".join([*words, *rest[: rest.index("]") + 1]]) if "]" in rest else None
    follows = toks[i + 1] if i + 1 < len(toks) else None
    named = follows is None or follows.kind == "nl" or follows.text in ("(", "=", ";", "}")
    return " ".join([*words, toks[i].text]) if toks[i].kind == "word" and named else None


def _js_members(text: str) -> set[str] | None:
    """The methods and fields a class statement declares; ``None``: not a class."""
    toks = [t for t in web.lex_js(text) if t.kind not in ("ws", "line_comment", "block_comment")]
    words = [t.text for t in toks if t.kind != "nl"]
    while words[:1] in (["export"], ["default"]):
        words = words[1:]
    if words[:1] in (["const"], ["let"], ["var"]):
        words = words[3:]  # ``const View = class {``
    if words[:1] != ["class"]:
        return None
    found: set[str] = set()
    depth = 0
    starts = False  # whether a member may start here
    previous = last = ""
    for i, tok in enumerate(toks):
        if tok.kind == "nl":
            joins = last in _JS_JOINS and not (last in ("+", "-") and previous == last)
            starts = starts or (depth == 1 and not joins)
            continue
        previous, last = last, tok.text
        if starts and depth == 1 and tok.text not in (";", "}"):
            starts = False
            if name := _js_member_name(toks, i):
                found.add(name)
        if tok.kind != "punct":
            continue
        if tok.text in ("{", "(", "["):
            depth += 1
            starts = depth == 1 and tok.text == "{"
        elif tok.text in ("}", ")", "]"):
            depth -= 1
            starts = depth == 1 and tok.text == "}" and previous != "="
        elif tok.text == ";":
            starts = depth == 1
    return found


def insert_fragment(original: str, block: str) -> str:
    """Put the new lines of ``block`` into ``original`` next to the lines it
    shares with it (anchors), as models write "add these lines here":

        app.include_router(health.router)     <- already in the file: anchor
        app.include_router(auth.router)       <- new, goes after the anchor

    An anchor must occur exactly once in the file. New lines keep their depth
    relative to the anchor, in the file's own indentation step.
    """
    lines = original.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    where: dict[str, list[int]] = defaultdict(list)
    for number, line in enumerate(lines):
        where[line.strip()].append(number)
    rows = [line for line in block.splitlines() if line.strip()]
    anchors = {
        k: where[row.strip()][0] for k, row in enumerate(rows) if len(where[row.strip()]) == 1
    }
    if not anchors:
        raise RestoreError("no line of the patch block matches the file, so it has no place")
    _align_context(lines, rows, anchors)
    widths = sorted({_width(row) for row in rows} | {_width(lines[i]) for i in anchors.values()})
    step = min((b - a for a, b in itertools.pairwise(widths) if b > a), default=1)
    unit = indent.detect_unit(original, "python") or step
    inserts: dict[int, list[str]] = defaultdict(list)  # after original line number
    for k, row in enumerate(rows):
        if k in anchors:
            continue
        before = [j for j in anchors if j < k]
        after = [j for j in anchors if j > k]
        anchor = max(before) if before else min(after)
        line_no = anchors[anchor] if before else anchors[anchor] - 1
        depth = round((_width(row) - _width(rows[anchor])) / step)
        pad = max(_width(lines[anchors[anchor]]) + depth * unit, 0)
        inserts[line_no].append(" " * pad + row.strip() + "\n")
    out = list(inserts.get(-1, []))
    for number, line in enumerate(lines):
        out.append(line)
        out += inserts.get(number, [])
    return "".join(out)


def _align_context(lines: list[str], rows: list[str], anchors: dict[int, int]) -> None:
    """Rows that repeat lines of the same definition, in order around the anchors and
    at the same depth, are context too (``save()`` stands in many functions)."""
    low, high = _enclosing(lines, anchors.values())
    window = [n for n in range(low, high + 1) if lines[n].strip()]
    matcher = difflib.SequenceMatcher(
        None, [lines[n].strip() for n in window], [row.strip() for row in rows], autojunk=False
    )
    fixed = list(anchors.items())
    for a, b, size in matcher.get_matching_blocks():
        for offset in range(size):
            row, line = b + offset, window[a + offset]
            at, anchor = min(fixed, key=lambda pair: abs(pair[1] - line))
            deeper = _width(rows[row]) - _width(rows[at])
            in_order = all((row < k) == (line < m) for k, m in fixed if k != row)
            if in_order and _sign(deeper) == _sign(_width(lines[line]) - _width(lines[anchor])):
                anchors.setdefault(row, line)


_DEFINITION_LINE = re.compile(
    r"\s*((export\s+)?(default\s+)?(async\s+)?(def|class|function)\b"
    # a JavaScript method: ``name(a, b) {``
    r"|((static|async|get|set)\s+)*(?!(if|for|while|switch|catch|with)\b)[\w$#]+\s*\([^)]*\)\s*\{)"
)


def _sign(number: int) -> int:
    return (number > 0) - (number < 0)


def _enclosing(lines: list[str], anchored: Iterable[int]) -> tuple[int, int]:
    """The first and last line of the definition holding the anchored lines, or of
    the top-level block when none does."""
    marks = list(anchored)
    first, last = min(marks), max(marks)
    width = min(_width(lines[n]) for n in marks)
    for start in range(first, -1, -1):
        if _DEFINITION_LINE.match(lines[start]) and (
            _width(lines[start]) < width or start == first
        ):
            end = start
            while end + 1 < len(lines) and (
                not lines[end + 1].strip() or _width(lines[end + 1]) > _width(lines[start])
            ):
                end += 1
            if end >= last:  # not one that ended before the anchored lines
                return start, end
    while first > 0 and (not lines[first].strip() or _width(lines[first])):
        first -= 1
    while last + 1 < len(lines) and (not lines[last + 1].strip() or _width(lines[last + 1])):
        last += 1
    return first, last


# ------------------------------------------------------------------ gaps left behind


def _gap_lines(text: str, kind: str | None) -> Counter[str]:
    """The lines of ``text`` that only say something was left out."""
    if kind == "python":
        return Counter(line.strip() for line in _comment_lines(text) if _LEFT_OUT.match(line))
    # ``{/* ... */}`` blocks are counted apart (see :func:`_refuse_leftover_gaps`).
    text = _EMPTY_STUB.sub("{}", text)
    found = Counter(line.strip() for line in text.splitlines() if _LEFT_OUT.match(line))
    if kind == "html":
        found.update(
            comment for comment in _GAP_COMMENT.findall(text) if found[comment.strip()] == 0
        )
    return found


def _comment_lines(text: str) -> list[str]:
    """The lines of Python code that hold only a comment: ``# ...`` inside a string
    is text."""
    try:
        return [
            tok.line
            for tok in tokenize.generate_tokens(io.StringIO(text).readline)
            if tok.type == tokenize.COMMENT and tok.line.lstrip().startswith("#")
        ]
    except (SyntaxError, ValueError, tokenize.TokenError):
        return text.splitlines()


def _holes(text: str) -> int:
    """``...`` standing where code was left out: among other statements, or as all
    there is of a loop, branch or handler. A function or class that is only ``...``
    is a stub, not a hole."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return 0
    stubs = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    count = 0
    for node in ast.walk(tree):
        for name in ("body", "orelse", "finalbody"):
            body = getattr(node, name, None)
            if not isinstance(body, list):
                continue
            ellipses = sum(1 for stmt in body if _is_ellipsis(stmt))
            if not ellipses:
                continue
            others = any(not _is_ellipsis(s) and not _is_docstring(s) for s in body)
            if isinstance(node, ast.ExceptHandler) and not others:
                continue  # ``except ImportError: ...``
            if isinstance(node, ast.ClassDef) and all(
                isinstance(s, ast.AnnAssign) or _is_ellipsis(s) or _is_docstring(s) for s in body
            ):
                continue  # a protocol or a record: fields and ``...``
            if others or not isinstance(node, stubs):
                count += ellipses
    return count


def _definitions(code: str) -> Counter[str]:
    """How often every undecorated function and class is defined in one scope."""
    found: Counter[str] = Counter()
    scopes: list[tuple[list[ast.stmt], str]] = [(ast.parse(code).body, "")]
    while scopes:
        body, prefix = scopes.pop()
        for node in body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if not node.decorator_list:  # property setters and overloads repeat names
                found[prefix + node.name] += 1
            if isinstance(node, ast.ClassDef):
                scopes.append((node.body, f"{prefix}{node.name}."))
    return found


def _refuse_new_duplicates(original: str | None, text: str, kind: str | None) -> None:
    """A second Python definition silently replaces the first, hidden body and all."""
    if original is None or kind != "python":
        return
    try:
        before, after = _definitions(original), _definitions(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return
    twice = [name for name, count in after.items() if count > max(1, before[name])]
    if twice:
        raise RestoreError(
            f"the result would define {', '.join(twice)} twice, and only the last one "
            "would run; give each definition once"
        )


def _stubbed_over(original: str, text: str, kind: str | None, report: Report) -> list[str]:
    """Functions of ``original`` whose code is gone from a ``text`` that also holds a
    stub nothing could fill in: the stub may well stand where that code was."""
    bodies = {"js": _js_bodies, "html": _script_bodies}.get(kind or "")
    added = len(_EMPTY_STUB.findall(text)) > len(_EMPTY_STUB.findall(original))
    if bodies is None or not report.unresolved or not added:
        return []
    try:
        old, new = bodies(original), bodies(text)
    except web.LexError:
        return []

    def filled(source: str, body: _JsBody) -> bool:
        return _norm(source[body.start + 1 : body.end - 1]) != _STUB_JS

    kept: set[int] = set()
    for found, matches in zip(new, _js_originals(old, new), strict=True):
        if filled(text, found):
            kept.update(matches)
    return sorted({b.name for i, b in enumerate(old) if i not in kept and filled(original, b)})


def _refuse_leftover_gaps(original: str, text: str, path: str, report: Report) -> None:
    """A gap marker nothing filled in would be written as is, losing the code it
    stands for; one the file already had is its own."""
    kind = indent.kind_of(path)
    if text == original or (kind not in _RESTORERS and not path.lower().endswith(_COMMENTED)):
        return
    if lost := _stubbed_over(original, text, kind, report):
        raise RestoreError(
            f"the body of {', '.join(lost)} would be written as a stub over the file's "
            "code: send it in full"
        )
    left = _gap_lines(text, kind) - _gap_lines(original, kind)
    if kind == "python" and _holes(text) > _holes(original):
        left["..."] += 1
    if kind != "python":
        # Stub bodies with nothing to fill them are reported by name; any other empty
        # marker block (an object, a class) would disappear without a word.
        stubs = len(_EMPTY_STUB.findall(text)) - len(_EMPTY_STUB.findall(original))
        if stubs > len(report.unresolved):
            left["{/* ... */}"] += 1
    if left:
        raise RestoreError(
            f"{next(iter(left))!r} marks left-out code that cannot be filled in from the "
            "file; ask for that part in full"
        )


# ------------------------------------------------------------------ entry point


def _reject_html(original: str, text: str, shown: str, report: Report) -> str:
    """:func:`_reject_js` for the inline scripts of a page, :func:`_reject_css`
    for its styles."""
    stubbed = any(
        _norm(shown[body.start + 1 : body.end - 1]) == _STUB_JS for body in _script_bodies(shown)
    )
    if stubbed and _unreadable_scripts(text) > _unreadable_scripts(original):
        raise RestoreError(
            "an inline script of the answer cannot be read, so it cannot be checked "
            "against the functions the model saw only as stubs"
        )
    text = _revert_bodies(
        (original, _script_bodies(original)),
        (shown, _script_bodies(shown)),
        (text, _script_bodies(text)),
        report,
    )
    text = _unchanged_styles(original, text, [shown])
    old, seen, new = (_style_blocks(page) for page in (original, shown, text))
    hidden = any(a.group(2) != b.group(2) for a, b in zip(old, seen, strict=False))
    if hidden and len(new) > len(old):  # a block with none of the file's selectors is new
        had = set().union(*(_selectors(block.group(2)) for block in old))
        new = [block for block in new if had & _selectors(block.group(2))]
    if len(old) != len(seen) or (hidden and len(new) != len(old)):
        raise RestoreError(
            "the answer changes how many <style> blocks the page has, so the CSS the "
            "model never saw cannot be kept: keep each block of the page"
        )
    edits: list[tuple[int, int, str]] = []
    for block, mine, view in zip(new, old, seen, strict=False):
        if block.group(2) != mine.group(2):  # changed: keep what the model did not see
            css = _reject_css(mine.group(2), block.group(2), view.group(2), report)
            edits.append((block.start(2), block.end(2), css))
    for start, end, css in reversed(edits):
        text = text[:start] + css + text[end:]
    return text


def _selectors(css: str) -> set[str]:
    try:
        return {item.key for item in _css_items(css) if item.key}
    except web.LexError:
        return set()


def _unreadable_scripts(page: str) -> int:
    """How many inline JavaScript scripts of ``page`` the lexer cannot read."""
    count = 0
    for match in _running_scripts(page):
        try:
            web.lex_js(match.group(2))
        except web.LexError:
            count += 1
    return count


_RESTORERS = {"python": restore_python, "js": restore_js, "html": restore_html, "css": restore_css}
_REJECTORS = {
    "python": _reject_python,
    "js": _reject_js,
    "html": _reject_html,
    "css": _reject_css,
}

# What json mode writes for items and characters it cut.
#: what shrink writes in place of cut content (JSON values, Markdown sections)
_CUT_MARKS = re.compile(
    r"\.\.\. \+\d+ more items|\.\.\. \(\+\d+ chars\)|\[\.\.\. \d+ lines omitted by shrink\]"
)
_JSON_FILES = (".json", ".jsonl", ".ndjson")


def _data(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return [json.loads(line) for line in text.split("\n") if line.strip()]


def _cut_down(original: str, shown: str, path: str) -> bool:
    """Whether the view of a file shrink cannot merge lost something of it."""
    if path.lower().endswith(_JSON_FILES):
        try:
            return _data(original) != _data(shown)
        except ValueError:
            pass

    def lines(text: str) -> list[str]:
        return [line.strip() for line in text.split("\n") if line.strip()]

    return lines(original) != lines(shown)


def _require_python(text: str) -> None:
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise RestoreError(
            f"with the file's own function bodies the merged file does not parse: {exc.msg} "
            f"(line {exc.lineno}); compress with --keep and ask again"
        ) from None


def _require_mergeable(original: str, kind: str | None) -> None:
    """A patch holds only what changes: where it cannot be merged, writing it would
    replace the file with the fragment."""
    if kind not in _RESTORERS:
        raise RestoreError(
            "cannot merge a patch into this file: shrink merges patches only into Python, "
            "JavaScript, HTML and CSS; ask for the whole file as '## File:'"
        )
    try:
        if kind == "python":
            ast.parse(original)
        elif kind == "js":
            web.lex_js(original)
    except (SyntaxError, ValueError) as exc:
        raise RestoreError(
            f"the current file does not parse ({exc}), so a patch cannot be merged into it"
        ) from None


def restore(
    original: str | None,
    answer: str,
    path: str,
    *,
    partial: bool = False,
    shown: str | None = None,
) -> Restored:
    """Merge a (possibly shortened) answer for ``path`` with the file's current text.

    The answer's indentation is first given back its usual width (see
    :mod:`shrink.indent`), matching the original file when there is one.

    ``partial``: the answer is a patch; it replaces and adds definitions and never
    removes one. ``shown``: the text of this file the model was given. Then nothing
    is removed either, and a function it saw only as a stub keeps the file's own
    code even if the answer has a body for it, because that body can only be a
    guess. To let the model change a function, show it (``shrink --keep``).
    """
    report = Report(path)
    kind = indent.kind_of(path)
    text = answer
    if kind is not None:
        unit = indent.detect_unit(original, kind) if original else None
        try:
            text = indent.expand(answer, kind, unit)
        except (SyntaxError, ValueError):
            text = answer
    views = views_of(original, path) if original is not None else []
    compare = _COMPARE.get(kind or "", _exact)
    unchanged = {compare(view) for view in [*views, *([] if shown is None else [shown])]}
    if original is not None and (compare(text) in unchanged or compare(answer) in unchanged):
        text = original  # the file as it was shown: nothing changed
    else:
        if partial and original is not None:
            _require_mergeable(original, kind)
        restorer = _RESTORERS.get(kind or "")
        if restorer is not None:
            # With a view nothing may be removed either; HTML has no names to merge
            # a whole page by, so there only a real patch is merged.
            additive = partial or (shown is not None and kind != "html")
            full = additive and not partial  # a whole file, merged without removing
            text = restorer(original, text, report, views, additive, whole=full)
        elif original is not None and shown is not None and _cut_down(original, shown, path):
            raise RestoreError(
                "the model saw only a shortened version of this file, so writing its answer "
                "would drop what it did not see; give it this file uncompressed"
            )
        elif len(_CUT_MARKS.findall(text)) > len(_CUT_MARKS.findall(original or "")):
            raise RestoreError(
                "the answer holds shrink's markers for cut content ('... +N more items', "
                "'[... N lines omitted by shrink]'); ask for the file in full"
            )
        rejector = _REJECTORS.get(kind or "")
        if rejector is not None and shown is not None and original is not None:
            text = rejector(original, text, shown, report)
            if kind == "python" and report.reverted:
                _require_python(text)
        _refuse_new_duplicates(original, text, kind)
        _refuse_leftover_gaps(original or "", text, path, report)
    if original is None:
        report.status = "new"
    else:
        report.status = "unchanged" if text == original else "changed"
    return Restored(text, report)
