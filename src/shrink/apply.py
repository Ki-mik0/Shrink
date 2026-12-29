"""``shrink apply``: write a model's answer into the repository.

The answer gives files as ``## File: <path>`` followed by a fenced code block
(the format the generation eval and most coding prompts ask for), or as
``## Patch: <path>`` with only the definitions to add or change (``--patch``).
For every file, what the model left out is put back from the file on disk
(:mod:`shrink.restore`: patches, stub bodies, ``...`` gaps, compact
indentation), the result is checked, and the file is written under ``--root``.
If any file cannot be restored, nothing is written and the exit code is 1
(``--keep-going`` writes the others). Each file is replaced in one step.

``--context`` takes the very text the model was given. A function it only saw
as a stub then keeps the file's own code, even if the answer has a body for it:
the model never saw that code, so its version is a guess.

    shrink -l 3 --keep create_app --patch < packed.txt > context.txt
    llm "add accounts" < context.txt > answer.md
    shrink apply answer.md --context context.txt --dry-run
    shrink apply answer.md --context context.txt
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import os
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import BinaryIO, TextIO

import click

from shrink import indent, messages
from shrink.restore import (
    Report,
    Restored,
    RestoreError,
    add_lines,
    function_spans,
    is_fragment,
    restore,
)
from shrink.splitting.factory import AUTO, make_splitter

EXIT_OK = 0
EXIT_FAILED = 1
BOM = "\ufeff"


_HEADING = re.compile(r"## (File|Patch): (\S.*?)[ \t]*$")
_FENCE = re.compile(r"(`{3,}(?=[^`]*$)|~{3,})(.*)$")
# Code that a block cut short by a fence of its own would leave unparsable,
# so blocks after the first are only examples.
_PARSED = ("python", "js")
# "```html<!doctype html>": models sometimes glue the first line to the fence. Only
# where code can start: "js:app.js" and "js{1,3}" are the info string of a fence.
_GLUED = re.compile(r"""(html|javascript|js|jsx|python|py|css)(?=<|//|/\*|#|"|'|@)(.+)$""")
# Info strings of blocks that can hold the code of a file of each kind.
_LANGUAGES = {
    "python": ("", "python", "py", "python3"),
    "js": ("", "js", "javascript", "jsx", "mjs", "node", "ts", "typescript"),
    "html": ("", "html"),
    "css": ("", "css"),
}
_JS_DEFINITION = re.compile(r"(import|export|function|async|class|const|let|var|//|/\*)")
_DEFINITIONS = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
    ast.Assign,
    ast.AnnAssign,
)
# How prose introduces code that is not part of the change.
_EXAMPLE = re.compile(
    r"^\W*(example|usage)\b|\b(example|usage)( usage)?\s*:?\s*$|\b(example|usage) of\b"
    r"|\bfor (instance|example)\b|\bhow to (use|call|run)\b|\be\.g\.|приклад",
    re.I,
)
_TRIAL = re.compile(
    r"\b(run|try|test) (it|this)\b|\byou can (run|test|try|call)\b|запуст",
    re.I,
)


@dataclass(frozen=True)
class Section:
    path: str
    content: str
    partial: bool = False  # "## Patch:"
    trusted: bool = False  # a fix of failing tests: the model was shown the code


def normalize_path(path: str) -> str:
    """One spelling per file (``./a\\b.py`` is ``a/b.py``), so that the answer, the
    context and the repository name it the same way."""
    path = path.strip().replace("\\", "/")
    return PurePosixPath(path).as_posix() if path else ""


@dataclass
class _Part:
    kind: str  # "File" or "Patch"
    path: str
    blocks: list[str] = field(default_factory=list)
    # (fence, language, the prose between it and the block before)
    openers: list[tuple[str, str, str]] = field(default_factory=list)
    problem: str | None = None


def _parts(text: str) -> tuple[list[_Part], list[str]]:  # noqa: PLR0912 - one scan
    """The headings of an answer with their code blocks, and the headings that were
    swallowed by a block no file owns. Line by line, so that a heading quoted inside
    a file's block is part of that file."""
    parts: list[_Part] = []
    lost: list[str] = []
    part: _Part | None = None
    fence = ""  # what opened the block we are in
    language = ""
    block: list[str] = []
    prose: list[str] = []  # non-blank lines outside blocks since the last one
    before = ""  # the prose in front of the open block
    for line in text.split("\n"):
        found = _FENCE.match(line.rstrip())
        if fence:
            if found and found.group(1).startswith(fence) and not found.group(2).strip():
                if part is not None:
                    part.blocks.append("".join(f"{row}\n" for row in block))
                    part.openers.append((fence, language, before))
                fence = ""
                prose = []
                continue
            if found and found.group(1) == fence and part is not None:
                part.problem = (
                    "a code block holds another with the same fence, so where the file "
                    "ends is unclear; ask for a longer outer fence"
                )
            # A block before the first heading, or after a file already has its code,
            # is prose: a heading in it means the fences are out of step.
            if (part is None or part.blocks) and (heading := _HEADING.match(line)):
                lost.append(heading.group(2).strip())
            block.append(line)
        elif found and (found.group(1)[0] == "`" or (part is not None and not part.blocks)):
            # tildes in prose underline a title; they open only a file's block
            fence, language, block = found.group(1), found.group(2).strip(), []
            before = " ".join(prose)
            if glued := _GLUED.match(language):
                language, block = glued.group(1), [glued.group(2)]
        elif heading := _HEADING.match(line):
            part = _Part(heading.group(1), normalize_path(heading.group(2).strip().strip("`")))
            parts.append(part)
            prose = []
        elif line.strip():
            prose.append(line.strip())
    if fence and part is not None:
        part.problem = "the code block is not closed (was the answer cut off?)"
    for part in parts:
        if not part.blocks:
            part.problem = part.problem or "no complete code block after the heading"
        elif part.problem is None and _may_be_cut(part):
            part.problem = (
                "several code blocks, so the file's own fences may have cut it; ask for "
                "a longer outer fence"
            )
    return parts, lost


def _may_be_cut(part: _Part) -> bool:
    """Whether a later block of a ``## File:`` section may be the tail of the file:
    a bare fence after a three-mark one. A block that names a language ("Run it:"
    and ``bash``), or follows a longer fence, is an example."""
    if part.kind != "File" or len(part.openers[0][0]) > 3:
        return False
    if indent.kind_of(part.path) in _PARSED:
        return False
    return any(not language for _, language, _ in part.openers[1:])


def _patch_blocks(part: _Part) -> list[str]:
    """The code blocks of a ``## Patch:`` section that are meant for the file."""
    kind = indent.kind_of(part.path)
    kept = []
    for number, (block, (_, language, prose)) in enumerate(
        zip(part.blocks, part.openers, strict=True)
    ):
        if number and not _continues(part.path, kind, block, language, prose):
            messages.warn(
                f"{part.path}: a code block after the patch looks like an example, not applied"
            )
            continue
        kept.append(block)
    return kept


def _continues(  # noqa: PLR0911 - one rule each
    path: str, kind: str | None, block: str, language: str, prose: str
) -> bool:
    """Whether a later block belongs to the patch: in the file's language and not
    introduced or written as an example of using it."""
    allowed = _LANGUAGES.get(kind or "")
    name = re.split(r"[:{]", language, maxsplit=1)[0].strip().lower()
    if allowed is not None and name not in allowed:
        return False
    if not prose or is_fragment(block, path):
        return True
    if kind == "python":
        try:
            tree = ast.parse(block)
        except SyntaxError:
            return False
        if all(isinstance(stmt, _DEFINITIONS) for stmt in tree.body):
            return True
        if any(_is_trial(stmt) for stmt in tree.body):
            return False
    elif kind == "js":
        code = [line for line in block.splitlines() if line.strip() and line[0] not in " \t})]"]
        if all(_JS_DEFINITION.match(line) for line in code):
            return True
        if any(line.startswith(("console.", "assert", "expect(")) for line in code):
            return False
    return not (_EXAMPLE.search(prose) or _TRIAL.search(prose))


def _is_trial(stmt: ast.stmt) -> bool:
    """A top-level ``print(...)`` or ``assert``."""
    if isinstance(stmt, ast.Assert):
        return True
    call = stmt.value if isinstance(stmt, ast.Expr) else None
    return (
        isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "print"
    )


def parse_sections(text: str) -> tuple[list[Section], list[str]]:
    """Every section that can be trusted, and what is wrong with the others."""
    text = text.removeprefix(BOM).replace("\r\n", "\n")
    found: list[Section] = []
    parts, lost = _parts(text)
    problems = [
        f"{path}: its heading is inside a code block, so it was not read (a stray fence, "
        "or the whole answer wrapped in one?)"
        for path in lost
    ]
    for part in parts:
        if part.problem is not None:
            problems.append(f"{part.path}: {part.problem}")
        elif part.kind == "File":
            found.append(Section(part.path, part.blocks[0]))
        else:
            found += [Section(part.path, block, partial=True) for block in _patch_blocks(part)]
    return found, problems


def answer_sections(text: str) -> list[Section]:
    """Every ``## File:`` and ``## Patch:`` block, in order. A patch may hold
    several code blocks (an import, then lines for inside a function); each
    becomes a section of its own, applied in turn."""
    return parse_sections(text)[0]


def answer_files(text: str) -> list[tuple[str, str]]:
    """``(path, content)`` per file of an answer; a later block wins."""
    return list({s.path: s.content for s in answer_sections(text)}.items())


def context_files(text: str) -> dict[str, str]:
    """``{path: text}`` of the packed context shrink wrote for the model."""
    text = text.removeprefix(BOM).replace("\r\n", "\n")
    lines = text.splitlines(keepends=True)
    found = _split_context(lines)
    if not found:  # a task or a note stands before the first files-to-prompt file
        for start in range(1, len(lines) - 1):
            path = lines[start].rstrip("\n")
            if lines[start + 1].rstrip("\n") == "---" and _looks_like_path(path):
                return _split_context(lines[start:])
    return found


def _split_context(lines: list[str]) -> dict[str, str]:
    docs = make_splitter(AUTO, None).split(_without_trailer(lines))
    found: dict[str, str] = {}
    texts: dict[str, str] = {}  # by the path as the file system compares it
    for doc in docs:
        if doc.path is None:
            continue
        path, text = normalize_path(doc.path), doc.text.removeprefix(BOM)
        found.setdefault(path, text)
        if texts.setdefault(os.path.normcase(path), text) != text:
            # one file's lines imitate another's header: which one the model saw is unknown
            raise ValueError(f"{path} appears twice, with different text")
    return found


def _looks_like_path(line: str) -> bool:
    name = line.replace("\\", "/").rsplit("/", 1)[-1]
    return (
        line == line.strip()
        and ("/" in line or " " not in line)
        and re.fullmatch(r"[^<>:|?*\"]*\.\w+|Dockerfile|Makefile", name) is not None
    )


def _without_trailer(lines: list[str]) -> list[str]:
    """Drop what follows the closing ``---`` of the last files-to-prompt file (the
    notes of ``--brief`` or ``--patch``, a task pasted after the context)."""
    if len(lines) < 2 or lines[1].rstrip("\n") != "---":
        return lines
    for index in range(len(lines) - 1, 1, -1):
        if lines[index].rstrip("\n") == "---":
            return lines[: index + 1]
    return lines


def _still_old(previous: str, merged: str, path: str, names: list[str]) -> list[str]:
    """Of the functions whose new body was rejected, those a later fix did not rewrite."""
    if indent.kind_of(path) != "python":
        return names
    try:
        before, after = function_spans(previous), function_spans(merged)
    except (SyntaxError, ValueError):
        return names

    def code(text: str, span: tuple[int, int]) -> list[str]:
        return text.split("\n")[span[0] - 1 : span[1]]

    return [
        name
        for name in names
        if name not in before
        or name not in after
        or code(previous, before[name]) == code(merged, after[name])
    ]


def merge_sections(
    sections: list[Section],
    read: Callable[[str], str | None],
    shown: Mapping[str, str] | None = None,
) -> tuple[dict[str, Restored], dict[str, str]]:
    """The new text of every file in an answer, and why some could not be merged.

    ``read`` gives a file's current text (``None``: it does not exist). A later
    ``## File:`` replaces an earlier block for the same path; a later
    ``## Patch:`` applies on top of it.
    """
    done: dict[str, Restored] = {}
    errors: dict[str, str] = {}
    for section in sections:
        path = section.path
        earlier = done.get(path) if section.partial else None
        try:
            base = earlier.text if earlier is not None else read(path)
            content = section.content
            if section.partial and base is not None and is_fragment(content, path):
                content = add_lines(base, content, path)
            result = restore(
                base,
                content,
                path,
                partial=section.partial,
                shown=None if shown is None or section.trusted else shown.get(path),
            )
        except (OSError, UnicodeDecodeError) as exc:
            errors[path] = f"cannot read the current file: {exc}"
            continue
        except RestoreError as exc:
            errors[path] = str(exc)
            continue
        except SyntaxError as exc:  # mixed tabs and spaces
            errors[path] = f"the answer is not valid Python: {exc.msg}"
            continue
        if earlier is not None:
            old = earlier.report.reverted
            if section.trusted:
                old = _still_old(earlier.text, result.text, path, old)
            result.report.reverted[:0] = old
        done[path] = result
        if not section.partial:  # a whole file replaces what failed before it
            errors.pop(path, None)
    return done, errors


# code points HFS+ ignores in a file name, as git's core.protectHFS does
_HFS_IGNORED = dict.fromkeys(
    (*range(0x200C, 0x2010), *range(0x202A, 0x202F), *range(0x206A, 0x2070), 0xFEFF)
)


def _is_git(name: str) -> bool:
    """``.git`` as Windows and macOS would read it: any case, trailing dots and
    spaces ignored, or its 8.3 short name."""
    name = name.translate(_HFS_IGNORED).rstrip(". ").lower()
    return name == ".git" or re.fullmatch(r"git~\d+", name) is not None


# names Windows keeps for devices: writing one fails half way
_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", *(f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10))}
)


def safe_target(root: Path, path: str) -> Path | None:
    """The file ``path`` names under ``root``, or ``None`` if it would leave it or
    reach into ``.git`` (a hook written there runs at the next commit)."""
    parts = path.split("/")
    # a control character is no part of a real file name, and it can hide one
    control = any(ord(char) < 32 or 127 <= ord(char) < 160 for char in path)
    if not path or path.startswith("/") or ":" in path or ".." in parts or control:
        return None
    if any(part != "." and part.endswith((".", " ")) for part in parts):
        return None  # Windows would drop the dot or space and write another file
    if any(part.lower() in _DEVICES for part in parts):
        return None
    target = (root / path).resolve()
    try:
        inside = target.relative_to(root.resolve())
    except ValueError:
        return None
    if any(_is_git(part) for part in (*path.split("/"), *inside.parts)):
        return None
    return target


# settings that make an editor, an agent or git run a command without being asked to
_RUN_BY_TOOLS = frozenset(
    {".claude", ".vscode", ".cursor", ".qwen", ".gemini", ".codex", ".opencode", ".crush",
     ".windsurf", ".continue", ".roo", ".cline", ".idea", ".zed", ".husky", ".githooks",
     ".mcp.json", ".envrc", ".pre-commit-config.yaml", "opencode.json", "opencode.jsonc",
     "crush.json", ".crush.json"}
)  # fmt: skip


def _is_settings(root: Path, path: str) -> bool:
    target = safe_target(root, path)
    inside = () if target is None else target.relative_to(root.resolve()).parts
    return any(
        part.rstrip(". ").casefold() in _RUN_BY_TOOLS for part in (*path.split("/"), *inside)
    )


@dataclass(frozen=True)
class _File:
    text: str | None  # LF line breaks, no byte order mark; None: no such file
    newline: str = "\n"
    bom: str = ""

    def encode(self, text: str) -> bytes:
        """``text`` the way this file was written."""
        return (self.bom + text.replace("\n", self.newline)).encode("utf-8")


def _read(path: Path) -> _File:
    if not path.is_file():
        return _File(None)
    raw = path.read_bytes().decode("utf-8")
    bom = BOM if raw.startswith(BOM) else ""
    raw = raw.removeprefix(bom)
    newline = "\r\n" if "\r\n" in raw else "\n"
    return _File(raw.replace("\r\n", "\n"), newline, bom)


def _write(files: list[tuple[Path, bytes]]) -> None:
    """Replace every target: all the new contents are on disk before the first one
    is moved into place, and each move is a single step."""
    staged: list[tuple[Path, Path]] = []
    try:
        for target, data in files:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
            staged.append((temporary, target))
            temporary.write_bytes(data)
            if target.exists():
                shutil.copymode(target, temporary)
        for temporary, target in staged:
            temporary.replace(target)
    finally:
        for temporary, _ in staged:
            with contextlib.suppress(OSError):
                temporary.chmod(0o666)  # it took the mode of a read-only target
            temporary.unlink(missing_ok=True)


def _line(report: Report, path: str) -> str:
    mark = {"new": "A", "changed": "M", "unchanged": "="}[report.status]
    details = report.describe()
    return f"{mark} {path}" + (f"  ({details})" if details else "")


def _commit(changes: list[tuple[Path, bytes]], errors: list[str], keep_going: bool) -> None:
    """Write the merged files: all of them, or none while ``errors`` stand."""
    if errors and not keep_going:
        errors.append("nothing written; fix the answer, or use --keep-going to write the rest")
        return
    try:
        _write(changes)
    except OSError as exc:
        errors.append(f"cannot write: {exc}")


def _print_diff(out: TextIO, path: str, old: str, new: str) -> None:
    lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        f"a/{path}",
        f"b/{path}",
    )
    if out.isatty():  # the review must show what would be written, control characters too
        lines = (messages.visible(line.removesuffix("\n")) + "\n" for line in lines)
    out.writelines(lines)


def _sections_of(answers: list[str], *, tested: bool) -> tuple[list[Section], list[str]]:
    """The sections and problems of every answer, in order. With ``tested`` (the
    project's tests gate the result) the patches of later answers may change any
    function: the fix request showed the model the code the tests point at."""
    found: list[Section] = []
    errors: list[str] = []
    for number, answer in enumerate(answers):
        sections, problems = parse_sections(answer)
        if number and tested:
            sections = [replace(s, trusted=s.partial) for s in sections]
        found += sections
        errors += problems
    return found, errors


def _as_shown(section: Section, root: Path, shown: Mapping[str, str]) -> Section:
    """``section`` under the name the context gives its file: another spelling of it
    (``App.py`` for ``app.py`` on Windows) is the same file the model saw."""
    target = safe_target(root, section.path)
    if section.path in shown or target is None or not target.is_file():
        return section
    for path in shown:
        other = safe_target(root, path)
        if other is not None and other.is_file() and other.samefile(target):
            return replace(section, path=path)
    return section


def _inside(
    found: list[Section],
    root: Path,
    shown: Mapping[str, str] | None,
    errors: list[str],
    settings: bool = True,
) -> list[Section]:
    """The sections that may be merged: inside the repository and, with a context,
    for a file the model saw. ``settings``: those of tools and editors too."""
    sections = []
    for section in found:
        if shown is not None:
            section = _as_shown(section, root, shown)  # noqa: PLW2901 - the same section
        if safe_target(root, section.path) is None:
            errors.append(f"{section.path}: outside the repository or inside .git, skipped")
        elif not settings and _is_settings(root, section.path):
            errors.append(
                f"{section.path}: settings that let a tool run commands, skipped "
                "(--allow-settings writes them)"
            )
        elif shown is not None and section.path not in shown and (root / section.path).is_file():
            _unguarded(section, errors)
            if section.partial:
                sections.append(section)
        else:
            sections.append(section)
    return sections


def apply_answer(
    text: str,
    root: Path,
    *,
    dry_run: bool = False,
    diff: TextIO | None = None,
    context: str | None = None,
    keep_going: bool = False,
    check: Callable[[list[tuple[Path, bytes]]], bool] | None = None,
    fixes: Sequence[str] = (),
    shown: Mapping[str, str] | None = None,
    trust_fixes: bool = True,
    settings: bool = True,
) -> tuple[list[Report], list[str]]:
    """Restore and write every file of an answer; returns the reports and the errors.
    With an error nothing is written, unless ``keep_going``. ``check`` gets the
    merged files before they are written; if it returns False nothing is written.
    ``fixes`` are later answers, applied on top of ``text`` in order. ``shown``
    is what the model saw, by path, for a caller that has it without ``context``;
    with ``trust_fixes=False`` such a caller says itself what a fix may change."""
    found, errors = _sections_of([text, *fixes], tested=check is not None and trust_fixes)
    if context is not None:
        try:
            shown = context_files(context)
        except ValueError as exc:
            errors.append(f"--context: {exc}; nothing written")
            return [], errors
    if context is not None and not shown:
        errors.append("--context: no files found in it (is it the text shrink printed?)")
        return [], errors
    sections = _inside(found, root, shown, errors, settings)
    originals: dict[str, _File] = {}

    def read(path: str) -> str | None:
        if path not in originals:
            originals[path] = _read(root / path)
        return originals[path].text

    merged, failed = merge_sections(sections, read, shown)
    errors += [f"{path}: {why}" for path, why in failed.items()]
    reports: list[Report] = []
    changes: list[tuple[Path, bytes]] = []
    for path, result in merged.items():
        if path in failed:
            continue
        original = originals[path].text
        report = result.report
        if original is not None:
            report.status = "unchanged" if result.text == original else "changed"
        else:
            report.status = "new"
        reports.append(report)
        messages.info(_line(report, path))
        if diff is not None:
            _print_diff(diff, path, original or "", result.text)
        if report.status != "unchanged":
            target = safe_target(root, path)
            assert target is not None  # checked above
            changes.append((target, originals[path].encode(result.text)))
    if _passes(check, changes, errors, keep_going) and changes and not dry_run:
        _commit(changes, errors, keep_going)
    return reports, errors


def _passes(
    check: Callable[[list[tuple[Path, bytes]]], bool] | None,
    changes: list[tuple[Path, bytes]],
    errors: list[str],
    keep_going: bool,
) -> bool:
    """``--check``: run only when something would be written."""
    if check is None or not changes or (errors and not keep_going) or check(changes):
        return True
    errors.append("--check: the tests failed with this answer; nothing written")
    return False


def decode_text(data: bytes) -> str:
    """The text of a file as the model's answer or context: UTF-8 (a byte order mark
    is dropped) or the UTF-16 that Windows PowerShell 5.1 writes for ``>``."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def _unguarded(section: Section, errors: list[str]) -> None:
    """A file that exists but is not in ``--context``: invented code in it cannot be
    told apart from a change. A patch only replaces what it names, so it warns."""
    why = (
        f"{section.path}: the file exists but is not in --context, so invented code cannot "
        "be rejected (check the path prefix, or leave --context out)"
    )
    if section.partial:
        messages.warn(why)
    else:
        errors.append(why)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("answers", type=click.File("rb"), nargs=-1, metavar="[ANSWER]...")
@click.option(
    "--root",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Repository the paths in the answer are relative to.",
)
@click.option(
    "--context",
    type=click.File("rb"),
    help="The text the model was given (shrink's output). Functions it only saw as "
    "stubs keep the file's own code, and nothing is removed from existing files.",
)
@click.option("--dry-run", is_flag=True, help="Show what would change; write nothing.")
@click.option("--diff", is_flag=True, help="Print a unified diff of every change to stdout.")
@click.option(
    "--keep-going",
    is_flag=True,
    help="Write the files that could be merged even if others could not.",
)
@click.option(
    "--check",
    "check_command",
    metavar="CMD",
    help="Run CMD (your tests) in --root with the merged files in place first; if it "
    "fails, put everything back, write nothing and print a fix request for the model.",
)
@click.option(
    "--allow-settings",
    is_flag=True,
    help="Also write settings that editors, agents and git hooks run commands from "
    "(.claude/, .vscode/, .husky/, .mcp.json, ...).",
)
def command(  # noqa: PLR0917 - one parameter per Click option
    answers: tuple[BinaryIO, ...],
    root: Path,
    context: BinaryIO | None,
    dry_run: bool,
    diff: bool,
    keep_going: bool,
    check_command: str | None,
    allow_settings: bool,
) -> int:
    """Write the files of a model's answer, filling in what it left out.

    ANSWER is a file with `## File: <path>` or `## Patch: <path>` sections
    (default: stdin). Patches, stub bodies (`...`, `{/* ... */}`), `...` gaps and
    compact indentation (`shrink --patch --dedent`) are merged with the files
    under --root. Patches are merged into Python, JavaScript, HTML and CSS only.
    If any file cannot be merged, nothing is written. Several answers are applied
    in order, a fix of the tests' failures after the first answer.
    """
    if check_command is not None:
        from shrink.check import command_problem

        problem = command_problem(check_command)
        if problem:
            raise click.UsageError(f"--check: {problem}")
    texts = [decode_text(handle.read()) for handle in answers]
    if not texts:
        texts = [decode_text(sys.stdin.buffer.read())]
    text, *fixes = texts
    failure: list[tuple[str, list[tuple[Path, bytes]]]] = []

    def check(changes: list[tuple[Path, bytes]]) -> bool:
        from shrink.check import run_with_changes
        from shrink.packing import redacted

        assert check_command is not None
        messages.info(f"--check: running {check_command!r} with the merged files ...")
        result = run_with_changes(root, changes, check_command, redact=redacted)
        if result.busy:  # not a failure of the answer
            raise click.ClickException(f"--check: nothing written: {result.output}")
        if not result.passed:
            failure.append((result.output, changes))
        else:
            messages.info("--check: passed")
        return result.passed

    reports, errors = apply_answer(
        text,
        root,
        dry_run=dry_run,
        diff=sys.stdout if diff else None,
        context=None if context is None else decode_text(context.read()),
        keep_going=keep_going,
        check=None if check_command is None else check,
        fixes=fixes,
        settings=allow_settings,
    )
    if failure:
        from shrink.check import fix_request
        from shrink.packing import redacted

        assert check_command is not None
        output, changes = failure[0]
        unseen = [(r.path, name) for r in reports for name in r.reverted]
        sys.stdout.write(redacted(fix_request(check_command, output, root, changes, kept=unseen)))
        messages.info("save the model's fix and run `shrink apply` with every answer in order")
    reverted = [f"{r.path}:{name}" for r in reports for name in r.reverted]
    if reverted:
        messages.warn(
            f"the model never saw the code of {', '.join(reverted)}, so its body was not "
            "used; if the task needs them changed, compress with --keep and ask again"
        )
    for error in errors:
        messages.error(error)
    if not reports and not errors:
        messages.warn("no '## File: <path>' sections found in the answer")
    stubs = sum(len(r.unresolved) for r in reports)
    if stubs:
        messages.warn(f"{stubs} function(s) left as stubs: nothing to fill them in from")
    if errors:
        raise click.exceptions.Exit(EXIT_FAILED)
    return EXIT_OK


def run(args: list[str]) -> int:
    """Entry point used by ``shrink.cli.main`` for ``shrink apply ...``."""
    try:
        result = command.main(args=args, prog_name="shrink apply", standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.exceptions.Exit as exc:
        return exc.exit_code
    except (KeyboardInterrupt, click.exceptions.Abort):
        return 130
    return result if isinstance(result, int) else EXIT_OK
