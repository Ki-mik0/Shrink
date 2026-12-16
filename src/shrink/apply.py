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

import difflib
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import BinaryIO, TextIO

import click

from shrink import indent, messages
from shrink.restore import (
    Report,
    Restored,
    RestoreError,
    insert_fragment,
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
# "```html<!doctype html>": models sometimes glue the first line to the fence.
_GLUED = re.compile(r"(?m)^(`{3,})(html|javascript|js|jsx|python|py|css)(?=[^\s`\w+-])")


@dataclass(frozen=True)
class Section:
    path: str
    content: str
    partial: bool = False  # "## Patch:"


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
    openers: list[tuple[str, str]] = field(default_factory=list)  # (fence, language)
    problem: str | None = None


def _parts(text: str) -> tuple[list[_Part], list[str]]:
    """The headings of an answer with their code blocks, and the headings that were
    swallowed by a block no file owns. Line by line, so that a heading quoted inside
    a file's block is part of that file."""
    parts: list[_Part] = []
    lost: list[str] = []
    part: _Part | None = None
    fence = ""  # what opened the block we are in
    language = ""
    block: list[str] = []
    for line in text.split("\n"):
        found = _FENCE.match(line.rstrip())
        if fence:
            if found and found.group(1).startswith(fence) and not found.group(2).strip():
                if part is not None:
                    part.blocks.append("".join(f"{row}\n" for row in block))
                    part.openers.append((fence, language))
                fence = ""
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
        elif heading := _HEADING.match(line):
            part = _Part(heading.group(1), normalize_path(heading.group(2).strip().strip("`")))
            parts.append(part)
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
    return any(not language for _, language in part.openers[1:])


def parse_sections(text: str) -> tuple[list[Section], list[str]]:
    """Every section that can be trusted, and what is wrong with the others."""
    text = text.removeprefix(BOM).replace("\r\n", "\n")
    found: list[Section] = []
    parts, lost = _parts(_GLUED.sub(r"\1\2\n", text))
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
            found += [Section(part.path, block, partial=True) for block in part.blocks]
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
    lines = _without_trailer(text.splitlines(keepends=True))
    docs = make_splitter(AUTO, None).split(lines)
    return {
        normalize_path(doc.path): doc.text.removeprefix(BOM) for doc in docs if doc.path is not None
    }


def _without_trailer(lines: list[str]) -> list[str]:
    """Drop what follows the closing ``---`` of the last files-to-prompt file (the
    notes of ``--brief`` or ``--patch``, a task pasted after the context)."""
    if len(lines) < 2 or lines[1].rstrip("\n") != "---":
        return lines
    for index in range(len(lines) - 1, 1, -1):
        if lines[index].rstrip("\n") == "---":
            return lines[: index + 1]
    return lines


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
                content = insert_fragment(base, content)
            result = restore(
                base,
                content,
                path,
                partial=section.partial,
                shown=None if shown is None else shown.get(path),
            )
        except (OSError, UnicodeDecodeError) as exc:
            errors[path] = f"cannot read the current file: {exc}"
            continue
        except RestoreError as exc:
            errors[path] = str(exc)
            continue
        if earlier is not None:
            result.report.reverted[:0] = earlier.report.reverted
        done[path] = result
        errors.pop(path, None)
    return done, errors


def _is_git(name: str) -> bool:
    """``.git`` as Windows and macOS would read it: any case, trailing dots and
    spaces ignored, or its 8.3 short name."""
    name = name.rstrip(". ").lower()
    return name == ".git" or re.fullmatch(r"git~\d+", name) is not None


def safe_target(root: Path, path: str) -> Path | None:
    """The file ``path`` names under ``root``, or ``None`` if it would leave it or
    reach into ``.git`` (a hook written there runs at the next commit)."""
    if not path or path.startswith("/") or ":" in path or ".." in path.split("/"):
        return None
    target = (root / path).resolve()
    try:
        inside = target.relative_to(root.resolve())
    except ValueError:
        return None
    if any(_is_git(part) for part in (*path.split("/"), *inside.parts)):
        return None
    return target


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
    out.writelines(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            f"a/{path}",
            f"b/{path}",
        )
    )


def apply_answer(
    text: str,
    root: Path,
    *,
    dry_run: bool = False,
    diff: TextIO | None = None,
    context: str | None = None,
    keep_going: bool = False,
    check: Callable[[list[tuple[Path, bytes]]], bool] | None = None,
) -> tuple[list[Report], list[str]]:
    """Restore and write every file of an answer; returns the reports and the errors.
    With an error nothing is written, unless ``keep_going``. ``check`` gets the
    merged files before they are written; if it returns False nothing is written."""
    found, errors = parse_sections(text)
    shown = None if context is None else context_files(context)
    sections = []
    for section in found:
        if safe_target(root, section.path) is None:
            errors.append(f"{section.path}: outside the repository or inside .git, skipped")
        elif shown is not None and section.path not in shown and (root / section.path).is_file():
            _unguarded(section, errors)
            if section.partial:
                sections.append(section)
        else:
            sections.append(section)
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
@click.argument("answer", type=click.File("rb"), default="-")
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
def command(  # noqa: PLR0917 - one parameter per Click option
    answer: BinaryIO,
    root: Path,
    context: BinaryIO | None,
    dry_run: bool,
    diff: bool,
    keep_going: bool,
    check_command: str | None,
) -> int:
    """Write the files of a model's answer, filling in what it left out.

    ANSWER is a file with `## File: <path>` or `## Patch: <path>` sections
    (default: stdin). Patches, stub bodies (`...`, `{/* ... */}`), `...` gaps and
    compact indentation (`shrink --patch --dedent`) are merged with the files
    under --root. Patches are merged into Python, JavaScript, HTML and CSS only.
    If any file cannot be merged, nothing is written.
    """
    text = decode_text(answer.read())
    failure: list[str] = []

    def check(changes: list[tuple[Path, bytes]]) -> bool:
        from shrink.check import run_with_changes

        assert check_command is not None
        messages.info(f"--check: running {check_command!r} with the merged files ...")
        result = run_with_changes(root, changes, check_command)
        if not result.passed:
            failure.append(result.output)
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
    )
    if failure:
        from shrink.check import fix_request

        assert check_command is not None
        sys.stdout.write(fix_request(check_command, failure[0]))
    reverted = [f"{r.path}:{name}" for r in reports for name in r.reverted]
    if reverted:
        messages.warn(
            f"the model never saw the code of {', '.join(reverted)}, so its version was "
            "not used; if the task needs them changed, compress with --keep and ask again"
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
