"""``shrink apply --check CMD``: run the project's tests on the merged answer first.

The merged files are put in place, ``CMD`` runs in the repository (so its virtual
environment, editable installs and relative paths work as usual), and if it fails
every file is put back as it was: new files are removed, changed ones restored.
The restore runs in ``finally``, so a failing command, an exception or Ctrl+C all
leave the repository as they found it.

On failure the caller prints a request for the model to fix its answer: the end of
the command's output and the functions that output points at, not the whole
context again. The fix is applied on top of the first answer (``shrink apply
answer.md fix.md``).
"""

from __future__ import annotations

import ast
import base64
import contextlib
import hashlib
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from shrink import messages
from shrink.packing import is_secret_name, why_not_content
from shrink.paths import state_dir
from shrink.programs import command_programs, run_folders, takes_the_place

TIMEOUT = 900  # seconds
TAIL_LINES = 60
EXCERPT_LINES = 120  # code quoted in a fix request
KEPT_LINES = 200  # of code the model never saw, quoted in a fix request


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    output: str  # the end of what the command printed
    notes: tuple[str, ...] = ()  # what could not be put back as it was
    busy: bool = False  # the folder is not free (see output): nothing was run


def _tail(text: str, lines: int = TAIL_LINES) -> str:
    kept = text.rstrip().splitlines()[-lines:]
    return "\n".join(kept)


def command_problem(command: str) -> str | None:
    """Why ``command`` cannot gate a write: a shell would run nothing, or only part."""
    if not command.strip():
        return "the test command is empty"
    if "\n" in command.strip() or "\r" in command.strip():
        return "the test command must be one line (join commands with &&)"
    return None


def run_with_changes(
    root: Path,
    changes: Sequence[tuple[Path, bytes]],
    command: str,
    timeout: int = TIMEOUT,
    *,
    env: Mapping[str, str] | None = None,
    redact: Callable[[str], str] | None = None,
) -> CheckResult:
    """Write ``changes``, run ``command`` in ``root``, and put every file back. The
    originals are on disk while the command runs, so that they are put back even if
    this process is killed (:func:`recover`). ``redact`` sees the whole output,
    before it is cut to its end."""
    problem = command_problem(command)
    if problem:
        return CheckResult(False, problem)
    if names := _stand_ins(root, changes, command):
        return CheckResult(
            False,
            f"not run: the new file(s) {', '.join(names)} would run instead of a program or "
            "module of the test command; choose other names",
        )
    with _locked(root) as mine:
        if not mine:
            return CheckResult(False, "shrink is already testing changes in this folder", busy=True)
        unrestored = _restore_journal(root)
        if _journal(root).is_file():  # a new journal would overwrite those originals
            why = "; ".join(unrestored) or f"cannot read {_journal(root)}"
            return CheckResult(False, f"an earlier run is not undone yet: {why}", busy=True)
        saved = [
            (target, target.read_bytes() if target.is_file() else None, data)
            for target, data in changes
        ]
        created: dict[Path, None] = {}
        for target, _ in changes:
            for folder in reversed(target.parents):
                if not folder.exists():
                    created[folder] = None
        _write_journal(root, saved, list(created))
        try:
            for target, data in changes:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            passed, output = _run(command, root, timeout, env, redact)
        finally:
            notes = _restore(saved, list(created))
            if not any(note.startswith(_FAILED) for note in notes):
                _journal(root).unlink(missing_ok=True)
    return CheckResult(passed, output, tuple(notes))


def _stand_ins(root: Path, changes: Sequence[tuple[Path, bytes]], command: str) -> list[str]:
    """New files that the test command would find before the program or module it
    names, so that the check would pass, or run something else, without it."""
    base = root.resolve()
    programs = command_programs(command)
    folders = run_folders(base, command)
    found: list[str] = []
    for target, _ in changes:
        if target.exists() or not target.resolve().is_relative_to(base):
            continue
        parts = tuple(p.rstrip(". ") for p in target.resolve().relative_to(base).parts)
        lowered = tuple(p.casefold() for p in parts)
        for folder in folders:
            rest = lowered[len(folder) :]
            if lowered[: len(folder)] != folder or not rest:
                continue
            if rest[0].split(".")[0] in programs and takes_the_place(rest, programs):
                found.append("/".join(parts))
                break
    return found


_FAILED = "could not restore"
_Saved = tuple[Path, "bytes | None", bytes]  # target, what was there, what was written


def recover(root: Path) -> list[str]:
    """Put back what a killed run left changed under ``root``; what was done."""
    if not _journal(root).is_file():
        return []
    with _locked(root) as mine:  # otherwise that run is alive and will restore itself
        return _restore_journal(root) if mine else []


def _journal(root: Path) -> Path:
    name = hashlib.sha256(str(root.resolve()).casefold().encode("utf-8")).hexdigest()[:16]
    return state_dir() / "check" / f"{name}.json"


def _write_journal(root: Path, saved: Sequence[_Saved], created: list[Path]) -> None:
    def encode(data: bytes | None) -> str | None:
        return None if data is None else base64.b64encode(data).decode("ascii")

    record = {
        "files": [[str(t), encode(original), encode(data)] for t, original, data in saved],
        "folders": [str(folder) for folder in created],
    }
    path = _journal(root)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.unlink(missing_ok=True)
    # it holds the files' text, so only the owner reads it, whatever their own modes are
    with os.fdopen(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(json.dumps(record).encode("utf-8"))
    temporary.replace(path)


def _restore_journal(root: Path) -> list[str]:
    """Only a file that still holds what the stopped run wrote is put back: anything
    else was changed by someone since, and stays."""
    path = _journal(root)
    if not path.is_file():
        return []
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        saved = [
            (
                Path(name),
                None if original is None else base64.b64decode(original),
                base64.b64decode(data),
            )
            for name, original, data in record["files"]
        ]
        folders = [Path(name) for name in record["folders"]]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        messages.warn(f"--check: cannot read {path}: {exc}")
        return []
    notes = ["an earlier test run was stopped; its files were put back"]
    failed: list[_Saved] = []
    for target, original, written in saved:
        try:
            now = target.read_bytes() if target.is_file() else None
            if now == written:
                _put_back(target, original, written, notes)
            elif now != original:
                kept = ""
                if original is not None:
                    aside = _set_aside(target, original, "before-check")
                    kept = f"; what it was before that run is in {aside.name}"
                notes.append(f"{target.name} changed since the stopped run and is left{kept}")
        except OSError as exc:
            failed.append((target, original, written))
            notes.append(f"{_FAILED} {target}: {exc}")
    for folder in reversed(folders):
        with contextlib.suppress(OSError):
            folder.rmdir()
    if failed:
        _write_journal(root, failed, folders)
    else:
        path.unlink(missing_ok=True)
    for note in notes:
        messages.warn(f"--check: {note}")
    return notes


def _restore(saved: Sequence[_Saved], created: Sequence[Path]) -> list[str]:
    notes: list[str] = []
    for target, original, written in saved:
        try:
            _put_back(target, original, written, notes)
        except OSError as exc:  # the others are still put back
            notes.append(f"{_FAILED} {target}: {exc}")
    for folder in reversed(created):
        with contextlib.suppress(OSError):
            folder.rmdir()  # only if still empty
    for note in notes:
        messages.warn(f"--check: {note}")
    return notes


def _put_back(target: Path, original: bytes | None, written: bytes, notes: list[str]) -> None:
    """Restore one file. What someone changed while the tests ran is set aside."""
    if target.is_file():
        now = target.read_bytes()
        if now == original:
            return  # nothing to write, even to a file that cannot be written
        if now != written:
            aside = _set_aside(target, now, "during-check")
            notes.append(f"{target.name} changed while the tests ran; saved as {aside.name}")
    if original is None:
        target.unlink(missing_ok=True)
    else:
        target.write_bytes(original)


def _set_aside(target: Path, data: bytes, mark: str) -> Path:
    """A new file beside ``target``, readable by no one who could not read that;
    an earlier one is never overwritten."""
    mode = 0o600
    with contextlib.suppress(OSError):
        mode = target.stat().st_mode & 0o777
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for number in itertools.count():
        suffix = f".{mark}.{number}" if number else f".{mark}"
        aside = target.with_name(target.name + suffix)
        with contextlib.suppress(FileExistsError):
            with os.fdopen(os.open(aside, flags, mode | 0o200), "wb") as handle:
                handle.write(data)
            return aside
    raise AssertionError("unreachable")


@contextlib.contextmanager
def _locked(root: Path) -> Iterator[bool]:
    """Whether this process holds ``root`` for testing; the system releases the lock
    of a process that dies."""
    path = _journal(root).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            _lock(handle.fileno(), take=True)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            handle.seek(0)
            _lock(handle.fileno(), take=False)


def _lock(descriptor: int, *, take: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(descriptor, msvcrt.LK_NBLCK if take else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, (fcntl.LOCK_EX | fcntl.LOCK_NB) if take else fcntl.LOCK_UN)


def _run(
    command: str,
    root: Path,
    timeout: int,
    env: Mapping[str, str] | None,
    redact: Callable[[str], str] | None,
) -> tuple[bool, str]:
    """Whether the command passed, and the end of what it printed. It reads nothing
    from our stdin (an MCP server speaks its protocol there), and on a timeout the
    whole process tree goes, not only the shell."""
    environment = {**(os.environ if env is None else env), "PYTHONDONTWRITEBYTECODE": "1"}
    with tempfile.TemporaryFile() as sink:  # a pipe would be held open by grandchildren
        process = subprocess.Popen(  # the user's own test command
            command,
            shell=True,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=sys.platform != "win32",
        )
        late = ""
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            late = f"\n(timed out after {timeout} s)"
        finally:
            if process.poll() is None:
                _kill_tree(process)
        sink.seek(0)
        output = sink.read().decode("utf-8", "replace").replace("\r\n", "\n")
    if redact is not None:
        output = redact(output)
    return not late and process.returncode == 0, _tail(output + late)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    if sys.platform == "win32":
        # by its full path: a bare name is looked for in the current folder first
        windows = os.environ.get("SYSTEMROOT", r"C:\Windows")
        subprocess.run(
            [
                os.path.join(windows, "System32", "taskkill.exe"),
                "/T",
                "/F",
                "/PID",
                str(process.pid),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
        )
    else:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    process.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(10)


# ``File "a.py", line 3`` (Python) and ``src/a.js:3`` (node, pytest, linters).
_PLACE = re.compile(
    r'File "(?P<quoted>[^"]+)", line (?P<line>\d+)'
    r"|(?P<path>(?:[A-Za-z]:)?[\w.\-/\\]+\.(?:py|js|mjs|cjs|jsx|ts|tsx)):(?P<at>\d+)"
)
_NOT_THE_PROJECT = ("site-packages", "node_modules", ".venv", "venv")


def _places(output: str, root: Path) -> list[tuple[str, int]]:
    """``(path under root, line)`` of every project file the output names, the
    innermost frames (printed last) first."""
    found: list[tuple[str, int]] = []
    base = root.resolve()
    for match in _PLACE.finditer(output):
        name = match["quoted"] or match["path"]
        if name.replace("\\", "/").startswith("//"):
            continue  # resolving a network path would sign in to its server
        path = Path(name)
        try:
            inside = (path if path.is_absolute() else base / path).resolve().relative_to(base)
        except (OSError, ValueError):
            continue
        if not any(part in _NOT_THE_PROJECT for part in inside.parts):
            found.append((inside.as_posix(), int(match["line"] or match["at"])))
    return found[::-1]


def _around(text: str, path: str, line: int) -> tuple[int, int]:
    """The rows (from 1) of the function holding ``line``, or a few around it."""
    rows = text.count("\n") + 1
    if path.endswith(".py"):
        with contextlib.suppress(SyntaxError, ValueError):
            spans = [
                (min([node.lineno, *(d.lineno for d in node.decorator_list)]), node.end_lineno)
                for node in ast.walk(ast.parse(text))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            inner = [(a, b) for a, b in spans if b is not None and a <= line <= b]
            if inner:
                return max(inner)
    return max(line - 5, 1), min(line + 5, rows)


def _excerpts(
    root: Path,
    changes: Sequence[tuple[Path, bytes]],
    output: str,
    readable: Callable[[str], bool] | None,
    quoted: list[tuple[str, str, int, int]] | None,
) -> str:
    """The code the output points at, as the answer leaves it."""
    merged = {target.resolve(): data for target, data in changes}
    fence = "`" * 3
    out: list[str] = []
    shown: set[tuple[str, int]] = set()
    budget = EXCERPT_LINES
    for path, line in _places(output, root):
        # the output is chosen by the code under test: it must not pick what is quoted
        parts = path.split("/")
        if is_secret_name(path) or any(p.startswith(".") for p in parts[:-1]):
            continue
        if readable is not None and not readable(path):
            continue
        target = (root / path).resolve()
        try:
            data = merged[target] if target in merged else target.read_bytes()
        except OSError:
            continue
        if why_not_content(data) is not None:
            continue
        text = data.decode("utf-8", errors="replace").removeprefix("\ufeff").replace("\r\n", "\n")
        first, last = _around(text, path, line)
        if (path, first) in shown or last - first + 1 > budget:
            continue
        shown.add((path, first))
        budget -= last - first + 1
        code = "\n".join(text.split("\n")[first - 1 : last])
        if quoted is not None:
            quoted.append((path, text, first, last))
        out.append(f"{path}, lines {first}-{last}:\n{fence}\n{code}\n{fence}\n")
    return "\n".join(out)


def _unchanged(root: Path, kept: Sequence[tuple[str, str]]) -> str:
    """The code of the functions whose new body was rejected: the model saw only
    their signatures, so it cannot change them without seeing this."""
    from shrink.restore import function_spans

    fence = "`" * 3
    out: list[str] = []
    budget = KEPT_LINES
    for path, name in kept:
        try:
            text = (root / path).read_text(encoding="utf-8-sig")
            span = function_spans(text).get(name)
        except (OSError, ValueError, SyntaxError):
            continue
        if span is None or span[1] - span[0] + 1 > budget:
            continue
        budget -= span[1] - span[0] + 1
        code = "\n".join(text.split("\n")[span[0] - 1 : span[1]])
        out.append(f"{path}, {name}:\n{fence}\n{code}\n{fence}\n")
    return "\n".join(out)


def fix_request(
    command: str,
    output: str,
    root: Path | None = None,
    changes: Sequence[tuple[Path, bytes]] = (),
    *,
    readable: Callable[[str], bool] | None = None,
    quoted: list[tuple[str, str, int, int]] | None = None,
    kept: Sequence[tuple[str, str]] = (),
) -> str:
    """What to send back to the model when its answer fails the tests. Code is only
    quoted from ``readable`` paths; ``quoted`` collects what was. ``kept`` names the
    functions (path, name) that kept their old body because the model never saw it."""
    fence = "`" * 3
    code = "" if root is None else _excerpts(root, changes, output, readable, quoted)
    if code:
        code = f"The code the output points at, with your answer applied:\n\n{code}\n"
    if root is not None and (old := _unchanged(root, kept)):
        code += (
            "Your new bodies of these functions were not used, because you had only seen "
            f"their signatures. This is their code; change it if needed:\n\n{old}\n"
        )
    return (
        "The code in your answer fails the project's tests, so it was not applied yet. "
        "Fix it.\n\n"
        f"Command: {command}\n\n"
        f"Output (last {TAIL_LINES} lines):\n{fence}\n{output}\n{fence}\n\n"
        f"{code}"
        "Answer with '## Patch: <path>' sections holding only the functions to change (or "
        "'## File:' for a whole file). Your previous answer stays: the fix goes on top of "
        "it, so do not repeat what already works.\n"
    )
