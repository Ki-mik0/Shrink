"""What ``shrink mcp`` does for a model: show a project compressed, show more of
it on request, and merge the model's changes back.

The model reaches the project only through these three calls, so the server
knows exactly what it saw, and ``shrink apply``'s protection needs no
``--context`` file: a body shown as ``...`` keeps the file's own code, a file
never shown is not written, nor is one that changed since it was shown, and a
whole file is only rewritten by a model that saw it whole. With a test command
(``--check``) nothing is written unless the tests pass.

This limits what the model writes by accident. It is not a sandbox: the tests
run the model's code with the user's rights.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
import threading
import unicodedata
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from shrink.apply import Section, apply_answer, parse_sections, safe_target
from shrink.brief import DEDENT_NOTE
from shrink.check import CheckResult, fix_request, run_with_changes
from shrink.cli import _build_compressor, task_names
from shrink.compressors.base import MAX_LEVEL, Compressor, PartialResult
from shrink.document import Document
from shrink.packing import (
    SECRET_TEXT,
    Project,
    collect,
    is_secret_name,
    pack_text,
    redacted,
    why_not_content,
)
from shrink.programs import (
    command_modules,
    command_programs,
    command_words,
    run_folders,
    takes_the_place,
)

PART_CHARS = 60_000  # about 15-20k tokens: clients cut longer tool results
MAX_CONTEXTS = 20

NOTES = (
    "[To change files call apply_answer with this context_id. For a new file give "
    "`## File: <path>` and its whole content; for an existing file `## Patch: <path>` with "
    "only the top-level definitions you add or change (imports, variables, functions, "
    "classes; in HTML the changed elements), each whole; each section has one fenced code "
    "block. A body shown as `...` is hidden: call expand before writing over it, and before "
    "editing a file cut with '[... N lines omitted by shrink]'. Comments are not shown: "
    "expand a function to keep its comments. No comments or docstrings you were not asked "
    "for.]\n" + DEDENT_NOTE
)

# dot files and folders hold the settings of tools, editors and agents
_DOT_WRITABLE = frozenset(
    {
        ".gitignore", ".dockerignore", ".npmignore", ".editorconfig", ".env.example",
        ".env.sample", ".env.template",
    }
)  # fmt: skip
_AGENT_FILES = frozenset(
    {
        "claude.md", "claude.local.md", "agents.md", "agents.override.md", "agent.md", "qwen.md",
        "gemini.md", "crush.md", "crush.local.md", "warp.md",
        # settings that name programs for an agent to start
        "opencode.json", "opencode.jsonc", "crush.json",
    }
)  # fmt: skip
_SECRET_FOLDERS = frozenset({".ssh", ".aws", ".gnupg"})
_INSTALLED = frozenset({"node_modules", "venv", "__pycache__", "site-packages", "dist-packages"})
# a new one of these can switch the tests off; the others matter once they exist
_GATE_ALWAYS = frozenset(
    {"conftest.py", "pytest.ini", "pytest.toml", "tox.ini", "noxfile.py", "pyproject.toml",
     "setup.cfg", "mypy.ini", "ruff.toml", "gnumakefile"}
)  # fmt: skip
_GATE_CONFIG = re.compile(r"(jest|vitest|playwright|karma)\.(config|conf|workspace)\.\w+")
_GATE_EXISTING = frozenset(
    {"setup.py", "package.json", "makefile", "justfile", "taskfile.yml", "taskfile.yaml"}
)
_SETUP_FILE = re.compile(r"((jest|vitest)[.-])?setup[_-]?tests?\.\w+|(jest|vitest)[.-]setup\.\w+")
_MAKE = frozenset({"make", "gmake", "mingw32-make"})
_JAVASCRIPT = frozenset({"npm", "npx", "pnpm", "yarn", "node", "bun", "deno", "vite", "vitest"})
_PROSE = (".md", ".rst", ".adoc")
_TEST_FOLDERS = frozenset({"tests", "test", "__tests__", "spec"})
_TEST_FILE = re.compile(r"tests?\.\w+|test_.*|.*_test\.\w+|.*\.(test|spec)\.\w+")
# a new root module of one of these names would be imported instead of the real one
_SHADOWED = (
    frozenset(sys.stdlib_module_names)
    | {"pytest", "_pytest", "pluggy", "py", "iniconfig", "packaging", "colorama",
       "sitecustomize", "usercustomize"}
) - {"test", "tests"}  # fmt: skip
# names a user types in the project folder, without any test command
_COMMON_COMMANDS = frozenset(
    {"git", "python", "py", "pip", "node", "npm", "npx", "pytest", "make", "cargo", "go",
     "docker", "code", "cmd", "powershell", "pwsh", "ruff", "mypy", "uv", "claude", "cursor",
     "qwen", "shrink"}
)  # fmt: skip
_MODULE_FILES = (".py", "/__init__.py", "/__main__.py")
_SECRET_VARIABLE = re.compile(
    r"API_?KEY|_KEY$|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|_(PASS|PWD|PAT|AUTH|DSN)$", re.I
)


class ServiceError(Exception):
    """A call that cannot be served; its text is for the model."""


@dataclass
class _Context:
    task: str
    keep: frozenset[str]  # functions the task names: their bodies are shown everywhere
    parts: list[list[str]]  # the paths of each part of the project
    skipped: list[str]
    # further bodies the model was sent, by file: a name shown in one says nothing of another
    extra: dict[str, set[str]] = field(default_factory=dict)
    compressors: dict[frozenset[str], Compressor] = field(default_factory=dict)
    full: set[str] = field(default_factory=set)  # files shown whole
    shown: dict[str, str] = field(default_factory=dict)  # what the model has seen
    seen: dict[str, str] = field(default_factory=dict)  # hash of each file as it was then
    large: set[str] = field(default_factory=set)  # a client may have cut their view
    pending: list[str] = field(default_factory=list)  # answers whose tests failed
    pending_files: dict[str, str | None] = field(default_factory=dict)  # their files then


class ShrinkService:
    def __init__(
        self,
        root: Path,
        check: str | None = None,
        *,
        write_unchecked: bool = False,
        allow_test_changes: bool = False,
        part_chars: int = PART_CHARS,
        notices: Sequence[str] = (),  # for the first reply: what happened at start
    ) -> None:
        self.root = root.resolve()
        self.notices = list(notices)
        self.check = check
        self.write_unchecked = write_unchecked
        self.allow_test_changes = allow_test_changes
        self.part_chars = part_chars
        self._contexts: dict[str, _Context] = {}
        self._lock = threading.RLock()  # tool calls run on worker threads
        words = command_words(check or "")
        self._programs = command_programs(check or "")
        self._folders = run_folders(self.root, check or "")
        modules = [
            f"{m.replace('.', '/')}{end}" for m in command_modules(words) for end in _MODULE_FILES
        ]
        self._check_files = set(self._files_named([*words, *modules]))

    def _files_named(self, words: Sequence[str]) -> Iterator[str]:
        """The project's own scripts the test command runs."""
        for word in words:
            try:
                path = (self.root / word).resolve()
                if path.is_file() and path.is_relative_to(self.root):
                    yield path.relative_to(self.root).as_posix().lower()
            except (OSError, ValueError):
                continue

    # ---------------------------------------------------------------- reading

    def project_context(
        self,
        task: str = "",
        paths: Sequence[str] = (),
        context_id: str = "",
        part: int = 1,
    ) -> str:
        with self._lock:
            if context_id:
                context = self._context(context_id)
            else:
                if not task.strip():
                    raise ServiceError("give the task, so the right code is shown")
                context_id, context = self._open(task, paths)
            if not 1 <= part <= len(context.parts):
                raise ServiceError(f"part must be 1 to {len(context.parts)}")
            return self._render(context_id, context, part)

    def expand(self, context_id: str, names: Sequence[str]) -> str:
        """Whole files (by path) or whole Python functions (by name) of a context.
        Only what is in the reply counts as seen."""
        with self._lock:
            context = self._context(context_id)
            listed = {path for part in context.parts for path in part}
            out: list[str] = []
            later: list[str] = []
            missing: list[str] = []
            for name in names:
                path = name.replace("\\", "/").removeprefix("./")
                if path in listed:
                    self._expand_file(context, path, name, out, later)
                elif not self._expand_function(context, listed, name, out, later):
                    missing.append(name)
            if later:
                out.append(
                    f"Not sent, the reply is full; call expand again for: {', '.join(later)}\n"
                )
            if missing:
                out.append(
                    f"Not found: {', '.join(missing)} (give a file path as listed, or a "
                    "Python function or Class.method)\n"
                )
            return "\n".join(out)

    def _fits(self, out: list[str], blocks: list[str]) -> bool:
        """One thing is always sent, however large; more only within the limit."""
        return not out or sum(map(len, out)) + sum(map(len, blocks)) <= self.part_chars

    def _expand_file(
        self, context: _Context, path: str, name: str, out: list[str], later: list[str]
    ) -> None:
        try:
            text = self._current(path)
        except ServiceError as exc:
            out.append(f"{exc}\n")
            return
        block = _block(path, text)
        if not self._fits(out, [block]):
            later.append(name)
            return
        context.full.add(path)
        self._show(context, path, text, text)
        out.append(block)

    def _expand_function(
        self,
        context: _Context,
        listed: set[str],
        name: str,
        out: list[str],
        later: list[str],
    ) -> bool:
        from shrink.compressors.python_code import functions

        found = False
        for path in sorted(p for p in listed if p.endswith(".py")):
            try:
                text = self._current(path)
                sources = [source for known, source in functions(text) if known == name]
            except (ServiceError, SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            if not sources:
                continue
            found = True
            # a file not seen, or changed since, is sent as a whole view: the model
            # must not rewrite it from what it remembers
            stale = context.seen.get(path) != _hash(text)
            view = text if path in context.full else self._view(context, path, text, {name})
            blocks = [_block(path, view)] if stale else [_block(path, s) for s in sources]
            if not self._fits(out, blocks):
                later.append(name)
                break
            if path not in context.full:
                context.extra.setdefault(path, set()).add(name)
            self._show(context, path, view, text)
            out.extend(blocks)
        return found

    def _open(self, task: str, paths: Sequence[str]) -> tuple[str, _Context]:
        project = self._collect(paths)
        keep = task_names(task)
        context = _Context(task, keep, [[]], project.skipped)
        size = 0
        for path, text in project.files:
            length = len(self._view(context, path, text))
            if context.parts[-1] and size + length > self.part_chars:
                context.parts.append([])
                size = 0
            context.parts[-1].append(path)
            size += length
        context_id = uuid.uuid4().hex[:8]
        self._contexts[context_id] = context
        while len(self._contexts) > MAX_CONTEXTS:
            del self._contexts[next(iter(self._contexts))]
        return context_id, context

    def _collect(self, paths: Sequence[str]) -> Project:
        paths = [path.replace("\\", "/") for path in paths]
        for path in paths:
            # "//host/share" is refused before anything resolves (and so contacts) it
            if path not in (".", "./") and (
                path.startswith("/") or safe_target(self.root, path.rstrip("/")) is None
            ):
                raise ServiceError(f"{path}: give paths inside the project, such as src/app.py")
        try:
            # only what git would list: an ignored file is not the model's to ask for
            project = collect(self.root, [Path(path) for path in paths], listed_only=True)
        except (ValueError, OSError) as exc:
            raise ServiceError(str(exc)) from None
        if not project.files:
            raise ServiceError("no text files there")
        return project

    def _render(self, context_id: str, context: _Context, part: int) -> str:
        views: list[tuple[str, str]] = []
        texts: dict[str, str] = {}
        gone: list[str] = []
        for path in context.parts[part - 1]:
            if not (self.root / path).is_file():
                continue
            try:
                text = self._current(path)
            except ServiceError as exc:
                context.shown.pop(path, None)
                gone.append(str(exc))
                continue
            view = text if path in context.full else self._view(context, path, text)
            views.append((path, view))
            texts[path] = text
        total = len(context.parts)
        head = f"context_id: {context_id}" + (f" (part {part} of {total})" if total > 1 else "")
        out = [head, *self.notices, ""]
        if part == 1:
            out.append(NOTES)
        try:
            out.append(pack_text(views)[0] if views else "")
        except ValueError as exc:
            raise ServiceError(str(exc)) from None
        if context.skipped and part == 1:
            out.append(f"Not included: {', '.join(context.skipped)}")
        if gone:
            out.append(f"No longer shown: {'; '.join(gone)}")
        if part < total:
            out.append(
                f"More files: call project_context(context_id='{context_id}', part={part + 1})."
            )
        for path, view in views:
            self._show(context, path, view, texts[path])
        self.notices.clear()
        return "\n".join(out)

    def _compressor(self, task: str, keep: frozenset[str]) -> Compressor:
        """What ``shrink --edit TASK`` uses, with ``keep`` shown whole."""
        return _build_compressor(["auto"], None, False, True, named=keep, outline=task)

    def _view(self, context: _Context, path: str, text: str, also: set[str] | None = None) -> str:
        keep = context.keep | context.extra.get(path, set()) | (also or set())
        compressor = context.compressors.get(keep)
        if compressor is None:
            compressor = context.compressors[keep] = self._compressor(context.task, keep)
        document = Document(text, path=path)
        try:
            view = compressor.compress(document, MAX_LEVEL).text
        except PartialResult as partial:
            view = partial.doc.text
        except Exception:  # as the filter does: a bad file is shown as it is
            view = text
        return view.rstrip("\n") + "\n"

    def _show(self, context: _Context, path: str, view: str, current: str) -> None:
        context.shown[path] = view
        if len(view) > self.part_chars:
            context.large.add(path)
        context.seen[path] = _hash(current)

    def _current(self, path: str) -> str:
        """The file as it is now; it may have changed since it was listed."""
        full = self.root / path
        try:
            resolved = full.resolve()
            if not resolved.is_relative_to(self.root):
                raise ServiceError(f"{path}: now leads out of the project")
            if ".git" in (p.casefold() for p in resolved.relative_to(self.root).parts):
                raise ServiceError(f"{path}: now leads into .git")
            raw = resolved.read_bytes()
        except OSError as exc:
            raise ServiceError(f"cannot read {path}: {exc}") from None
        secret = is_secret_name(path) or is_secret_name(resolved.name)
        why = "may hold secrets" if secret else why_not_content(raw)
        if why is not None:
            raise ServiceError(f"{path}: {why}")
        return raw.decode("utf-8-sig").replace("\r\n", "\n")

    def _context(self, context_id: str) -> _Context:
        context = self._contexts.get(context_id)
        if context is None:
            raise ServiceError("unknown context_id: call project_context with the task again")
        return context

    # ---------------------------------------------------------------- writing

    def apply(self, context_id: str, answer: str, restart: bool = False) -> str:
        with self._lock:
            context = self._context(context_id)
            if not parse_sections(answer)[0]:
                raise ServiceError(
                    "no '## File: <path>' or '## Patch: <path>' sections, each with a fenced "
                    "code block, in the answer"
                )
            if restart:
                context.pending.clear()
            moved = sorted(
                path
                for path, then in context.pending_files.items()
                if context.pending and self._state(path) != then
            )
            if moved:
                context.pending.clear()
                return (
                    f"Nothing written: {', '.join(moved)} changed after your failed answer, so "
                    "it was dropped. Expand the changed files and send the whole change again."
                )
            answers = [*context.pending, answer]
            sections = [section for text in answers for section in parse_sections(text)[0]]
            refused = sorted(
                {f"{s.path}: {why}" for s in sections if (why := self._refusal(context, s))}
            )
            if refused:
                return "Nothing written:\n" + "\n".join(refused)
            return self._merge(context, answers, sections)

    def _merge(self, context: _Context, answers: list[str], sections: list[Section]) -> str:
        tested: list[tuple[CheckResult, list[tuple[Path, bytes]]]] = []

        def check(changes: list[tuple[Path, bytes]]) -> bool:
            assert self.check is not None
            result = run_with_changes(
                self.root, changes, self.check, env=_without_secrets(), redact=redacted
            )
            tested.append((result, changes))
            return (
                result.passed
                and not result.notes  # someone else was changing these files
                and all(self._refusal(context, section) is None for section in sections)
            )

        before = {section.path: self._state(section.path) for section in sections}
        dry_run = self.check is None and not self.write_unchecked
        reports, errors = apply_answer(
            answers[0],
            self.root,
            dry_run=dry_run,
            shown=context.shown,
            check=None if self.check is None else check,
            fixes=answers[1:],
            trust_fixes=False,  # a fix may change only what was shown, as the first answer
        )
        reverted = [f"{r.path}:{name}" for r in reports for name in r.reverted]
        kept = (
            f"Kept the file's own body for {', '.join(reverted)}: you never saw it. To change "
            "it, call expand for it and send the patch again."
        )
        if tested and tested[0][0].busy:  # the tests did not run
            return f"Nothing written: {tested[0][0].output}; send the answer again later."
        if tested and not tested[0][0].passed:
            text = self._failed(context, answers, *tested[0])
            text = "\n".join([text, *tested[0][0].notes])  # what could not be put back
            return f"{text}\n{kept}" if reverted else text
        if errors:
            written = sorted(p for p, then in before.items() if self._state(p) != then)
            head = "Nothing written:"
            if written:
                head = f"Only partly written ({', '.join(written)}):"
            why = tested[0][0].notes if tested and tested[0][0].notes else errors
            return "\n".join([head, *why])
        lines = [f"{_MARKS[r.status]} {r.path} {r.describe()}".rstrip() for r in reports]
        if reverted:
            lines.append(kept)
        stubs = sum(len(r.unresolved) for r in reports)
        if stubs:
            lines.append(f"{stubs} function(s) left as stubs: nothing to fill them in from.")
        if dry_run:
            return (
                "Not written: the server has no test command. Ask the user to restart it "
                "with --check CMD (or --write-unchecked). The answer would give:\n"
                + "\n".join(lines)
            )
        context.pending.clear()
        for report in reports:
            if report.status != "unchanged":
                self._after_write(context, report.path, sections)
        head = "Written (tests passed):" if self.check else "Written (no tests were run):"
        return "\n".join([head, *lines])

    def _failed(
        self,
        context: _Context,
        answers: list[str],
        result: CheckResult,
        changes: list[tuple[Path, bytes]],
    ) -> str:
        assert self.check is not None
        context.pending = answers
        context.pending_files = {
            section.path: self._state(section.path)
            for text in answers
            for section in parse_sections(text)[0]
        }
        new = {target for target, _ in changes if not target.exists()}
        quoted: list[tuple[str, str, int, int]] = []
        request = fix_request(
            self.check,
            result.output,
            self.root,
            changes,
            readable=lambda path: path in context.shown or (self.root / path).resolve() in new,
            quoted=quoted,
        )
        # what the request quotes, the model has now seen
        for path, text, first, last in quoted:
            if path.endswith(".py") and path not in context.full:
                self._saw_quoted(context, path, text, first, last)
        return (
            "Nothing written: the tests failed. Call apply_answer again with only the fix; the "
            "server keeps this answer and applies the fix on top of it (restart=true drops it)."
            "\n\n" + redacted(request)
        )

    def _saw_quoted(self, context: _Context, path: str, quoted: str, first: int, last: int) -> None:
        """Mark the functions inside the quoted lines as seen, but never refresh a
        file the model does not know as it is now."""
        try:
            current = self._current(path)
        except ServiceError:
            return
        if context.seen.get(path) != _hash(current):
            return
        here = [name for name, _ in _nodes(current)]
        there = [name for name, _ in _nodes(quoted)]
        names = {
            name
            for name, node in _nodes(quoted)
            if _within(node, first, last) and here.count(name) == 1 == there.count(name)
        }
        if names:
            context.extra.setdefault(path, set()).update(names)
            self._show(context, path, self._view(context, path, current), current)

    def _after_write(self, context: _Context, path: str, sections: list[Section]) -> None:
        """The model has seen what it wrote: keep those bodies in view."""
        try:
            text = self._current(path)
        except ServiceError:
            context.shown.pop(path, None)
            return
        if path.endswith(".py"):
            # only a name whose every definition is now just as the model sent it: what
            # was kept from the file in place of its guess, it has not seen
            sent = {
                ast.dump(node)
                for section in sections
                if section.path == path
                for _, node in _nodes(section.content)
            }
            now: dict[str, list[str]] = {}
            for name, node in _nodes(text):
                now.setdefault(name, []).append(ast.dump(node))
            written = {name for name, dumps in now.items() if sent.issuperset(dumps)}
            if written:
                context.extra.setdefault(path, set()).update(written)
        if path not in context.shown:  # a new file
            context.full.add(path)
            context.parts[-1].append(path)
        view = text if path in context.full else self._view(context, path, text)
        self._show(context, path, view, text)

    def _state(self, path: str) -> str | None:
        """A fingerprint of the file now; ``None`` without one."""
        target = safe_target(self.root, path)
        if target is None or not target.is_file():
            return None
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def _refusal(self, context: _Context, section: Section) -> str | None:  # noqa: PLR0911, PLR0912 - one reason each
        """Why this section is not written, or ``None``."""
        path = section.path
        target = None if path.replace("\\", "/").startswith("//") else safe_target(self.root, path)
        if target is None:
            return "outside the project, inside .git or not a file name"
        inside = target.relative_to(self.root)
        exists = target.is_file()
        # both as written and as the file system resolves it: a folder may be a link
        for parts in (path.split("/"), list(inside.parts)):
            why = self._protected([_folded(p) for p in parts if p != "."], exists)
            if why:
                return why
        if any((self.root / p / "pyvenv.cfg").is_file() for p in inside.parents if p.parts):
            return "installed packages are not written"
        if target.is_dir() or any((self.root / p).is_file() for p in inside.parents):
            return "a folder and a file of the same name"
        if _folded(target.name) == ".gitignore" and _unignores(target, section):
            return "it would let git list files that it ignores now; only add rules, without '!'"
        if not exists:
            return None
        if path not in context.shown:
            return f"you have not seen this file: call expand(['{path}']) first"
        try:
            current = self._current(path)
        except ServiceError as exc:
            return str(exc)
        if context.seen[path] != _hash(current):
            return f"changed since you saw it: call expand(['{path}']) again"
        if not section.partial:
            if path in context.large:
                return (
                    "too large to rewrite whole: send '## Patch:' with the changes (Python, "
                    "JavaScript, HTML, CSS), or edit it with your editor's own tools"
                )
            if context.shown[path].rstrip() != current.rstrip():
                return (
                    "you saw a compressed view of it: send '## Patch:' with the changed "
                    "definitions, or expand the file before rewriting it whole"
                )
        return None

    def _protected(self, parts: list[str], exists: bool) -> str | None:  # noqa: PLR0911 - one reason each
        if not parts:
            return "not a file name"
        name, folders = parts[-1], set(parts[:-1])
        if is_secret_name(name) or _SECRET_FOLDERS.intersection(folders):
            return "may hold secrets"
        if name in _AGENT_FILES or any(p.startswith(".") and p not in _DOT_WRITABLE for p in parts):
            return "settings and instructions of tools, editors and agents are not written"
        if _INSTALLED.intersection(folders):
            return "installed packages are not written"
        if not self.check:
            stem = name.split(".")[0]
            common = not exists and len(parts) == 1 and stem in _COMMON_COMMANDS
            if common and takes_the_place(parts, _COMMON_COMMANDS):
                return "would run instead of a common program when typed in this folder"
            return None
        if self._shadows(parts):
            return "would stand in for a program or module that the test command runs"
        if not self.allow_test_changes and self._part_of_gate(parts, exists):
            return (
                "tests and their settings are not changed while they decide what is written "
                "(the user can start the server with --allow-test-changes)"
            )
        return None

    def _shadows(self, parts: list[str]) -> bool:
        """A new file that Python or the shell would find before the real program
        or module, in the root or a folder the test command changes into:
        ``name.py``, ``name/__init__.py``, ``name.bat``."""
        if (self.root / "/".join(parts)).exists():
            return False
        module = parts[-1].endswith((".py", ".pyw", ".pyc", ".pyd"))
        return any(
            tuple(parts[: len(folder)]) == folder
            and len(parts) > len(folder)
            and takes_the_place(parts[len(folder) :], self._programs, _SHADOWED)
            for folder in self._folders
            # inside a package ``types.py`` is ``pkg.types``, not the standard module
            if not (module and folder and self.root.joinpath(*folder, "__init__.py").is_file())
        )

    def _part_of_gate(self, parts: list[str], exists: bool) -> bool:
        name = parts[-1]
        if name in _GATE_ALWAYS or _GATE_CONFIG.fullmatch(name):
            return True
        if name == "makefile" and self._programs & _MAKE:
            return True
        if name.startswith("vite.config.") and self._programs & _JAVASCRIPT:
            return True
        if not exists:
            return self._stands_in_for_a_module(parts)
        # ``spec`` also holds prose specifications
        folders = _TEST_FOLDERS - {"spec"} if name.endswith(_PROSE) else _TEST_FOLDERS
        return (
            bool(folders.intersection(parts[:-1]))
            or name in _GATE_EXISTING
            or _SETUP_FILE.fullmatch(name) is not None
            or _TEST_FILE.fullmatch(name) is not None
            or "/".join(parts) in self._check_files
        )

    def _stands_in_for_a_module(self, parts: list[str]) -> bool:
        """pytest imports a test folder's files before the project's: a new
        ``tests/shop.py`` would be tested in place of ``shop.py``."""
        stem, _, suffix = parts[-1].partition(".")
        if suffix != "py" or stem == "__init__" or not _TEST_FOLDERS.intersection(parts[:-1]):
            return False
        return any(
            (folder / f"{stem}.py").is_file() or (folder / stem / "__init__.py").is_file()
            for folder in (self.root, self.root / "src")
        )


_MARKS: Mapping[str, str] = {"new": "A", "changed": "M", "unchanged": "="}


def _folded(name: str) -> str:
    """A file name as the file system may compare it, so that another spelling of a
    protected name is not a way past the rules."""
    return unicodedata.normalize("NFKC", name.rstrip(". ")).casefold()


def _unignores(target: Path, section: Section) -> bool:
    """Whether this ``.gitignore`` drops a rule of the file or adds an exception:
    what git ignores is what the model is not shown."""
    rules = [line.strip() for line in section.content.splitlines()]
    old: list[str] = []
    if target.is_file():
        old = [line.strip() for line in target.read_text("utf-8", "replace").splitlines()]
    if any(rule.startswith("!") and rule not in old for rule in rules):
        return True
    return not section.partial and any(
        rule and not rule.startswith("#") and rule not in rules for rule in old
    )


def _nodes(code: str) -> list[tuple[str, ast.AST]]:
    """``(qualified name, node)`` of every outermost function and method."""
    try:
        tree = ast.parse(code.removeprefix("\ufeff"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    found: list[tuple[str, ast.AST]] = []
    stack: list[tuple[ast.AST, str]] = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found.append((prefix + child.name, child))
            elif isinstance(child, ast.ClassDef):
                stack.append((child, f"{prefix}{child.name}."))
            else:
                stack.append((child, prefix))
    return found


def _within(node: ast.AST, first: int, last: int) -> bool:
    start = getattr(node, "lineno", 0)
    return first <= start <= (getattr(node, "end_lineno", None) or start) <= last


def _without_secrets() -> dict[str, str]:
    """The environment for the tests, without keys, tokens and passwords: their
    output goes back to the model."""
    return {
        k: v
        for k, v in os.environ.items()
        if not _SECRET_VARIABLE.search(k) and not SECRET_TEXT.search(v)
    }


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _block(path: str, code: str) -> str:
    fence = "````" if "```" in code else "```"
    return f"{path}:\n{fence}\n{code.rstrip()}\n{fence}\n"
