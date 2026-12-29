"""Generation eval: how many tokens shrink saves on a large, realistic task.

The model gets a small but realistic FastAPI + JavaScript project
(``eval/generation/starter``, about 11k tokens) and a task that needs a long
answer: user accounts and personal todo lists from the database migration to
the frontend pages (``eval/generation/task.md``). The project is sent in five
variants, as in the quality eval: original, shrink level 1, 2, 3 and level 3
with ``--query`` (the task text as the query), plus level 3 with ``--brief``
(a note asking for a terse answer, which targets the output tokens), level 3
with ``--no-docs --brief`` (no docstrings or JSDoc left in the context either)
and level 3 with ``--brief`` plus a note after the task asking for SEARCH/REPLACE
edits instead of whole existing files (``+edits``), and the two notes that
``shrink apply`` undoes: ``+lazy`` (existing files come back shortened, with
stub bodies and ``...`` gaps) and ``+dedent`` (the context and the answer in a
compact layout: Python with one space per level, JS/HTML/CSS unindented).
``+keep`` leaves the functions the task names in code (``create_app()``) whole
in the context (``shrink --keep``), and ``+patch`` asks for ``## Patch:`` blocks.
``+query-expand`` names nothing by hand: the task text is the ``--query``, widened
by one call (``--expand 1``). ``edit`` is not built here at all: it is the output of
``shrink --edit "<task>"`` on the project, the command the README gives.
``original+edits`` is the baseline of an agent with an edit tool: the whole project,
answered with SEARCH/REPLACE edits.

For every answer it records input tokens (exact o200k_base and what the
provider counted), output tokens, whether the answer was cut off, the time it
took, and a simple completeness check that does not run anything: which of
the required files and endpoints are present and whether the Python parses.
With ``+edits`` the model gives changes to existing files as SEARCH/REPLACE
edits; they are applied to the starter project's real files (as a tool would)
and the checks run on the result; edits that do not apply are counted. With
``+lazy``, ``+dedent`` and ``+patch`` the answer goes through what
``shrink apply --context`` does, given the variant's own context: patches and
gaps are merged with the starter's files, and a function the model only saw as
a stub keeps the starter's code (counted as "invented bodies rejected"). Stubs
left with nothing to fill them in are counted (an unfinished answer, not a
saving).

Two accuracy columns: "Complete" is the keyword check (the required files and
endpoints are there), "Works" runs the app: the share of the behaviour checks
in ``eval/generation/functional.py`` that pass (needs
``pip install -r eval/requirements-generation.txt``).
Every answer stores a hash of its prompt: when shrink changes and a variant's
prompt is no longer the same, the next run moves that answer aside and asks again.

    python eval/run_generation.py --dry-run   # prompt sizes only, no network
    python eval/run_generation.py             # one request per variant
    python eval/run_generation.py --runs 3    # more runs to average the output
    python eval/run_generation.py --runs 3 --variants original,L3,L3+brief
    python eval/run_generation.py --runs 3 --variants L3+brief+lazy,L3+dedent+brief+lazy
    python eval/run_generation.py --report    # rebuild the table from saved answers
    python eval/run_generation.py --runs 5 --variants original,edit
    python eval/run_generation.py --runs 5 --variants original,edit --repair

``--repair`` sends every answer that does not work back to the model, at most twice,
as a follow-up in the same conversation: the request holds the prompt, the earlier
answers and what failed. After ``shrink --edit`` the failures come from ``shrink apply
--check``; without shrink they are pasted as a user would paste them. The table counts
the tokens of every request until the app works.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import functools
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "generation"))

import functional
import run_quality as rq
from corpus import python_version

from shrink.apply import answer_sections, apply_answer, context_files, merge_sections
from shrink.brief import BRIEF_NOTE, DEDENT_NOTE, EDITS_NOTE, LAZY_NOTE, PATCH_NOTE
from shrink.check import _tail, fix_request
from shrink.cli import task_names
from shrink.compressors.auto import AutoCompressor
from shrink.compressors.chain import ChainCompressor
from shrink.compressors.dedent import DedentCompressor
from shrink.compressors.keep import KeepCompressor
from shrink.compressors.nodocs import NoDocsCompressor
from shrink.document import Document
from shrink.edits import EditError, FileEdits, apply_edits, split_edits
from shrink.observability.stats import make_counter
from shrink.retrieval.planner import Planner

HERE = Path(__file__).resolve().parent
STARTER = HERE / "generation" / "starter"
TASK = HERE / "generation" / "task.md"
RESULTS = HERE / "results"
MAX_TOKENS = 16000
ALLOWED_ROOTS = ("backend/", "frontend/")
DEFAULT_REASONING = "low"  # what the earlier answers were asked with
REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high"]
VARIANTS = [
    *rq.VARIANTS,
    "L3+brief",
    "L3+no-docs+brief",
    "L3+brief+edits",
    "L3+brief+lazy",
    "L3+dedent+brief+lazy",
    "L3+keep+dedent+brief+patch",
    "L3+query-expand+dedent+brief+patch",
    # control: the full repository with the same instructions, no shrink
    "original+dedent+brief+patch",
    # shrink --task "<task>": the functions the task names keep their bodies too
    "L3+task+dedent+brief+patch",
    # no shrink, the model edits instead of rewriting files
    "original+edits",
    # shrink --edit "<task>", exactly what the command prints
    "edit",
]
#: Variants whose answers a user would write with ``shrink apply``.
APPLIED = ("+lazy", "+dedent", "+patch")
#: What tokens are compared with: the first of these that was run.
BASELINES = ("original", "original+edits")
#: Follow-up requests an answer that does not work may get.
MAX_ROUNDS = 2
_FENCE = re.compile(r"^```[^\n]*\n(.*?)^```", re.M | re.S)

TASKS = ("taskboard", "pricewatch", "click")
TASK_NAME = "taskboard"
TASK_TITLE = "accounts and todo lists, backend to frontend, in a FastAPI + JS starter project"

SYSTEM = (
    "You are a senior full-stack engineer working in an existing repository. "
    "Read the repository files you are given, follow their conventions, reuse their helpers "
    "and implement the task completely. Answer only with the files, in the requested format."
)

# What a complete answer contains: (description, check on {path: content}).
CHECKS: list[tuple[str, Any]] = [
    ("auth router file", lambda f: _find(f, "backend/app/routers/auth.py")),
    ("todos router file", lambda f: _find(f, "backend/app/routers/todos.py")),
    ("todos migration", lambda f: re.search(r"create\s+table\s+todos", _all(f), re.I)),
    ("routers registered", lambda f: "auth.router" in _all(f) and "todos.router" in _all(f)),
    (
        "register/login/me",
        lambda f: all(r in _get(f, "auth.py") for r in ("/register", "/login", "/me")),
    ),
    (
        "password helpers used",
        lambda f: "hash_password" in _all(f) and "verify_password" in _all(f),
    ),
    (
        "todo PATCH and DELETE",
        lambda f: "patch" in _get(f, "todos.py") and "delete" in _get(f, "todos.py"),
    ),
    ("todos are per user", lambda f: "get_current_user" in _get(f, "todos.py")),
    ("paginated list", lambda f: "paginate" in _get(f, "todos.py")),
    ("login page", lambda f: _find(f, "frontend/login.html") and _find(f, "frontend/js/login.js")),
    ("todos page", lambda f: _find(f, "frontend/todos.html") and _find(f, "frontend/js/todos.js")),
    ("frontend uses apiFetch", lambda f: "apifetch" in _get(f, "todos.js")),  # _get lowercases
]


PRICEWATCH_CHECKS: list[tuple[str, Any]] = [
    ("beta store", lambda f: _find(f, "backend/app/stores/beta.py")),
    ("gamma store", lambda f: _find(f, "backend/app/stores/gamma.py")),
    (
        "stores registered",
        lambda f: (
            "beta" in _get(f, "stores/__init__.py") and "gamma" in _get(f, "stores/__init__.py")
        ),
    ),
    ("matching module", lambda f: _find(f, "backend/app/matching.py")),
    ("compare router file", lambda f: _find(f, "backend/app/routers/compare.py")),
    ("router registered", lambda f: "compare.router" in _get(f, "main.py")),
    (
        "price history migration",
        lambda f: re.search(r"create\s+table\s+price_history", _all(f), re.I),
    ),
    ("history endpoint", lambda f: "/history" in _get(f, "compare.py")),
    (
        "compare page",
        lambda f: _find(f, "frontend/compare.html") and _find(f, "frontend/js/compare.js"),
    ),
    ("frontend uses apiFetch", lambda f: "apifetch" in _get(f, "compare.js")),
]


CLICK_CHECKS: list[tuple[str, Any]] = [
    ("command aliases", lambda f: "aliases" in _get(f, "core.py")),
    ("duration type", lambda f: "durationparamtype" in _get(f, "types.py")),
    ("exported", lambda f: "duration" in _get(f, "__init__.py")),
]


def select_task(name: str) -> None:
    """Point the module at one task: its starter project, task text, checks and results."""
    global STARTER, TASK, RESULTS, CHECKS, functional, TASK_NAME, TASK_TITLE  # noqa: PLW0603
    global ALLOWED_ROOTS  # noqa: PLW0603
    if name == "taskboard":
        return
    folder = HERE / "generation" / name
    STARTER, TASK, RESULTS = folder / "starter", folder / "task.md", HERE / "results" / name
    CHECKS = PRICEWATCH_CHECKS
    TASK_NAME = name
    TASK_TITLE = (
        "compare the price of a product across stores, backend to frontend, "
        "in a FastAPI + JS starter project"
    )
    spec = importlib.util.spec_from_file_location(f"functional_{name}", folder / "functional.py")
    assert spec is not None and spec.loader is not None
    functional = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(functional)
    if name == "click":  # a larger repository: the installed click package
        CHECKS = CLICK_CHECKS
        ALLOWED_ROOTS = ("click/",)
        TASK_TITLE = "command aliases and a duration type in the click package"
        functional.materialize()


def _find(files: dict[str, str], path: str) -> bool:
    return path in files


def _all(files: dict[str, str]) -> str:
    return "\n".join(files.values())


def _get(files: dict[str, str], name: str) -> str:
    return "\n".join(text for path, text in files.items() if path.endswith(name)).lower()


@dataclass(frozen=True)
class Answer:
    files: dict[str, str]
    rejected: list[str]  # paths outside the repository or otherwise unsafe
    edits: int = 0  # SEARCH/REPLACE edits in the answer (+edits)
    edits_failed: int = 0
    problems: tuple[str, ...] = ()  # why edits did not apply
    reverted: int = 0  # invented bodies shrink apply rejected
    restored: int = 0  # files where shrink apply filled something in (+lazy)
    restore_failed: int = 0  # files shrink apply could not merge
    stubs_left: int = 0  # function bodies left as `...` with nothing to fill them in


def starter_files() -> list[tuple[str, str]]:
    return [
        (path.relative_to(STARTER).as_posix(), path.read_text(encoding="utf-8"))
        for path in sorted(STARTER.rglob("*"))
        if path.is_file()
    ]


def task_text() -> str:
    return TASK.read_text(encoding="utf-8")


def build_context(variant: str) -> str:
    """The repository as files-to-prompt text, compressed like the quality eval;
    ``+brief`` adds the note ``shrink --brief`` writes after its output."""
    if variant == "edit":
        return edit_context(str(STARTER), task_text())
    corpus = rq.Corpus(TASK_NAME, starter_files(), [{"q": task_text()}])
    # The edits, lazy and patch notes go after the task.
    for suffix in ("+edits", "+lazy", "+patch"):
        variant = variant.removesuffix(suffix)
    note = BRIEF_NOTE if variant.endswith("+brief") else ""
    base, *features = variant.removesuffix("+brief").split("+")
    if base == "original" and features:
        if "dedent" not in features:
            return rq.build_context(corpus, "original") + note
        # the note asks for the compact layout, so the files are shown in it
        return framed([DedentCompressor().compress(d, 1) for d in starter_documents()]) + note
    if features and features != ["query"]:
        return context_with(int(base[1]), features) + note
    return rq.build_context(corpus, variant.removesuffix("+brief")) + note


def starter_documents() -> list[Document]:
    return [Document(text, path=label) for label, text in starter_files()]


def framed(docs: list[Document]) -> str:
    """Files as ``files-to-prompt`` prints them."""
    return "".join(f"{doc.path}\n---\n{doc.text.rstrip()}\n---\n" for doc in docs)


@functools.lru_cache
def edit_context(starter: str, task: str) -> str:
    """``files-to-prompt | shrink --edit TASK``, run as a user runs it. The arguments
    are only the cache key: the command reads the current task's files."""
    done = subprocess.run(
        [sys.executable, "-m", "shrink", "--edit", task],
        input=framed(starter_documents()).encode("utf-8"),
        capture_output=True,
        check=True,
    )
    return done.stdout.decode("utf-8").replace("\r\n", "\n")


def named_in_task() -> frozenset[str]:
    """The functions the task names in code (``create_app()``): what a user would
    pass to ``shrink --keep``."""
    return frozenset(re.findall(r"`(\w+)\(\)`", task_text()))


def context_with(level: int, features: list[str]) -> str:
    """``shrink --level N`` with ``--keep``, ``--query --expand``, ``--no-docs`` or
    ``--dedent`` over the starter, framed like the other variants."""
    steps: list[Any] = [AutoCompressor()]
    if "no-docs" in features:
        steps.append(NoDocsCompressor())
    if "dedent" in features:
        steps.append(DedentCompressor())
    compressor: Any = ChainCompressor(steps)
    if "keep" in features:
        compressor = KeepCompressor(compressor, named_in_task())
    if "task" in features:  # shrink --task "<task text>" --keep create_app
        compressor = KeepCompressor(compressor, named_in_task() | task_names(task_text()))
    docs = starter_documents()
    if "query-expand" in features:
        plans = Planner(query=task_text(), expand=1).plan(docs, level, compressor.compress)
        docs = [plan.output or plan.doc for plan in plans]
    else:
        docs = [compressor.compress(doc, level) for doc in docs]
    return framed(docs)


def build_prompt(context: str) -> str:
    return f"Repository files:\n\n{context}\nTask:\n\n{task_text()}"


def prompt_for(variant: str) -> str:
    """``+edits``/``+lazy``: their note after the task (which asks for complete
    files), where an agent proxy would add it; ``+dedent`` asks for the compact
    layout there too."""
    prompt = build_prompt(build_context(variant))
    if variant.endswith("+edits"):
        return prompt + EDITS_NOTE
    dedent = DEDENT_NOTE if "+dedent" in variant else ""
    if variant.endswith("+lazy"):
        return prompt + dedent + LAZY_NOTE
    if variant.endswith("+patch"):
        return prompt + dedent + PATCH_NOTE
    return prompt


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def is_current(path: Path, prompt: str, reasoning: str = DEFAULT_REASONING) -> bool:
    """Was the saved answer given for exactly this prompt and reasoning setting?"""
    record = json.loads(path.read_text(encoding="utf-8"))
    return bool(
        record.get("prompt_sha256") == prompt_hash(prompt)
        and record.get("reasoning", DEFAULT_REASONING) == reasoning
    )


def safe_path(path: str) -> bool:
    """Only relative paths inside backend/ or frontend/, no '..' and no drive letters."""
    normal = path.strip().replace("\\", "/")
    return (
        bool(normal)
        and not normal.startswith("/")
        and ":" not in normal
        and ".." not in normal.split("/")
        and normal.startswith(ALLOWED_ROOTS)
    )


def apply_file_edits(
    files: dict[str, str], file_edits: list[FileEdits], starter: dict[str, str]
) -> tuple[int, int, list[str]]:
    """Apply the edit sections to ``files``; ``(edits, failed, why they failed)``."""
    edits = failed = 0
    problems: list[str] = []
    for item in file_edits:
        path = item.path.replace("\\", "/")
        edits += len(item.edits) + item.malformed
        if item.malformed:  # an edit tool refuses it: the markers are not file content
            failed += item.malformed
            problems.append(
                f"{path}: {item.malformed} edit block(s) not in the SEARCH / ======= / REPLACE"
                " form and not applied"
            )
            if not item.edits:
                continue
        current = files.get(path, starter.get(path))
        whole = _FENCE.search(item.body)
        if not item.edits and whole is not None and safe_path(path):
            files[path] = whole.group(1)  # an "Edit" section holding the whole file
            continue
        if not safe_path(path) or current is None or not item.edits:
            failed += max(len(item.edits), 1)
            problems.append(f"{path}: not an edit of a file in the project")
            continue
        # one by one, as an edit tool does: a miss does not undo the others
        changed = current
        for edit in item.edits:
            try:
                changed = apply_edits(changed, [edit])
            except EditError as exc:
                failed += 1
                first = edit.search.strip().splitlines()[0] if edit.search.strip() else ""
                why = str(exc).partition(": ")[2]
                problems.append(f"{path}: the edit starting {first!r} was not applied: {why}")
        if changed != current:
            files[path] = changed
    return edits, failed, problems


def parse_answer(
    text: str, shown: dict[str, str] | None = None, base: dict[str, str] | None = None
) -> Answer:
    """Split '## File: path' + fenced block answers into files; apply '## Edit: path'
    SEARCH/REPLACE blocks to the files of ``base`` (the starter project's), as a tool
    would.
    ``shown`` (the files of the context): merge every section as
    ``shrink apply --context`` does."""
    files: dict[str, str] = {}
    rejected: list[str] = []
    text, file_edits = split_edits(text)
    sections = []
    for section in answer_sections(text):
        if safe_path(section.path):
            sections.append(section)
            files[section.path] = section.content
        else:
            rejected.append(section.path)
    starter = dict(starter_files()) if base is None else base
    edits, failed, problems = apply_file_edits(files, file_edits, starter)
    if shown is None:
        return Answer(files, rejected, edits, failed, tuple(problems))
    merged, errors = merge_sections(sections, starter.get, shown)
    reports = [result.report for result in merged.values()]
    files.update({path: result.text for path, result in merged.items()})
    for path in errors:  # shrink apply would not write this file
        files.pop(path, None)
    return Answer(
        files,
        rejected,
        edits,
        failed,
        tuple(problems),
        restored=sum(report.restored for report in reports),
        restore_failed=len(errors),
        stubs_left=sum(len(report.unresolved) for report in reports),
        reverted=sum(len(report.reverted) for report in reports),
    )


def completeness(answer: Answer) -> dict[str, Any]:
    passed = [name for name, check in CHECKS if check(answer.files)]
    python = [text for path, text in answer.files.items() if path.endswith(".py")]
    parsed = 0
    for source in python:
        try:
            ast.parse(source)
            parsed += 1
        except SyntaxError:
            pass
    return {
        "files": len(answer.files),
        "rejected": answer.rejected,
        "checks_passed": passed,
        "checks_total": len(CHECKS),
        "python_files": len(python),
        "python_valid": parsed,
        "edits": answer.edits,
        "edits_failed": answer.edits_failed,
        "reverted": answer.reverted,
        "restored": answer.restored,
        "restore_failed": answer.restore_failed,
        "stubs_left": answer.stubs_left,
    }


def is_applied(variant: str) -> bool:
    return variant == "edit" or any(feature in variant for feature in APPLIED)


def answer_of(variant: str, content: str) -> Answer:
    """The files of an answer as the variant's tooling would write them."""
    if not is_applied(variant):
        return parse_answer(content)
    return parse_answer(content, shown=context_files(build_context(variant)))


def works(files: dict[str, str]) -> dict[str, str | None] | None:
    """:func:`functional.run_checks`, remembered per answer: a run takes seconds."""
    if not functional.available():
        return None
    checker = Path(functional.__file__).read_bytes()
    key = hashlib.sha256(checker + json.dumps(files, sort_keys=True).encode()).hexdigest()
    cache = RESULTS / ".works-cache.json"
    known = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if key not in known:
        known[key] = functional.run_checks(files)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known), encoding="utf-8")
    result: dict[str, str | None] = known[key]
    return result


def report_path(model: str) -> Path:
    """``generation.md`` for the default model, ``generation-<model>.md`` for others."""
    if model == rq.DEFAULT_MODEL:
        return RESULTS / "generation.md"
    slug = re.sub(r"[^\w.-]+", "_", model)
    return RESULTS / f"generation-{slug}.md"


def raw_path(model: str, variant: str, run: int) -> Path:
    slug = re.sub(r"[^\w.-]+", "_", model)
    return RESULTS / "raw-generation" / slug / f"{variant.replace('+', '_')}--{run}.json"


def archive(model: str, variant: str) -> None:
    folder = raw_path(model, "x", 0).parent
    moved = 0
    for path in sorted(folder.glob(f"{variant.replace('+', '_')}--*.json")):
        # one folder per prompt, so answers to different prompts never overwrite each other
        sha = json.loads(path.read_text(encoding="utf-8")).get("prompt_sha256") or "unknown"
        target = folder / "previous" / variant.replace("+", "_") / sha
        target.mkdir(parents=True, exist_ok=True)
        name, n = path.name, 1
        while (target / name).exists():
            n += 1
            name = f"{path.stem}-{n}.json"
        path.replace(target / name)
        moved += 1
    target = folder / "previous" / variant.replace("+", "_")
    print(f"{moved} saved answer(s) for {variant} moved to {target}")


class Progress:
    """Show how much of a long answer has arrived, at most once a second."""

    def __init__(self, started: float) -> None:
        self.started = started
        self.shown = 0.0

    def __call__(self, chars: int) -> None:
        now = time.perf_counter()
        if now - self.shown >= 1.0:
            self.shown = now
            elapsed = now - self.started
            print(f"\r  receiving: {chars} characters, {elapsed:.0f} s", end="", flush=True)


def drop_stale(
    model: str, variant: str, runs: int, prompt: str, reasoning: str = DEFAULT_REASONING
) -> None:
    """Move a variant's answers aside if any of them was given for another prompt."""
    saved = [raw_path(model, variant, n) for n in range(1, runs + 1)]
    if any(path.is_file() and not is_current(path, prompt, reasoning) for path in saved):
        print(f"{variant:<9} the prompt or reasoning changed since the saved answer; asking again")
        archive(model, variant)


def run(
    model: str,
    runs: int,
    dry_run: bool,
    only: list[str] | None = None,
    reasoning: str = DEFAULT_REASONING,
) -> None:
    counter = make_counter()
    if counter.approximate:
        print("note: no exact tokenizer here (shrink --download tokenizer); counts are estimates")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not dry_run and not key:
        sys.exit("set OPENROUTER_API_KEY first (or use --dry-run)")
    original = counter.count(prompt_for("original"))
    calls = 0
    for variant in [v for v in VARIANTS if not only or v in only]:
        prompt = prompt_for(variant)
        tokens = counter.count(prompt)
        if dry_run:
            print(
                f"{variant:<9} {tokens:>7} tokens  ({(tokens - original) / original * 100:+.1f}%)"
            )
            continue
        drop_stale(model, variant, runs, prompt, reasoning)
        for number in range(1, runs + 1):
            path = raw_path(model, variant, number)
            if path.is_file():
                continue
            if calls:
                time.sleep(rq.PAUSE)
            started = time.perf_counter()
            print(f"{variant:<9} run {number}: asking the model...", flush=True)
            try:
                reply = rq.ask(
                    model,
                    prompt,
                    key,
                    system=SYSTEM,
                    max_tokens=MAX_TOKENS,
                    on_chunk=Progress(started),
                    reasoning=reasoning,
                )
            except rq.DailyLimitError as exc:
                print(f"daily limit reached, run again tomorrow to continue: {exc}")
                report(model)
                return
            except rq.TemporaryLimitError as exc:
                print(f"{model} is still busy after retries: {str(exc)[:160]}; run again later")
                report(model)
                return
            calls += 1
            choice = reply["choices"][0]
            record = {
                "model": model,
                "variant": variant,
                "run": number,
                "prompt_sha256": prompt_hash(prompt),
                "reasoning": reasoning,
                "seconds": round(time.perf_counter() - started, 1),
                "finish_reason": choice.get("finish_reason", ""),
                "usage": reply.get("usage", {}),
                "content": choice["message"].get("content") or "",
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
            )
            seconds, reason = record["seconds"], record["finish_reason"]
            print(f"\r{variant:<9} run {number}: saved ({seconds} s, {reason})" + " " * 20)
    if dry_run:
        print(f"{len(only or VARIANTS) * runs} request(s) for {runs} run(s) per variant")
    else:
        report(model)


def percent(new: float, base: float) -> str:
    return f"{(new - base) / base * 100:+.1f}%" if base else "—"


@dataclass(frozen=True)
class Row:
    """What the table says about one variant's answers, and why some of them fail."""

    cells: list[str]
    total: float
    missing: list[str]  # keyword checks that failed, one line per answer
    broken: list[str]  # behaviour checks that failed, one line per answer


def _restored_cell(variant: str, checks: list[dict[str, Any]]) -> str:
    if not is_applied(variant):
        return "—"
    parts = [f"{sum(c['restored'] for c in checks)} files"]
    for key, label in (
        ("restore_failed", "failed"),
        ("reverted", "invented bodies rejected"),
        ("stubs_left", "stubs left"),
    ):
        if count := sum(c[key] for c in checks):
            parts.append(f"{count} {label}")
    return ", ".join(parts)


def _works_cell(variant: str, answers: list[Answer]) -> tuple[str, list[str]]:
    results = [result for a in answers if (result := works(a.files)) is not None]
    if not results:
        return "—", []
    share = mean(sum(why is None for why in r.values()) / len(r) for r in results)
    broken = [
        f"{variant}: {'; '.join(sorted(name for name, why in r.items() if why))}"
        for r in results
        if any(r.values())
    ]
    return f"{share * 100:.0f}%", broken


def summarise(variant: str, records: list[dict[str, Any]], input_tokens: int) -> Row:
    counter = make_counter()
    output = mean(
        float(r["usage"].get("completion_tokens") or counter.count(r["content"])) for r in records
    )
    answers = [answer_of(variant, r["content"]) for r in records]
    checks = [completeness(answer) for answer in answers]
    complete = mean(len(c["checks_passed"]) / c["checks_total"] for c in checks) * 100
    passing, broken = _works_cell(variant, answers)
    py_total = sum(c["python_files"] for c in checks)
    py_ok = sum(c["python_valid"] for c in checks)
    edits = sum(c["edits"] for c in checks)
    applied = f"{edits - sum(c['edits_failed'] for c in checks)}/{edits}" if edits else "—"
    cut = sum(1 for r in records if r.get("finish_reason") == "length")
    missing = [
        f"{variant}: {', '.join(sorted({n for n, _ in CHECKS} - set(c['checks_passed'])))}"
        for c in checks
        if len(c["checks_passed"]) < c["checks_total"]
    ]
    cells = [
        f"{output:.0f}",
        f"{input_tokens + output:.0f}",
        "",  # total saved: needs the original's total
        f"{cut}/{len(records)}",
        f"{complete:.0f}%",
        passing,
        f"{py_ok}/{py_total}",
        applied,
        _restored_cell(variant, checks),
        f"{mean(r['seconds'] for r in records):.0f}",
    ]
    return Row(cells, input_tokens + output, missing, broken)


# ------------------------------------------------------------------ fix rounds
# An answer that does not work goes back to the model in the same conversation, with
# what failed, until the app works or MAX_ROUNDS follow-ups were used.


@dataclass(frozen=True)
class State:
    """The project after some answers, and what is still wrong with it."""

    files: dict[str, str]
    problems: list[str]  # answers that could not be applied
    results: dict[str, str | None]  # behaviour checks
    unseen: tuple[tuple[str, str], ...] = ()  # (path, function) kept: shown as a stub

    @property
    def green(self) -> bool:
        # what shrink apply refused has no results; an edit that missed is no
        # failure if the app works without it
        return bool(self.results) and not any(self.results.values())


def _applied_by_shrink(
    variant: str, answers: list[str]
) -> tuple[dict[str, str], list[str], tuple[tuple[str, str], ...]]:
    """``shrink apply first.md fix.md --context context.txt --check ...`` in a copy of
    the starter project: the files it would write, or why it would write nothing."""
    merged: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="shrink-eval-") as tmp:
        root = Path(tmp).resolve()
        for path, text in starter_files():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text, encoding="utf-8", newline="\n")

        def check(changes: list[tuple[Path, bytes]]) -> bool:
            for target, data in changes:
                path = target.relative_to(root).as_posix()
                if safe_path(path):
                    merged[path] = data.decode("utf-8-sig").replace("\r\n", "\n")
            return True

        with contextlib.redirect_stderr(io.StringIO()):
            reports, errors = apply_answer(
                answers[0],
                root,
                dry_run=True,
                context=build_context(variant),
                fixes=answers[1:],
                check=check,
            )
    unseen = tuple((r.path, name) for r in reports for name in r.reverted)
    return merged, errors, unseen


def state_after(variant: str, answers: list[str]) -> State:
    unseen: tuple[tuple[str, str], ...] = ()
    if is_applied(variant):
        # an answer that cannot be applied wrote nothing: it is left out of the
        # next ``shrink apply``, and the model is asked for its change again
        files, problems, accepted = {}, [], []
        for answer in answers:
            merged, problems, rejected = _applied_by_shrink(variant, [*accepted, answer])
            if not problems:
                accepted.append(answer)
                files, unseen = merged, rejected
    else:
        files, problems = {}, []
        current = dict(starter_files())
        for content in answers:
            answer = parse_answer(content, base=current)
            files.update(answer.files)
            current.update(answer.files)
            problems = list(answer.problems)  # only the latest answer's: it replaces them
    results = {} if problems and is_applied(variant) else (works(files) or {})
    return State(files, problems, results, unseen)


_SEP = r"(?:\\{1,2}|/)"  # in a repr a backslash is doubled
_WORK_DIR = re.compile(rf"[A-Za-z]:{_SEP}[^\s'\"()]*?shrink-eval-\w+{_SEP}(?:project{_SEP})?")
_HOME = re.compile(rf"(?:[A-Za-z]:{_SEP}Users|/home|/Users){_SEP}[^\\/\s'\"]+")


def without_local_paths(text: str) -> str:
    """Test output goes to the model's provider: no folders of this machine in it."""
    text = _WORK_DIR.sub("", text)
    for folder in (HERE.parent, Path(sys.prefix), Path(sys.base_prefix)):
        for spelled in (str(folder), folder.as_posix(), str(folder).replace("\\", "\\\\")):
            text = text.replace(spelled, "<local>")
    return _HOME.sub("~", text)


def failures_text(state: State) -> str:
    lines = [f"could not apply: {problem}" for problem in state.problems]
    lines += [f"FAILED {name}: {why}" for name, why in state.results.items() if why]
    return without_local_paths(_tail("\n".join(lines)))


def fix_text(variant: str, state: State) -> str:
    """What the user sends back: the text ``shrink apply --check`` prints, or, without
    shrink, the failures with a plain request."""
    if is_applied(variant) and state.problems:
        fence = "`" * 3
        return (
            "Your last answer could not be applied, so nothing of it was used:\n"
            f"{fence}\n{failures_text(state)}\n{fence}\n\n"
            "Send its whole change again, in the same format.\n"
        )
    if is_applied(variant):
        changes = [(STARTER / path, text.encode()) for path, text in state.files.items()]
        return fix_request(
            "the project's behaviour tests",
            failures_text(state),
            STARTER,
            changes,
            kept=state.unseen,
        )
    fence = "`" * 3
    how = (
        "with your changes in the same format as before"
        if variant.endswith("+edits")
        else "with the files you need to change, each in full, in the same format as before"
    )
    return (
        "The code in your answer does not work yet. Fix it.\n\n"
        f"Test output:\n{fence}\n{failures_text(state)}\n{fence}\n\n"
        f"Answer only {how}. Your previous answer stays applied: the fix goes on top of it.\n"
    )


def round_prompt(variant: str, answers: list[str], requests: list[str]) -> str:
    """The whole conversation a follow-up sends: every request is billed for it."""
    parts = [prompt_for(variant)]
    for answer, request in zip(answers, requests, strict=True):
        parts.append(f"## Your previous answer\n\n{answer}\n\n{request}")
    return "\n\n".join(parts)


def repair_path(model: str, variant: str, run: int, number: int = 1) -> Path:
    path = raw_path(model, variant, run)
    return path.parent / "repairs" / str(number) / path.name


@dataclass(frozen=True)
class Chain:
    """One task: the first answer and the follow-ups saved for it."""

    records: list[dict[str, Any]]
    requests: list[str]

    @property
    def answers(self) -> list[str]:
        return [record["content"] for record in self.records]


def load_chain(model: str, variant: str, run: int) -> Chain | None:
    """``None`` without an answer to the current prompt. A follow-up that no longer
    continues the conversation before it is ignored."""
    first = raw_path(model, variant, run)
    if not first.is_file():
        return None
    record = json.loads(first.read_text(encoding="utf-8"))
    if record.get("prompt_sha256") != prompt_hash(prompt_for(variant)):
        return None
    chain = Chain([record], [])
    for number in range(1, MAX_ROUNDS + 1):
        path = repair_path(model, variant, run, number)
        if not path.is_file():
            break
        fix = json.loads(path.read_text(encoding="utf-8"))
        prompt = round_prompt(variant, chain.answers, [*chain.requests, fix["request"]])
        if fix.get("prompt_sha256") != prompt_hash(prompt):
            break
        chain = Chain([*chain.records, fix], [*chain.requests, fix["request"]])
    return chain


def repair(model: str, variants: list[str], runs: int, reasoning: str) -> None:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        sys.exit("set OPENROUTER_API_KEY first")
    if not functional.available():
        sys.exit("--repair needs the behaviour checks: pip install -r eval/requirements-...")
    calls = 0
    for variant in variants:
        for run_number in range(1, runs + 1):
            chain = load_chain(model, variant, run_number)
            if chain is None:
                print(f"{variant} run {run_number}: no answer to the current prompt; run it first")
                continue
            if chain.records[0].get("reasoning", DEFAULT_REASONING) != reasoning:
                print(f"{variant} run {run_number}: asked with another --reasoning")
                continue
            while len(chain.requests) < MAX_ROUNDS:
                state = state_after(variant, chain.answers)
                if state.green:
                    break
                request = fix_text(variant, state)
                prompt = round_prompt(variant, chain.answers, [*chain.requests, request])
                number = len(chain.requests) + 1
                if calls:
                    time.sleep(rq.PAUSE)
                started = time.perf_counter()
                print(f"{variant:<9} run {run_number}: asking for fix {number}...", flush=True)
                try:
                    reply = rq.ask(model, prompt, key, system=SYSTEM, max_tokens=MAX_TOKENS,
                                   on_chunk=Progress(started), reasoning=reasoning)  # fmt: skip
                except (rq.DailyLimitError, rq.TemporaryLimitError) as exc:
                    print(f"stopped: {str(exc)[:160]}; run again later")
                    return
                calls += 1
                choice = reply["choices"][0]
                fix = {
                    "variant": f"{variant}+repair",
                    "run": run_number,
                    "round": number,
                    "request": request,
                    "prompt_sha256": prompt_hash(prompt),
                    "seconds": round(time.perf_counter() - started, 1),
                    "finish_reason": choice.get("finish_reason", ""),
                    "usage": reply.get("usage", {}),
                    "input_tokens": make_counter().count(prompt),
                    "content": choice["message"].get("content") or "",
                }
                path = repair_path(model, variant, run_number, number)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(
                    json.dumps(fix, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
                )
                print(f"\r{variant:<9} run {run_number}: fix {number} saved" + " " * 30)
                chain = Chain([*chain.records, fix], [*chain.requests, request])


@dataclass(frozen=True)
class Outcome:
    """What one task cost and whether it ended with a working app."""

    tokens: float  # input and output of every request
    green_at_once: bool
    green: bool
    fixes: int


def outcome(variant: str, chain: Chain, input_tokens: int) -> Outcome | None:
    """``None`` while the task is unfinished: not working, with follow-ups left."""
    at_once = state_after(variant, chain.answers[:1]).green
    green = at_once if len(chain.records) == 1 else state_after(variant, chain.answers).green
    if not green and len(chain.requests) < MAX_ROUNDS:
        return None
    counter = make_counter()
    tokens = 0.0
    for number, record in enumerate(chain.records):
        out = record["usage"].get("completion_tokens") or counter.count(record["content"])
        tokens += (record["input_tokens"] if number else input_tokens) + float(out)
    return Outcome(tokens, at_once, green, len(chain.requests))


def efforts_of(records: list[dict[str, Any]]) -> list[str]:
    """The reasoning settings answers were asked with. Hidden thinking is billed as
    output, so only rows with the same setting are compared."""
    return sorted({r.get("reasoning", DEFAULT_REASONING) for r in records})


def repair_lines(model: str, inputs: dict[str, int]) -> list[str]:
    """One row per variant whose tasks are all finished: tokens to a working app."""
    if not functional.available():
        return []
    finished: dict[str, list[Outcome]] = {}
    efforts: dict[str, list[str]] = {}
    for variant in VARIANTS:
        chains = [c for n in range(1, 10) if (c := load_chain(model, variant, n)) is not None]
        outcomes = [outcome(variant, chain, inputs[variant]) for chain in chains]
        done = [o for o in outcomes if o is not None]
        if done and len(done) == len(outcomes):
            finished[variant] = done
            efforts[variant] = efforts_of([c.records[0] for c in chains])
    if not any(o.fixes for done in finished.values() for o in done):
        return []  # nothing was sent back yet
    base = {name: mean(o.tokens for o in finished[name]) for name in BASELINES if name in finished}
    rows = []
    for variant, done in finished.items():
        tokens = mean(o.tokens for o in done)
        working = [o.tokens for o in done if o.green]
        same = {name for name in base if efforts[name] == efforts[variant]}
        cells = [
            variant if same or not base else f"{variant} (reasoning {', '.join(efforts[variant])})",
            f"{sum(o.green_at_once for o in done)}/{len(done)}",
            f"{sum(o.green for o in done)}/{len(done)}",
            f"{mean(o.fixes for o in done):.1f}",
            f"{tokens:.0f}",
            f"{mean(working):.0f}" if working else "—",
            *[percent(tokens, base[name]) if name in same else "—" for name in BASELINES],
        ]
        rows.append(f"| {' | '.join(cells)} |")
    return [
        "",
        "## Tokens to a working app",
        "",
        f"An answer that does not work goes back in the same conversation, at most {MAX_ROUNDS} "
        "times. A task works when every behaviour check passes. Tokens: input and output of "
        "all its requests, mean over all tasks, the ones that never worked included.",
        "",
        "| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only"
        " | vs original | vs original+edits |",
        "| --- " + "| ---: " * 7 + "|",
        *rows,
    ]


def load_records(model: str, prompts: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {v: [] for v in VARIANTS}
    for path in sorted(raw_path(model, "x", 0).parent.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        variant = record.get("variant")
        if variant in rows:
            record["current"] = record.get("prompt_sha256") == prompt_hash(prompts[variant])
            rows[variant].append(record)
    return rows


def report(model: str) -> None:
    counter = make_counter()
    prompts = {v: prompt_for(v) for v in VARIANTS}
    rows = load_records(model, prompts)
    inputs = {v: counter.count(prompts[v]) for v in VARIANTS}
    efforts = sorted(
        {r.get("reasoning", DEFAULT_REASONING) for records in rows.values() for r in records}
    )
    lines = [
        "# Generation eval",
        "",
        f"Model `{model}` via OpenRouter, {python_version()}. Task: {TASK_TITLE}.",
        f"Reasoning effort: {', '.join(efforts) or DEFAULT_REASONING}. "
        f"Input tokens: whole prompt, {counter.name}{' (estimate)' if counter.approximate else ''}."
        " Output tokens: as counted by the provider (mean over runs).",
        "",
        "| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete"
        " | Works | Python parses | Edits applied | Restored | Time, s |",
        "| --- " + "| ---: " * 12 + "|",
    ]
    bases = [v for v in BASELINES if rows.get(v)]
    base_total = summarise(bases[0], rows[bases[0]], inputs[bases[0]]).total if bases else 0.0
    missing: list[str] = []
    broken: list[str] = []
    for variant in VARIANTS:
        records = rows[variant]
        if not records:
            continue
        label = variant if all(r["current"] for r in records) else f"{variant} (stale)"
        row = summarise(variant, records, inputs[variant])
        comparable = not bases or efforts_of(records) == efforts_of(rows[bases[0]])
        if not comparable:
            label += f" (reasoning {', '.join(efforts_of(records))})"
        row.cells[2] = percent(row.total, base_total) if comparable else "—"
        cells = [label, str(inputs[variant]), percent(inputs[variant], inputs["original"])]
        lines.append(f"| {' | '.join(cells + row.cells)} |")
        missing += row.missing
        broken += row.broken
    if any(not r["current"] for records in rows.values() for r in records):
        lines += [
            "",
            "(stale): the answer was given for an older prompt (shrink has changed since); "
            "run the eval again to replace it.",
        ]
    lines += repair_lines(model, inputs)
    if missing:
        lines += ["", "## Missing parts", ""] + [f"- {item}" for item in missing]
    if broken:
        lines += ["", "## Failed behaviour checks (one line per answer)", ""]
        lines += [f"- {item}" for item in broken]
    if not functional.available():
        lines += ["", "Works needs: pip install -r eval/requirements-generation.txt"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = "\n".join(lines) + "\n"
    report_path(model).write_text(out, encoding="utf-8", newline="\n")
    print(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=rq.DEFAULT_MODEL)
    parser.add_argument("--task", choices=TASKS, default="taskboard", help="which task to run")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="no network: show prompt sizes")
    parser.add_argument("--report", action="store_true", help="only rebuild the table")
    parser.add_argument(
        "--repair",
        action="store_true",
        help="send each saved answer that does not work back to the model, up to twice",
    )
    parser.add_argument("--redo", choices=VARIANTS, help="ask again for one context variant")
    parser.add_argument(
        "--reasoning",
        choices=REASONING_EFFORTS,
        default=DEFAULT_REASONING,
        help="reasoning effort sent to the model (none = no hidden thinking tokens)",
    )
    parser.add_argument(
        "--variants",
        type=lambda text: [v.strip() for v in text.split(",") if v.strip()],
        help="only these variants, comma-separated, e.g. original,L3,L3+brief",
    )
    args = parser.parse_args()
    select_task(args.task)
    try:
        if args.redo:
            archive(args.model, args.redo)
        if args.repair:
            repair(args.model, args.variants or VARIANTS, args.runs, args.reasoning)
            report(args.model)
        elif args.report:
            report(args.model)
        else:
            unknown = sorted(set(args.variants or []) - set(VARIANTS))
            if unknown:
                parser.error(f"unknown variant(s): {', '.join(unknown)}")
            run(args.model, args.runs, args.dry_run, args.variants, args.reasoning)
    except KeyboardInterrupt:
        sys.exit("\nstopped; answers saved so far are kept, run again to continue")
    except RuntimeError as exc:
        sys.exit(f"error: {exc}")


if __name__ == "__main__":
    main()
