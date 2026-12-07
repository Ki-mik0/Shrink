"""shrink apply, and the --lazy / --dedent notes of the filter."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from shrink import cli as cli_module
from shrink.apply import (
    answer_files,
    answer_sections,
    apply_answer,
    command,
    context_files,
    safe_target,
)
from shrink.brief import (
    BRIEF_NOTE,
    DEDENT_NOTE,
    LAZY_NOTE,
    PATCH_NOTE,
    answer_notes,
    notes_document,
)
from shrink.cli import cli
from shrink.compressors.auto import AutoCompressor
from shrink.compressors.keep import KeepCompressor
from shrink.document import Document

FENCE = "`" * 3
MAIN = '''\
"""The application."""

from app.routers import health


def create_app():
    """Build the app."""
    app = make()
    app.include_router(health.router)
    return app


def build():
    return create_app()
'''

ANSWER = f"""\
Here you go.

## File: app/main.py
{FENCE}python
from app.routers import auth, health

...

def create_app():
 app = make()
 app.include_router(health.router)
 app.include_router(auth.router)
 return app

...
{FENCE}

## File: app/routers/auth.py
{FENCE}python
def login():
 return 1
{FENCE}
"""


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text(MAIN, encoding="utf-8")
    return tmp_path


def test_answer_files_and_safe_targets(tmp_path: Path) -> None:
    files = answer_files(ANSWER)
    assert [path for path, _ in files] == ["app/main.py", "app/routers/auth.py"]
    assert safe_target(tmp_path, "a/b.py") == (tmp_path / "a" / "b.py").resolve()
    for bad in ("", "/etc/passwd", "C:/x.py", "../x.py", "a/../../x.py"):
        assert safe_target(tmp_path, bad) is None


def test_apply_writes_merged_and_new_files(repo: Path) -> None:
    reports, errors = apply_answer(ANSWER, repo)
    assert errors == []
    assert [r.status for r in reports] == ["changed", "new"]
    main = (repo / "app" / "main.py").read_text(encoding="utf-8")
    assert '"""The application."""' in main
    assert "from app.routers import auth, health" in main
    assert "    app.include_router(auth.router)\n" in main  # re-indented to four spaces
    assert "def build():\n    return create_app()" in main
    assert (repo / "app" / "routers" / "auth.py").read_text(encoding="utf-8") == (
        "def login():\n    return 1\n"
    )


def test_dry_run_writes_nothing_and_diff_shows_changes(
    repo: Path, runner: CliRunner, tmp_path: Path
) -> None:
    answer = tmp_path / "answer.md"
    answer.write_text(ANSWER, encoding="utf-8")
    result = runner.invoke(command, [str(answer), "--root", str(repo), "--dry-run", "--diff"])
    assert result.exit_code == 0
    assert "+    app.include_router(auth.router)" in result.stdout
    assert "M app/main.py" in result.stderr
    assert "A app/routers/auth.py" in result.stderr
    assert (repo / "app" / "main.py").read_text(encoding="utf-8") == MAIN
    assert not (repo / "app" / "routers").exists()


def test_errors_skip_the_file_and_fail(repo: Path, runner: CliRunner) -> None:
    bad = f"## File: app/main.py\n{FENCE}python\ndef broken(:\n{FENCE}\n" + (
        f"## File: ../evil.py\n{FENCE}python\nx = 1\n{FENCE}\n"
    )
    result = runner.invoke(command, ["--root", str(repo)], input=bad)
    assert result.exit_code == 1
    assert "not valid Python" in result.stderr
    assert "outside the repository" in result.stderr
    assert (repo / "app" / "main.py").read_text(encoding="utf-8") == MAIN


def test_no_sections_and_stubs_left_warn(repo: Path, runner: CliRunner) -> None:
    result = runner.invoke(command, ["--root", str(repo)], input="just prose\n")
    assert result.exit_code == 0
    assert "no '## File: <path>' sections" in result.stderr
    stub = f"## File: app/new.py\n{FENCE}python\ndef todo():\n    ...\n{FENCE}\n"
    result = runner.invoke(command, ["--root", str(repo)], input=stub)
    assert "left as stubs" in result.stderr


def test_crlf_files_stay_crlf(repo: Path) -> None:
    target = repo / "app" / "main.py"
    target.write_bytes(MAIN.replace("\n", "\r\n").encode("utf-8"))
    apply_answer(ANSWER, repo)
    data = target.read_bytes()
    assert b"\r\n" in data and b"\n" not in data.replace(b"\r\n", b"")


def test_unchanged_file_is_not_rewritten(repo: Path) -> None:
    answer = f"## File: app/main.py\n{FENCE}python\n{MAIN}{FENCE}\n"
    reports, _ = apply_answer(answer, repo)
    assert reports[0].status == "unchanged"


def test_main_dispatches_apply(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answer = repo / "a.md"
    answer.write_text(ANSWER, encoding="utf-8")
    assert cli_module.main(["apply", str(answer), "--root", str(repo), "--dry-run"]) == 0
    assert cli_module.main(["apply", "--no-such-option"]) == 2


def test_notes_order_and_documents() -> None:
    assert answer_notes() == ""
    assert notes_document() is None
    assert answer_notes(brief=True, lazy=True, dedent=True) == BRIEF_NOTE + DEDENT_NOTE + LAZY_NOTE
    brief = notes_document(brief=True)
    assert brief is not None and brief.path == "(brief note)"
    both = notes_document(lazy=True)
    assert both is not None and both.path == "(answer notes)"


PACKED = "app.py\n---\ndef f(x):\n    if x:\n        return 1\n    return 2\n---\n"


def test_filter_lazy_and_dedent(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--level", "1", "--dedent", "--lazy", "--stats"], input=PACKED)
    assert result.exit_code == 0
    assert "def f(x):\n if x:\n  return 1\n return 2\n" in result.stdout
    assert result.stdout.endswith(DEDENT_NOTE + LAZY_NOTE)
    assert "dedent" in result.stderr
    assert "answer notes" in result.stderr


PATCH = f"""\
## Patch: app/main.py
{FENCE}python
from app.routers import auth

def create_app():
 return auth
{FENCE}

## Patch: app/main.py
{FENCE}python
def build():
 return "invented"
{FENCE}
"""


def test_answer_sections_patches_and_glued_fences() -> None:
    glued = f"## File: a.html\n{FENCE}html<!doctype html>\n<p></p>\n{FENCE}\n"
    assert answer_sections(glued)[0].content == "<!doctype html>\n<p></p>\n"
    sections = answer_sections(PATCH)
    assert [(s.path, s.partial) for s in sections] == [("app/main.py", True)] * 2


def test_apply_with_context_keeps_what_the_model_never_saw(
    repo: Path, runner: CliRunner, tmp_path: Path
) -> None:
    packed = f"app/main.py\n---\n{MAIN}---\n"
    context = runner.invoke(
        cli, ["-l", "3", "--keep", "create_app", "--expand", "0", "--patch"], input=packed
    )
    assert context.exit_code == 0
    assert "app.include_router(health.router)" in context.stdout  # kept
    assert "def build():\n    ...\n" in context.stdout
    assert context.stdout.endswith(PATCH_NOTE)
    shown = tmp_path / "context.txt"
    shown.write_text(context.stdout, encoding="utf-8")

    result = runner.invoke(command, ["--root", str(repo), "--context", str(shown)], input=PATCH)
    assert result.exit_code == 0
    assert "the model never saw the code of app/main.py:build" in result.stderr
    main = (repo / "app" / "main.py").read_text(encoding="utf-8")
    assert "def create_app():\n    return auth\n" in main
    assert "def build():\n    return create_app()\n" in main
    assert "from app.routers import auth, health\n" in main


def test_context_files_reads_the_packed_context() -> None:
    assert context_files("a.py\n---\nx = 1\n---\n") == {"a.py": "x = 1\n"}
    noted = "a.py\n---\nx = 1\n---\n" + PATCH_NOTE
    assert context_files(noted) == {"a.py": "x = 1\n"}
    assert context_files("plain text\n") == {}


def test_a_broken_patch_is_reported(repo: Path) -> None:
    bad = f"## Patch: app/main.py\n{FENCE}python\ndef (:\n{FENCE}\n"
    reports, errors = apply_answer(bad, repo)
    assert reports == [] and "not valid Python" in errors[0]


def test_keep_wraps_compressors_without_steps() -> None:
    class Plain:
        name = summary = help = "plain"

        def compress(self, doc: Document, level: int) -> Document:
            return doc.with_text(",".join(sorted(doc.keep)))

    keep = KeepCompressor(Plain(), frozenset({"b", "a"}))
    assert keep.compress(Document("x"), 3).text == "a,b"
    assert keep.trace(Document("x"), 3)[0].after.text == "a,b"


TWO_BLOCKS = f"""\
## Patch: app/main.py
{FENCE}python
from app.routers import auth, health
{FENCE}

{FENCE}python
 app = make()
 app.include_router(health.router)
 app.include_router(auth.router)
{FENCE}
"""


def test_patch_with_lines_for_inside_a_function(repo: Path) -> None:
    sections = answer_sections(TWO_BLOCKS)
    assert [s.partial for s in sections] == [True, True]
    _, errors = apply_answer(TWO_BLOCKS, repo)
    assert errors == []
    main = (repo / "app" / "main.py").read_text(encoding="utf-8")
    assert (
        "    app.include_router(health.router)\n    app.include_router(auth.router)\n    return app"
    ) in main
    assert main.count("app = make()") == 1
    assert "from app.routers import auth, health\n" in main


def test_fragment_without_an_anchor_fails(repo: Path) -> None:
    lost = f"## Patch: app/main.py\n{FENCE}python\n    print('where?')\n{FENCE}\n"
    reports, errors = apply_answer(lost, repo)
    assert reports == [] and "has no place" in errors[0]


def section(kind: str, path: str, language: str, body: str) -> str:
    return f"## {kind}: {path}\n{FENCE}{language}\n{body}{FENCE}\n"


@pytest.mark.parametrize("name", ["requirements.txt", "package.json", "notes.md", "app.ts"])
def test_a_patch_never_replaces_a_file_shrink_cannot_merge(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_text("old\ncontent\n", encoding="utf-8")
    reports, errors = apply_answer(section("Patch", name, "", "new line\n"), tmp_path)
    assert reports == [] and "cannot merge a patch" in errors[0]
    assert (tmp_path / name).read_text(encoding="utf-8") == "old\ncontent\n"


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        ("broken.py", "def broken(:\n    pass\n", "def f():\n    return 1\n"),
        ("broken.js", "const a = 'open\n", "function f() { return 1; }\n"),
    ],
)
def test_a_patch_into_an_unreadable_file_fails(
    tmp_path: Path, name: str, old: str, new: str
) -> None:
    (tmp_path / name).write_text(old, encoding="utf-8")
    _, errors = apply_answer(section("Patch", name, "", new), tmp_path)
    assert "does not parse" in errors[0]
    assert (tmp_path / name).read_text(encoding="utf-8") == old


def test_a_patch_merges_into_a_file_with_a_byte_order_mark(repo: Path) -> None:
    target = repo / "app" / "main.py"
    target.write_bytes(b"\xef\xbb\xbf" + MAIN.encode("utf-8"))
    _, errors = apply_answer(
        section("Patch", "app/main.py", "python", "def extra():\n return 1\n"), repo
    )
    assert errors == []
    data = target.read_bytes()
    assert data.startswith(b"\xef\xbb\xbf") and data.count(b"\xef\xbb\xbf") == 1
    assert b"def create_app():" in data and b"def extra():" in data


def test_an_html_patch_does_not_replace_a_template(tmp_path: Path) -> None:
    page = '<nav id="top">a</nav>\n<main>body</main>\n'
    (tmp_path / "part.html").write_text(page, encoding="utf-8")
    answer = section("Patch", "part.html", "html", '<nav id="top">b</nav>\n')
    assert apply_answer(answer, tmp_path)[1] == []
    assert (tmp_path / "part.html").read_text(encoding="utf-8") == page.replace(">a<", ">b<")


def test_the_view_of_a_data_file_sent_back_changes_nothing(tmp_path: Path) -> None:
    original = '{"items": [' + ", ".join(str(n) for n in range(40)) + "]}\n"
    (tmp_path / "data.json").write_text(original, encoding="utf-8")
    shown = AutoCompressor().compress(Document(original, path="data.json"), 2).text
    context = f"data.json\n---\n{shown}\n---\n"
    reports, errors = apply_answer(
        section("File", "data.json", "json", shown + "\n"), tmp_path, context=context
    )
    assert errors == [] and reports[0].status == "unchanged"
    assert (tmp_path / "data.json").read_text(encoding="utf-8") == original


def test_one_failed_file_writes_nothing(repo: Path, runner: CliRunner) -> None:
    answer = ANSWER + section("File", "app/bad.py", "python", "def broken(:\n")
    result = runner.invoke(command, ["--root", str(repo)], input=answer)
    assert result.exit_code == 1 and "nothing written" in result.stderr
    assert (repo / "app" / "main.py").read_text(encoding="utf-8") == MAIN
    assert not (repo / "app" / "routers").exists()

    result = runner.invoke(command, ["--root", str(repo), "--keep-going"], input=answer)
    assert result.exit_code == 1 and "nothing written" not in result.stderr
    assert (repo / "app" / "routers" / "auth.py").is_file()
    assert not list(repo.rglob("*.tmp"))


def test_a_write_that_fails_leaves_no_temporary_files(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", refuse)
    _, errors = apply_answer(ANSWER, repo)
    assert "cannot write" in errors[-1]
    assert (repo / "app" / "main.py").read_text(encoding="utf-8") == MAIN
    assert not list(repo.rglob("*.tmp"))


@pytest.mark.parametrize("shown_as", ["./app/main.py", "app\\main.py", "app/main.py"])
def test_the_guard_does_not_depend_on_how_a_path_is_spelled(repo: Path, shown_as: str) -> None:
    shown = AutoCompressor().compress(Document(MAIN, path="app/main.py"), 3).text
    context = f"{shown_as}\n---\n{shown}\n---\n"
    answer = section("File", "./app/main.py", "python", 'def build():\n return "invented"\n')
    reports, errors = apply_answer(answer, repo, context=context)
    assert errors == [] and reports[0].reverted == ["build"]
    assert "invented" not in (repo / "app" / "main.py").read_text(encoding="utf-8")
