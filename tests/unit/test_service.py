"""The calls of ``shrink mcp``: what the model sees decides what it may write."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from shrink.integrations.service import ServiceError, ShrinkService

F = "`" * 3
CODE = (
    "def add(a, b):\n    total = a\n    total += b\n    total += 0\n    return total\n\n\n"
    "def keep(text):\n    result = text.strip()\n    result = result.lower()\n"
    "    result = result.title()\n    return result\n"
)
TESTS = "from app import add\n\nassert add(2, 3) == 5\n"
CHECK = f'"{sys.executable}" check_app.py'
TASK = "Change `add()` so that it rounds."


def patch(path: str, code: str) -> str:
    return f"## Patch: {path}\n{F}python\n{code}{F}\n"


def whole(path: str, code: str) -> str:
    return f"## File: {path}\n{F}python\n{code}{F}\n"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    project = tmp_path / "project"  # beside the state folder, not around it
    project.mkdir()
    for name, text in {"app.py": CODE, "check_app.py": TESTS, "other.py": "X = 1\n"}.items():
        (project / name).write_text(text, encoding="utf-8", newline="\n")
    return project


def open_context(service: ShrinkService, task: str = TASK) -> tuple[str, str]:
    out = service.project_context(task)
    return out.split()[1], out


def test_the_context_hides_bodies_the_task_does_not_name(root: Path) -> None:
    _, out = open_context(ShrinkService(root))
    assert "total += b" in out and "result.lower()" not in out
    assert "apply_answer" in out


def test_passing_tests_write_the_change(root: Path) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    out = service.apply(cid, patch("app.py", "def add(a, b):\n    return b + a\n"))
    assert out.startswith("Written (tests passed)")
    assert "return b + a" in (root / "app.py").read_text(encoding="utf-8")


def test_failing_tests_write_nothing_and_the_fix_goes_on_top(root: Path) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    bad = patch("app.py", "def add(a, b):\n    return a - b\n") + whole("new.py", "Y = 2\n")
    out = service.apply(cid, bad)
    assert "tests failed" in out and not (root / "new.py").exists()
    assert (root / "app.py").read_text(encoding="utf-8") == CODE
    out = service.apply(cid, patch("app.py", "def add(a, b):\n    return a + b\n"))
    assert out.startswith("Written") and (root / "new.py").is_file()


def test_restart_drops_the_failed_answer(root: Path) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    bad = patch("app.py", "def add(a, b):\n    return a - b\n") + whole("new.py", "Y = 2\n")
    service.apply(cid, bad)
    service.apply(cid, whole("other.py", "X = 2\n"), restart=True)
    assert not (root / "new.py").exists()
    assert (root / "other.py").read_text(encoding="utf-8") == "X = 2\n"


def test_without_a_test_command_nothing_is_written(root: Path) -> None:
    service = ShrinkService(root)
    cid, _ = open_context(service)
    out = service.apply(cid, whole("other.py", "X = 2\n"))
    assert out.startswith("Not written")
    assert (root / "other.py").read_text(encoding="utf-8") == "X = 1\n"


def test_unchecked_writing_is_a_choice(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    assert "no tests were run" in service.apply(cid, whole("other.py", "X = 2\n"))


def test_a_hidden_body_is_kept_until_it_is_expanded(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    invented = patch("app.py", "def keep(text):\n    return text\n")
    assert "never saw it" in service.apply(cid, invented)
    assert "result.lower()" in (root / "app.py").read_text(encoding="utf-8")
    assert "result = result.lower()" in service.expand(cid, ["keep"])
    service.apply(cid, invented)
    assert "result.lower()" not in (root / "app.py").read_text(encoding="utf-8")
    # what the model wrote stays in its view, so it may change it again
    service.apply(cid, patch("app.py", "def keep(text):\n    return text[:1]\n"))
    assert "text[:1]" in (root / "app.py").read_text(encoding="utf-8")


def test_a_file_never_shown_is_not_written(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid = service.project_context(TASK, ["app.py"]).split()[1]
    out = service.apply(cid, whole("other.py", "X = 2\n"))
    assert "call expand" in out and (root / "other.py").read_text(encoding="utf-8") == "X = 1\n"


def test_a_file_changed_since_it_was_shown_is_not_written(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    (root / "other.py").write_text("X = 10\n", encoding="utf-8")
    assert "changed since" in service.apply(cid, whole("other.py", "X = 2\n"))
    assert "X = 10" in service.expand(cid, ["other.py"])
    assert service.apply(cid, whole("other.py", "X = 2\n")).startswith("Written")


@pytest.mark.parametrize(
    "path",
    [
        "../out.py",
        ".git/hooks/pre-commit",
        ".claude/settings.json",
        ".Cursor/mcp.json",
        ".mcp.json",
        "CLAUDE.md",
        ".env",
        "conftest.py",
        "check_app.py.",
    ],
)
def test_paths_that_are_never_written(root: Path, path: str) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    out = service.apply(cid, whole(path, "X = 2\n"))
    assert out.startswith("Nothing written")


@pytest.mark.parametrize("path", ["tests/test_a.py", "pyproject.toml", "test_a.py"])
def test_the_tests_are_not_rewritten_while_they_gate(root: Path, path: str) -> None:
    (root / "tests").mkdir()
    (root / path).write_text("x = 1\n", encoding="utf-8")
    refused = ShrinkService(root, CHECK)
    cid, _ = open_context(refused)
    assert "--allow-test-changes" in refused.apply(cid, whole(path, "x = 2\n"))
    allowed = ShrinkService(root, CHECK, allow_test_changes=True)
    cid, _ = open_context(allowed)
    assert allowed.apply(cid, whole(path, "x = 2\n")).startswith("Written")


def test_tests_do_not_see_keys(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    check = f'"{sys.executable}" -c "import os, sys; sys.exit(\'OPENAI_API_KEY\' in os.environ)"'
    service = ShrinkService(root, check)
    cid, _ = open_context(service)
    assert service.apply(cid, whole("other.py", "X = 2\n")).startswith("Written")


def test_a_large_project_comes_in_parts(root: Path) -> None:
    service = ShrinkService(root, part_chars=30)
    cid, first = open_context(service)
    assert "part 1 of 3" in first and "part=2" in first
    assert "other.py" in service.project_context(context_id=cid, part=3)
    with pytest.raises(ServiceError, match="part must be"):
        service.project_context(context_id=cid, part=4)


def test_a_file_of_a_part_not_yet_seen_is_not_written(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True, part_chars=60)
    cid, _ = open_context(service)
    assert "call expand" in service.apply(cid, whole("other.py", "X = 2\n"))


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda s: s.project_context(""), "give the task"),
        (lambda s: s.project_context(TASK, ["../x"]), "inside the project"),
        (lambda s: s.expand("nope", ["app.py"]), "unknown context_id"),
        (lambda s: s.apply(s.project_context(TASK).split()[1], "done!"), "no '## File"),
    ],
)
def test_calls_that_cannot_be_served(root: Path, call, message: str) -> None:
    with pytest.raises(ServiceError, match=message):
        call(ShrinkService(root))


def test_expand_says_what_it_did_not_find(root: Path) -> None:
    service = ShrinkService(root)
    cid, _ = open_context(service)
    assert "Not found: nothing, .env" in service.expand(cid, ["nothing", ".env"])


def test_old_contexts_are_dropped(root: Path) -> None:
    service = ShrinkService(root)
    first, _ = open_context(service)
    for _ in range(20):
        open_context(service)
    with pytest.raises(ServiceError, match="unknown context_id"):
        service.expand(first, ["app.py"])


def test_a_view_a_client_may_have_cut_allows_only_patches(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True, part_chars=10)
    cid = service.project_context(TASK, ["app.py"]).split()[1]
    assert "too large" in service.apply(cid, whole("app.py", "X = 1\n"))
    out = service.apply(cid, patch("app.py", "def add(a, b):\n    return b + a\n"))
    assert out.startswith("Written")
    assert "def keep" in (root / "app.py").read_text(encoding="utf-8")


def test_a_key_printed_by_a_test_does_not_reach_the_model(root: Path) -> None:
    key = "AKIA" + "ABCDEFGHIJKLMNOP"
    (root / "leak.py").write_text(f"raise SystemExit('{key}')\n", encoding="utf-8")
    service = ShrinkService(root, f'"{sys.executable}" leak.py')
    cid, _ = open_context(service)
    out = service.apply(cid, whole("other.py", "X = 2\n"))
    assert "tests failed" in out and "[redacted]" in out and key not in out


def test_a_file_the_user_changed_during_the_tests_stops_the_write(root: Path) -> None:
    script = "open('other.py', 'w').write('X = 9\\n')\n"
    (root / "meddle.py").write_text(script, encoding="utf-8")
    service = ShrinkService(root, f'"{sys.executable}" meddle.py')
    cid, _ = open_context(service)
    out = service.apply(cid, whole("other.py", "X = 2\n"))
    assert out.startswith("Nothing written") and "during-check" in out
    assert (root / "other.py").read_text(encoding="utf-8") == "X = 1\n"


def test_a_body_the_model_guessed_stays_hidden_the_next_time(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    guess = patch("app.py", "def keep(text):\n    return 'guess'\n")
    both = patch("app.py", "def add(a, b):\n    return a + b\n") + guess
    assert "never saw it" in service.apply(cid, both)
    assert "never saw it" in service.apply(cid, guess)
    assert "guess" not in (root / "app.py").read_text(encoding="utf-8")


def test_a_compressed_file_is_not_rewritten_whole(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    rewrite = whole("app.py", "def add(a, b):\n    return a + b\n")
    assert "compressed view" in service.apply(cid, rewrite)
    service.expand(cid, ["app.py"])
    assert service.apply(cid, rewrite).startswith("Written")


def test_expanding_a_function_of_a_changed_file_shows_the_whole_change(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    service.expand(cid, ["app.py"])
    edited = CODE.replace("total = a\n", "total = a  # by hand\n")
    (root / "app.py").write_text(edited, encoding="utf-8", newline="\n")
    assert "changed since" in service.apply(cid, whole("app.py", CODE))
    assert "# by hand" in service.expand(cid, ["keep"])


def test_a_failed_answer_is_dropped_when_its_files_change(root: Path) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    service.expand(cid, ["other.py"])
    bad = patch("app.py", "def add(a, b):\n    return a - b\n") + whole("other.py", "X = 2\n")
    service.apply(cid, bad)
    (root / "other.py").write_text("X = 99\n", encoding="utf-8", newline="\n")
    service.expand(cid, ["other.py"])
    out = service.apply(cid, patch("app.py", "def add(a, b):\n    return a + b\n"))
    assert "it was dropped" in out
    assert (root / "other.py").read_text(encoding="utf-8") == "X = 99\n"


def test_a_fix_may_change_what_the_request_quoted_but_no_other_hidden_body(root: Path) -> None:
    (root / "lib.py").write_text(
        "def helper(x):\n    y = x\n    y += 1\n    y -= 1\n    return y\n\n\n"
        "def other(x):\n    z = x\n    z += 2\n    z -= 2\n    return z\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "run.py").write_text("from lib import helper\n\nassert helper(1) == 2\n")
    service = ShrinkService(root, f'"{sys.executable}" run.py')
    cid, shown = open_context(service)
    assert "y += 1" not in shown
    out = service.apply(cid, whole("new.py", "Y = 1\n"))
    assert "tests failed" in out
    guess = patch("lib.py", "def other(x):\n    return 'guess'\n")
    fix = patch("lib.py", "def helper(x):\n    return x + 1\n")
    out = service.apply(cid, fix + guess)
    text = (root / "lib.py").read_text(encoding="utf-8")
    assert "guess" not in text
    if "helper" in shown and "return y" in out:
        assert "return x + 1" in text


@pytest.mark.parametrize(
    "path",
    [
        ".envrc",
        ".env-local",
        ".github/workflows/ci.yml",
        ".pytest.ini",
        ".gemini/settings.json",
        "CLAUDE.local.md",
        "pytest.toml",
        "jest.config.js",
        "pytest.py",
        "pytest/__init__.py",
        "pytest.bat",
        "python.exe",
        "json.py",
        "sitecustomize.py",
        "node_modules/x/index.js",
        "service-account.json",
        "sub/nul",
        "a.py:stream",
        "//server/share/x.py",
    ],
)
def test_what_could_leak_or_stand_in_for_the_tests_is_refused(root: Path, path: str) -> None:
    service = ShrinkService(root, f'"{sys.executable}" -m pytest -q')
    cid, _ = open_context(service)
    assert service.apply(cid, whole(path, "x = 1\n")).startswith("Nothing written")
    assert not (root / "new.py").exists()


@pytest.mark.parametrize("path", [".gitignore", "app/json_tools.py", "src/json.py", "test_new.py"])
def test_ordinary_new_files_are_written(root: Path, path: str) -> None:
    (root / "app").mkdir()
    (root / "src").mkdir()
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    assert service.apply(cid, whole(path, "X = 1\n")).startswith("Written")


def test_the_script_the_command_runs_is_not_rewritten(root: Path) -> None:
    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    assert "tests and their settings" in service.apply(cid, whole("check_app.py", "pass\n"))


def test_only_listed_files_can_be_asked_for(root: Path) -> None:
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    service = ShrinkService(root)
    with pytest.raises(ServiceError, match=r"inside the project|no text files"):
        service.project_context(TASK, [".git/config"])


def test_a_key_added_later_is_not_sent(root: Path) -> None:
    service = ShrinkService(root)
    cid, _ = open_context(service)
    (root / "other.py").write_text(f"K = '{'AKIA' + 'ABCDEFGHIJKLMNOP'}'\n", encoding="utf-8")
    out = service.expand(cid, ["other.py"])
    assert "key or token" in out and "ABCDEFGHIJKLMNOP" not in out
    again = service.project_context(context_id=cid)
    assert "ABCDEFGHIJKLMNOP" not in again and "No longer shown" in again


def test_a_folder_and_a_file_of_one_name_write_nothing(root: Path) -> None:
    (root / "sub").mkdir()
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    out = service.apply(cid, whole("new.py", "Y = 1\n") + whole("sub", "x\n"))
    assert out.startswith("Nothing written") and not (root / "new.py").exists()


def test_a_failed_expand_shows_nothing_of_the_other_files(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    (root / "other.py").write_text(f"K = '{'AKIA' + 'ABCDEFGHIJKLMNOP'}'\n", encoding="utf-8")
    out = service.expand(cid, ["app.py", "other.py"])
    assert "def keep" in out and "key or token" in out


def test_a_name_shown_in_one_file_says_nothing_of_another(root: Path) -> None:
    service = ShrinkService(root, write_unchecked=True)
    cid, _ = open_context(service)
    service.apply(cid, whole("new.py", "def keep():\n    return 1\n"))
    service.expand(cid, ["add"])
    guess = patch("app.py", "def keep(text):\n    return 'guess'\n")
    assert "never saw it" in service.apply(cid, guess)
    assert "guess" not in (root / "app.py").read_text(encoding="utf-8")


def test_quoting_a_test_does_not_make_a_changed_file_seen(root: Path) -> None:
    check = f'"{sys.executable}" flag.py'
    service = ShrinkService(root, check)
    cid, _ = open_context(service)
    edited = CODE.replace("total += 0\n", "total += 0  # USER EDIT\n")
    (root / "app.py").write_text(edited, encoding="utf-8", newline="\n")
    fails_in_keep = "from app import keep\n\nassert keep('a') == 'b'\n"
    assert "tests failed" in service.apply(cid, whole("flag.py", fails_in_keep))
    again = patch("app.py", "def add(a, b):\n    return a + b\n")
    assert "changed since" in service.apply(cid, again, restart=True)
    assert "# USER EDIT" in (root / "app.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("path", [r"\\host\share\x.py", "\\/host/share/x.py"])
def test_a_network_path_is_refused_before_it_is_resolved(root: Path, path: str) -> None:
    with pytest.raises(ServiceError, match="inside the project"):
        ShrinkService(root).project_context(TASK, [path])


def test_a_key_cut_from_the_end_of_the_output_does_not_leak(root: Path) -> None:
    body = "A" * 64
    (root / "leak.py").write_text(
        "print('-----BEGIN ' + 'PRIVATE KEY-----')\n"
        f"for _ in range(80): print('{body}')\n"
        "print('-----END PRIVATE KEY-----')\nraise SystemExit(1)\n",
        encoding="utf-8",
    )
    service = ShrinkService(root, f'"{sys.executable}" leak.py')
    cid, _ = open_context(service)
    out = service.apply(cid, whole("new.py", "Y = 1\n"))
    assert "tests failed" in out and body not in out


@pytest.mark.parametrize(
    "path",
    [
        "html/index.html",
        "types/index.d.ts",
        "code/main.go",
        "logging/setup.py",
        "check.py",
        "tests/test_a.py",
        "copy/a.txt",
    ],
)
def test_new_folders_and_arguments_of_the_command_are_no_shadow(root: Path, path: str) -> None:
    command = f'"{sys.executable}" -c "pass" check tests'
    service = ShrinkService(root, command)
    cid, _ = open_context(service)
    assert service.apply(cid, whole(path, "x = 1\n")).startswith("Written")


def test_the_module_the_command_runs_is_not_rewritten(root: Path) -> None:
    service = ShrinkService(root, f'"{sys.executable}" -m check_app')
    cid, _ = open_context(service)
    assert "tests and their settings" in service.apply(cid, whole("check_app.py", "pass\n"))


def test_a_busy_folder_is_not_a_failed_test(root: Path) -> None:
    from shrink.check import _locked

    service = ShrinkService(root, CHECK)
    cid, _ = open_context(service)
    with _locked(root):
        out = service.apply(cid, whole("other.py", "X = 2\n"))
    assert "already testing" in out and "tests failed" not in out
    assert (root / "other.py").read_text(encoding="utf-8") == "X = 1\n"


def test_what_was_recovered_at_start_is_told_once(root: Path) -> None:
    service = ShrinkService(root, notices=["put back"])
    cid, first = open_context(service)
    assert "put back" in first
    assert "put back" not in service.project_context(context_id=cid)
