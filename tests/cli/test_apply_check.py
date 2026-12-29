"""shrink apply --check: the tests run on the merged files; a failure writes nothing."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from shrink.apply import safe_target
from shrink.check import fix_request, recover, run_with_changes
from shrink.restore import RestoreError, restore

FENCE = "`" * 3
PY = f'"{sys.executable}"'


def answer(path: str, body: str) -> str:
    return f"## File: {path}\n{FENCE}python\n{body}{FENCE}\n"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "check_calc.py").write_text(
        "from calc import add\nassert add(2, 3) == 5, 'add is wrong'\n", encoding="utf-8"
    )
    return tmp_path


def apply(
    repo: Path, text: str, *extra: str, capsys: pytest.CaptureFixture[str]
) -> tuple[int, str]:
    from shrink import cli as cli_module

    (repo / "answer.md").write_text(text, encoding="utf-8")
    code = cli_module.main(
        [
            "apply",
            str(repo / "answer.md"),
            "--root",
            str(repo),
            "--check",
            f"{PY} check_calc.py",
            *extra,
        ]
    )
    return code, capsys.readouterr().out


def test_passing_answer_is_written(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = answer("calc.py", "def add(a, b):\n    return b + a\n") + answer("extra.py", "X = 1\n")
    code, out = apply(repo, good, capsys=capsys)
    assert code == 0 and out == ""
    assert "b + a" in (repo / "calc.py").read_text(encoding="utf-8")
    assert (repo / "extra.py").is_file()


def test_failing_answer_writes_nothing(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = answer("calc.py", "def add(a, b):\n    return a - b\n") + answer(
        "new/extra.py", "X = 1\n"
    )
    code, out = apply(repo, bad, capsys=capsys)
    assert code != 0
    assert (repo / "calc.py").read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert not (repo / "new").exists()
    assert "add is wrong" in out and "## File:" in out and "fails the project's tests" in out


def test_dry_run_checks_but_never_writes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = answer("calc.py", "def add(a, b):\n    return b + a\n")
    code, _ = apply(repo, good, "--dry-run", capsys=capsys)
    assert code == 0
    assert "a + b" in (repo / "calc.py").read_text(encoding="utf-8")


def test_files_are_restored_even_if_the_command_cannot_start(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    result = run_with_changes(tmp_path, [(target, b"new")], "this-command-does-not-exist-42")
    assert not result.passed
    assert target.read_bytes() == b"old"


def test_timeout_counts_as_failure(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    result = run_with_changes(
        tmp_path, [(target, b"x")], f'{PY} -c "import time; time.sleep(5)"', timeout=1
    )
    assert not result.passed and "timed out" in result.output
    assert not target.exists()


def test_fix_request_keeps_the_answer_format() -> None:
    text = fix_request("pytest -q", "E   assert 1 == 2")
    assert "pytest -q" in text and "assert 1 == 2" in text and "## Patch:" in text


@pytest.mark.parametrize("command", ["", "  ", "true\nfalse"])
def test_a_command_that_tests_nothing_is_refused(tmp_path: Path, command: str) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    assert not run_with_changes(tmp_path, [(target, b"new")], command).passed
    assert target.read_bytes() == b"old"


def test_an_empty_check_is_a_usage_error(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from shrink import cli as cli_module

    (repo / "answer.md").write_text(answer("x.py", "X = 1\n"), encoding="utf-8")
    args = ["apply", str(repo / "answer.md"), "--root", str(repo), "--check", " "]
    assert cli_module.main(args) == 2
    assert not (repo / "x.py").exists()


def test_the_command_reads_nothing_from_our_input(tmp_path: Path) -> None:
    command = f'{PY} -c "import sys; sys.exit(len(sys.stdin.read()))"'
    assert run_with_changes(tmp_path, [], command).passed


def test_a_timeout_ends_the_whole_process_tree(tmp_path: Path) -> None:
    command = f'{PY} -c "import time; time.sleep(60)"'
    started = time.monotonic()
    result = run_with_changes(tmp_path, [], command, timeout=2)
    assert not result.passed and "timed out" in result.output
    assert time.monotonic() - started < 30


def test_what_changed_during_the_tests_is_set_aside(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    command = f"{PY} -c \"open('a.txt', 'w').write('mine')\""
    result = run_with_changes(tmp_path, [(target, b"new")], command)
    assert target.read_bytes() == b"old"
    assert (tmp_path / "a.txt.during-check").read_bytes() == b"mine"
    assert result.notes


def test_one_file_that_cannot_be_restored_does_not_keep_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    first.write_bytes(b"old")
    second.write_bytes(b"old")
    real = Path.write_bytes

    def write(path: Path, data: bytes) -> int:
        if path == first and data == b"old":
            raise PermissionError("read only")
        return real(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)
    changes = [(first, b"new"), (second, b"new")]
    result = run_with_changes(tmp_path, changes, f'{PY} -c "pass"')
    assert second.read_bytes() == b"old"
    assert any("could not restore" in note for note in result.notes)


@pytest.mark.parametrize("path", ["calc.py.", "calc.py ", "dir./x.py"])
def test_a_name_windows_would_change_is_not_written(tmp_path: Path, path: str) -> None:
    assert safe_target(tmp_path, path) is None


def test_a_killed_run_is_undone_by_the_next(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    target = root / "a.txt"
    target.write_bytes(b"old")
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from shrink.check import run_with_changes\n"
        "root = Path(sys.argv[1])\n"
        "changes = [(root / 'a.txt', b'new'), (root / 'made' / 'b.txt', b'b')]\n"
        "command = '\"' + sys.executable + '\" -c \"import time; time.sleep(30)\"'\n"
        "run_with_changes(root, changes, command)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", script, str(root)])
    try:
        deadline = time.monotonic() + 30
        while target.read_bytes() != b"new" and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        child.kill()
        child.wait()
    assert target.read_bytes() == b"new"
    recover(root)
    assert target.read_bytes() == b"old" and not (root / "made").exists()


def test_two_runs_on_one_folder_do_not_overlap(tmp_path: Path) -> None:
    from shrink.check import _locked

    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    with _locked(tmp_path) as mine:
        assert mine
        result = run_with_changes(tmp_path, [(target, b"new")], f'{PY} -c "pass"')
    assert not result.passed and "already testing" in result.output
    assert target.read_bytes() == b"old"


def test_an_earlier_set_aside_file_is_not_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "a.txt"
    target.write_bytes(b"old")
    (tmp_path / "a.txt.during-check").write_bytes(b"earlier")
    command = f"{PY} -c \"open('a.txt', 'w').write('mine')\""
    run_with_changes(tmp_path, [(target, b"new")], command)
    assert (tmp_path / "a.txt.during-check").read_bytes() == b"earlier"
    assert (tmp_path / "a.txt.during-check.1").read_bytes() == b"mine"


def test_a_page_rewritten_from_its_view_keeps_the_styles() -> None:
    page = (
        "<!doctype html>\n<html>\n<head>\n<style>\n.card {\n  color: red;\n}\n"
        "</style>\n</head>\n<body>\n<h1>Old</h1>\n</body>\n</html>\n"
    )
    view = page.replace("{\n  color: red;\n}", "{}")
    for shown in (view, None):
        same = restore(page, view.replace("Old", "New"), "p.html", shown=shown).text
        assert "color: red" in same and "New" in same
    changed = view.replace(".card {}", ".card {\n  margin: 0;\n}")
    merged = restore(page, changed, "p.html", shown=view).text
    assert "color: red" in merged and "margin: 0" in merged


def test_work_done_after_a_killed_run_is_not_undone(tmp_path: Path) -> None:
    from shrink.check import _write_journal

    root = tmp_path / "project"
    root.mkdir()
    mine, theirs = root / "a.txt", root / "b.txt"
    mine.write_bytes(b"later work")
    theirs.write_bytes(b"model")
    _write_journal(root, [(mine, b"old a", b"model"), (theirs, b"old b", b"model")], [])
    notes = recover(root)
    assert mine.read_bytes() == b"later work" and theirs.read_bytes() == b"old b"
    assert (root / "a.txt.before-check").read_bytes() == b"old a"
    assert any("a.txt changed since" in note for note in notes)
    assert recover(root) == []


def test_a_patch_that_defines_a_name_twice_is_refused() -> None:
    code = "def keep(t):\n    r = t.strip()\n    return r.lower()\n"
    answer = "def keep(t):\n    return 1\n\n\ndef keep(t):\n    return 2\n"
    with pytest.raises(RestoreError, match="twice"):
        restore(code, answer, "a.py", shown="def keep(t):\n    ...\n", partial=True)
    decorated = (
        "class A:\n    @property\n    def x(self):\n        return 1\n\n"
        "    @x.setter\n    def x(self, v):\n        pass\n"
    )
    assert restore(None, decorated, "b.py").text == decorated


def test_originals_not_yet_put_back_are_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from shrink.check import _write_journal

    root = tmp_path / "project"
    root.mkdir()
    stuck, other = root / "a.txt", root / "b.txt"
    stuck.write_bytes(b"model")
    other.write_bytes(b"old")
    _write_journal(root, [(stuck, b"original", b"model")], [])
    real = Path.write_bytes

    def write(path: Path, data: bytes) -> int:
        if path == stuck:
            raise PermissionError("locked")
        return real(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)
    result = run_with_changes(root, [(other, b"new")], f'{PY} -c "pass"')
    assert result.busy and "not undone" in result.output and other.read_bytes() == b"old"
    monkeypatch.setattr(Path, "write_bytes", real)
    assert run_with_changes(root, [(other, b"new")], f'{PY} -c "pass"').passed
    assert stuck.read_bytes() == b"original"


def test_a_busy_folder_is_not_reported_as_failing_tests(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from shrink.check import _locked

    with _locked(repo):
        code, out = apply(repo, answer("x.py", "X = 1\n"), capsys=capsys)
    assert code == 1 and "fails the project's tests" not in out
    assert not (repo / "x.py").exists()
