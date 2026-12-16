"""shrink apply --check: the tests run on the merged files; a failure writes nothing."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from shrink.check import fix_request, run_with_changes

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
