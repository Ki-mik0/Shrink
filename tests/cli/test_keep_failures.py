"""--keep and --query must never lose the input (audit of December 2026: H9, M12, M17)."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from shrink.cli import cli

CODE = "def foo():\n    return bar()\n\ndef bar():\n    return 1\n"


@pytest.mark.parametrize("option", ["--keep", "--query"])
def test_plain_stdin_without_a_path(runner: CliRunner, option: str) -> None:
    result = runner.invoke(cli, ["-l", "3", option, "foo"], input=CODE)
    assert result.exit_code == 0, result.stderr
    assert "return bar()" in result.stdout
    assert "return 1" in result.stdout  # --expand 1: what foo calls stays too


@pytest.mark.parametrize("option", ["--keep", "--query"])
@pytest.mark.parametrize(
    "expression",
    ["a" + "+a" * 3000, "-" * 3000 + "1"],
)
def test_a_very_deep_file_is_passed_through(
    runner: CliRunner, option: str, expression: str
) -> None:
    code = f"def f():\n    return {expression}\n"
    result = runner.invoke(cli, ["-l", "3", option, "f"], input=code)
    assert result.exit_code == 0, result.stderr
    assert "def f():" in result.stdout


def test_names_that_match_nothing_are_reported(runner: CliRunner) -> None:
    code = (
        "a.py\n---\nclass Store:\n    def open(self):\n        return 1\n\n"
        "    def lock(self):\n        return 2\n\n---\n"
    )
    result = runner.invoke(cli, ["-l", "3", "--keep", "open,Stoer.lock"], input=code)
    assert result.exit_code == 0
    assert "no Python function named Stoer.lock, open" in result.stderr


def test_a_name_that_matches_is_not_reported(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["-l", "3", "--keep", "foo"], input=CODE)
    assert "no Python function" not in result.stderr


def test_javascript_names_are_reported(runner: CliRunner) -> None:
    code = "p.js\n---\nfunction pay(x) {\n  return x;\n}\n\n---\n"
    result = runner.invoke(cli, ["-l", "3", "--keep", "pay"], input=code)
    assert "no Python function named pay" in result.stderr
