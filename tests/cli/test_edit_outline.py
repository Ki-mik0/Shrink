"""``shrink --edit`` over documentation, and what ``shrink apply`` does with it."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from shrink.apply import apply_answer
from shrink.cli import cli

FENCE = "```"
FILLER = "".join(f"Line {n} about the release process and its history.\n" for n in range(40))
DOC = "# Project\n\n## Releases\n\n" + FILLER + "\n## Invoices\n\nThe invoice total has tax.\n"
CODE = "def total(lines):\n    return sum(lines)\n"
TASK = "Add a discount to the invoice total."


def packed() -> str:
    return f"guide.md\n---\n{DOC}---\nm.py\n---\n{CODE}---\n"


def test_edit_cuts_unrelated_documentation(runner: CliRunner) -> None:
    out = runner.invoke(cli, ["--edit", TASK], input=packed()).stdout
    assert "lines omitted by shrink" in out and "release process" not in out


def test_task_alone_keeps_documentation(runner: CliRunner) -> None:
    out = runner.invoke(cli, ["-l", "3", "--task", TASK], input=packed()).stdout
    assert "release process" in out


def test_stats_count_the_cut_document(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--edit", TASK, "--stats"], input=packed())
    assert result.exit_code == 0 and "outline" in result.stderr


def answer(header: str, body: str) -> str:
    return f"## {header}: guide.md\n{FENCE}markdown\n{body}{FENCE}\n"


def test_apply_never_writes_the_cut_view_back(tmp_path: Path, runner: CliRunner) -> None:
    (tmp_path / "guide.md").write_text(DOC, encoding="utf-8", newline="")
    (tmp_path / "m.py").write_text(CODE, encoding="utf-8", newline="")
    context = runner.invoke(cli, ["--edit", TASK], input=packed()).stdout
    view = context.split("guide.md\n---\n", 1)[1].split("\n---\n", 1)[0] + "\n"
    for header, body, shown in (
        ("File", view + "\n## New\n\ntext\n", context),
        ("File", view, None),  # no --context: the marker itself gives it away
        ("Patch", "## Invoices\n\nnew\n", context),
    ):
        _, errors = apply_answer(answer(header, body), tmp_path, context=shown)
        assert errors
        assert (tmp_path / "guide.md").read_text(encoding="utf-8") == DOC
