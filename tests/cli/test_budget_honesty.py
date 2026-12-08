"""--budget counts what follows the files and says when it can only estimate
(audit of December 2026: H11, M18)."""

from __future__ import annotations

from click.testing import CliRunner

from shrink.brief import answer_notes
from shrink.cli import cli
from shrink.document import Document
from shrink.retrieval.planner import Planner

TEXT = "word word word word word word word word\n" * 10


def same(doc: Document, level: int) -> Document:
    return doc


def count(text: str) -> int:
    return len(text.split())


def test_the_notes_count_against_the_budget() -> None:
    warnings: list[str] = []
    planner = Planner(budget=100, count=count, reserved=50, warn=warnings.append)
    planner.plan([Document(TEXT)], 2, same)
    assert "130 tokens" in warnings[0]  # 80 words of text and 50 of notes


def test_an_estimate_is_announced_and_marked() -> None:
    warnings: list[str] = []
    said: list[str] = []
    planner = Planner(
        budget=1000, count=count, approximate=True, warn=warnings.append, report=said.append
    )
    planner.plan([Document(TEXT)], 2, same)
    assert "estimates" in warnings[0]
    assert said == ["budget: ~80 of 1000 tokens after 0 step(s)"]


def test_the_cli_warns_without_a_tokenizer(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--budget", "1000"], input=TEXT)
    assert result.exit_code == 0
    assert "--budget: token counts are estimates" in result.stderr


def test_the_cli_reserves_the_notes(runner: CliRunner) -> None:
    note = len(answer_notes(brief=True)) // 4
    result = runner.invoke(cli, ["--budget", str(note + 5), "--brief"], input=TEXT)
    assert "not reached" in result.stderr
