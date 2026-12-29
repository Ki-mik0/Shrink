"""``--edit``: Markdown sections the task does not need are cut to their headings."""

from __future__ import annotations

import pytest

from shrink.compressors.outline import OutlineCompressor, outline
from shrink.compressors.text import TextCompressor
from shrink.document import Document

FILLER = "".join(f"Line {n} about the release process and its history.\n" for n in range(40))
DOC = (
    "# Project\n\nWhat it does.\n\n"
    "## Releases\n\n" + FILLER + "\n"
    "## Invoices\n\nThe invoice total includes tax.\nRounding is per line.\n"
    "Totals are cents.\nDiscounts apply first.\n\n"
    "## Conventions\n\n### Errors\n\nRaise ApiError.\nNever print.\nLog once.\nUse codes.\n"
)
TASK = "Add a discount to the invoice total."


def cut(text: str = DOC, task: str = TASK, path: str = "docs/guide.md", level: int = 3) -> str:
    compressor = OutlineCompressor(TextCompressor(), task)
    return compressor.compress(Document(text, path=path), level).text


def test_unrelated_sections_shrink_to_their_headings() -> None:
    out = cut()
    assert "## Releases\n[... 40 lines omitted by shrink]\n" in out
    assert "release process" not in out
    assert "What it does." in out
    assert "Discounts apply first." in out


def test_sections_under_a_rules_heading_stay_whole() -> None:
    assert "Raise ApiError." in cut()


@pytest.mark.parametrize(
    ("task", "path"),
    [
        ("Add the discount and mention it in the guide.", "docs/guide.md"),
        ("Add the discount and document it.", "docs/guide.md"),
        ("Опиши знижку в документації: invoice total", "docs/guide.md"),
        (TASK, "CLAUDE.md"),
        (TASK, "docs/guide.txt"),
        ("Qwxz plmk.", "docs/guide.md"),  # nothing matches: no way to judge
    ],
)
def test_a_file_that_may_matter_is_not_cut(task: str, path: str) -> None:
    assert "release process" in cut(task=task, path=path)


def test_a_short_document_is_not_cut() -> None:
    short = "# P\n\n## A\n\none\ntwo\nthree\nfour\n\n## Invoices\n\ninvoice total\n"
    assert cut(short) == TextCompressor().compress(Document(short, path="a.md"), 3).text


def test_lower_levels_keep_everything() -> None:
    assert "release process" in cut(level=2)


def test_a_hash_line_inside_code_does_not_start_a_section() -> None:
    fenced = DOC.replace("## Releases\n\n", "## Releases\n\n```sh\n# Invoices\nmake\n```\n")
    assert "```sh" not in cut(fenced)
    assert "# Invoices\nmake" not in cut(fenced)


def test_crlf_endings_are_kept() -> None:
    out = outline(DOC.replace("\n", "\r\n"), TASK)
    assert out.count("\n") == out.count("\r\n")
    assert "omitted by shrink]\r\n" in out


def test_the_cut_is_a_step_of_its_own() -> None:
    compressor = OutlineCompressor(TextCompressor(), TASK)
    steps = compressor.trace(Document(DOC, path="a.md"), 3)
    assert steps[-1].name == "outline"
    assert steps[-1].after.text == compressor.compress(Document(DOC, path="a.md"), 3).text


RULES = "Store money in integer cents.\nNever use float.\nNo new dependencies.\nLog once.\n"


@pytest.mark.parametrize("path", ["CONVENTIONS.md", ".github/copilot-instructions.md"])
def test_files_of_instructions_are_not_cut(path: str) -> None:
    assert "release process" in cut(path=path)


@pytest.mark.parametrize("heading", ["## Вимоги", "## Constraints", "## Important"])
def test_sections_of_requirements_stay_whole(heading: str) -> None:
    assert "Never use float." in cut(DOC + f"\n{heading}\n\n{RULES}")


def test_an_underlined_heading_starts_a_section() -> None:
    deploy = FILLER.replace("release", "deploy")
    doc = DOC + "\n## Deploy\n\n" + deploy + "\nConventions\n-----------\n\n" + RULES
    out = cut(doc)
    assert "Conventions\n-----------\n" in out and "Never use float." in out
    assert out.count("omitted by shrink") == 2


def test_front_matter_does_not_hide_the_introduction() -> None:
    intro = "".join(f"Introduction line {n}.\n" for n in range(6))
    doc = "---\nlayout: page\n---\n\n# Title\n\n" + intro + DOC.split("What it does.\n")[1]
    assert "Introduction line 5." in cut(doc)
