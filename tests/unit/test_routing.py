"""Input that must not be rewritten as prose, and names that must be recognised."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from shrink.cli import cli
from shrink.compressors.auto import choose_mode
from shrink.compressors.log import compress_log
from shrink.compressors.python_code import functions
from shrink.compressors.text import TextCompressor, looks_like_diff
from shrink.compressors.translate import TranslateCompressor
from shrink.document import Document
from shrink.retrieval.planner import Planner
from shrink.splitting.formats import looks_like_path

DIFF = "\n".join(
    [
        "diff --git a/a.md b/a.md",
        "--- a/a.md",
        "+++ b/a.md",
        "@@ -1,5 +1,5 @@",
        " A  line  with  double  spaces and <b>a tag</b> in it.",
        " ",
        " ",
        "-[old](u)   ",
        "+[new](u)   ",
        "",
    ]
)
BARE_DIFF = DIFF.split("\n", 1)[1]


@pytest.mark.parametrize("level", ["1", "2", "3"])
@pytest.mark.parametrize("text", [DIFF, BARE_DIFF, f"fix.patch\n---\n{DIFF}\n---\n"])
def test_diffs_pass_unchanged(runner: CliRunner, level: str, text: str) -> None:
    result = runner.invoke(cli, ["-l", level], input=text.encode())
    assert result.exit_code == 0
    assert result.stdout_bytes == text.encode()


def test_diff_recognition() -> None:
    assert looks_like_diff("\ufeff\n" + DIFF)
    assert not looks_like_diff("--- a heading rule\nthen prose\n")
    assert not looks_like_diff("Here is a change:\n\n" + DIFF)
    doc = Document("x  \n", path="A.DIFF")
    assert TextCompressor().trace(doc, 3)[0].after == doc


def test_data_files_only_get_level_1(runner: CliRunner) -> None:
    packed = "d.csv\n---\na,<b>x</b>,[l](u),two  spaces\n---\n"
    assert runner.invoke(cli, ["-l", "3"], input=packed).stdout == packed


class Shout:
    def translate(self, sentences: list[str], lang: str) -> list[str]:
        raise AssertionError("must not be called")


@pytest.mark.parametrize("doc", [("main.go", "// Привіт світ\n"), (None, DIFF + "+Привіт\n")])
def test_code_and_diffs_are_not_translated(doc: tuple[str | None, str]) -> None:
    source = Document(doc[1], path=doc[0])
    assert TranslateCompressor(Shout(), count=len).compress(source, 1) == source  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "line",
    [
        "2026-01-02 10:00:00,123 - app.db - INFO - connected to the database",
        "2026-01-02 10:00:00 [main] INFO  com.example.App - started the application",
        "2026-01-02 10:00:00.123 | DEBUG    | module:function:12 - the value is 1",
        "app.server [INFO] listening on the port",
    ],
)
def test_levels_further_along_the_line(line: str) -> None:
    text = f"{line}\n{line} again\nERROR boom\n"
    assert compress_log(text, 3) == "[2 lines dropped]\nERROR boom\n"


@pytest.mark.parametrize(
    "line",
    [
        "app - ERROR - the request - INFO - failed",
        "[main] ERROR could not read the [INFO] section of the file",
        "the user asked for INFO about the order",
        "ValueError: bad header | INFO | in the payload",
        "x" * 90 + " - INFO - far from the start",
    ],
)
def test_other_lines_with_the_word_are_kept(line: str) -> None:
    assert compress_log(f"{line}\n", 3) == f"{line}\n"


@pytest.mark.parametrize("name", ["README", "Makefile", "Dockerfile", "LICENSE"])
def test_bare_file_names_split(runner: CliRunner, name: str) -> None:
    assert looks_like_path(name)
    assert not looks_like_path("Title")
    packed = f"a.md\n---\nsome text\n---\n{name}\n---\nmore text\n---\n"
    result = runner.invoke(cli, ["--stats"], input=packed)
    assert result.exit_code == 0
    assert "2 documents" in result.stderr


def test_query_splits_crlf_paragraphs() -> None:
    text = "apples are red.\r\n\r\nbananas are yellow.\r\n \r\ncherries are dark.\r\n"
    from shrink.retrieval.planner import _chunks

    assert len(list(_chunks(0, Document(text, path="a.md")))) == 3
    assert Planner is not None


def test_bom_does_not_hide_python() -> None:
    text = "\ufeffimport os\n\n\ndef f():\n    return os\n"
    assert choose_mode(Document(text)) == "code"
    assert [name for name, _ in functions(text)] == ["f"]
