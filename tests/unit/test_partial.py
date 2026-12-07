"""A failing later step keeps the work of the earlier ones."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from shrink.cli import cli
from shrink.compressors import python_code, web
from shrink.compressors.base import PartialResult, Step
from shrink.compressors.chain import ChainCompressor
from shrink.compressors.json_mode import compress_json
from shrink.compressors.python_code import CodeCompressor
from shrink.document import Document
from shrink.pipeline import Pipeline
from shrink.restore import views_of
from shrink.splitting.documents import WholeStreamSplitter

CODE = '''\
def f(a):
    """Add one.

    And say more about it.
    """
    # a comment
    return a + 1
'''


class Boom:
    name = "boom"
    summary = help = ""

    def compress(self, doc: Document, level: int) -> Document:
        raise RuntimeError("no model")


class Reader:
    def __init__(self, text: str) -> None:
        self.text = text

    def lines(self):  # type: ignore[no-untyped-def]
        yield from self.text.splitlines(keepends=True)


class Writer:
    def __init__(self) -> None:
        self.text = ""

    def write(self, doc: Document) -> None:
        self.text += doc.full_text


class Recorder:
    wants_steps = True

    def __init__(self) -> None:
        self.names: list[str] = []

    def record(self, before: Document, after: Document, steps: list[Step]) -> None:
        self.names = [step.name for step in steps]

    def finish(self) -> None:
        pass


@pytest.mark.parametrize("traced", [False, True])
def test_a_failing_chain_member_keeps_the_others(traced: bool) -> None:
    writer, warnings, recorder = Writer(), [], Recorder()
    Pipeline(
        Reader(CODE),
        WholeStreamSplitter(),
        ChainCompressor([CodeCompressor(), Boom()]),
        writer,
        recorder if traced else None,
        warn=warnings.append,
    ).run(3)
    assert "..." in writer.text and "return a + 1" not in writer.text
    assert warnings == ["<stdin>: boom step failed (RuntimeError: no model); left out"]
    if traced:
        assert recorder.names == ["comments", "docstrings", "bodies"]


def test_a_chain_with_nothing_to_keep_passes_the_document_through() -> None:
    writer, warnings = Writer(), []
    chain = ChainCompressor([Boom(), Boom()])
    Pipeline(Reader(CODE), WholeStreamSplitter(), chain, writer, warn=warnings.append).run(3)
    assert writer.text == CODE
    assert "passed through unchanged" in warnings[0]
    with pytest.raises(RuntimeError):
        chain.trace(Document(CODE), 1)


def test_a_failing_level_keeps_the_one_before(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(text: str, keep: frozenset[str]) -> str:
        raise ValueError("odd file")

    monkeypatch.setattr(python_code, "skeletonize", boom)
    result = runner.invoke(cli, ["-l", "3", "-m", "code"], input=CODE)
    assert result.exit_code == 0
    assert "return a + 1" in result.stdout and "# a comment" not in result.stdout
    assert "level 3 failed (ValueError: odd file); kept the result of level 2" in result.stderr
    assert views_of(CODE, "a.py")[0] == CODE


def test_a_failing_first_level_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SyntaxError):
        CodeCompressor().compress(Document("def broken(:\n"), 3)

    def only_level_one(text: str, level: int) -> str:
        if level > 1:
            raise ValueError("no")
        return text

    monkeypatch.setitem(web._COMPRESSORS, "js", only_level_one)
    with pytest.raises(PartialResult) as caught:
        web.WebCompressor().compress(Document("let a = 1;\n", path="a.js"), 2)
    assert caught.value.doc.text == "let a = 1;\n"


@pytest.mark.parametrize("level", [1, 2, 3])
def test_json_with_half_a_surrogate_pair_can_be_written(level: int) -> None:
    out = compress_json('{"a": "x\\ud83d", "\\udfff": "\\ud83d\\ude00"}', level)
    out.encode("utf-8", "surrogateescape")
    assert "\\ud83d" in out and "\\udfff" in out and chr(0x1F600) in out


def test_json_keeps_bytes_that_were_not_utf8() -> None:
    text = b'{"a": "\xff"}'.decode("utf-8", "surrogateescape")
    assert compress_json(text, 1).encode("utf-8", "surrogateescape") == b'{"a":"\xff"}'
