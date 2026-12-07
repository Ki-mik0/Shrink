"""A file sent back exactly as the model saw it must leave the file alone."""

from __future__ import annotations

from pathlib import Path

import pytest

from shrink.compressors.auto import AutoCompressor
from shrink.compressors.dedent import DedentCompressor
from shrink.document import Document
from shrink.restore import restore

STARTER = Path(__file__).resolve().parents[2] / "eval" / "generation" / "starter"
FILES = sorted(p for p in STARTER.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


@pytest.mark.parametrize("dedent", [False, True])
@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(STARTER).as_posix())
def test_a_view_restores_to_the_file(path: Path, level: int, dedent: bool) -> None:
    name = path.relative_to(STARTER).as_posix()
    original = path.read_text(encoding="utf-8")
    shown = AutoCompressor().compress(Document(original, path=name), level)
    if dedent:
        shown = DedentCompressor().compress(shown, level)
    assert restore(original, shown.text, name, shown=shown.text).text == original
