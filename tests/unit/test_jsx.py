"""JSX is not understood, so it must pass through (audit of December 2026: H10)."""

from __future__ import annotations

import pytest

from shrink.compressors.web import JsxError, compress_js, lex_js
from shrink.restore import RestoreError, restore

LINK = 'export const A = () => (\n  <a href="x">see http://example.com/page now</a>\n);\n'


@pytest.mark.parametrize(
    "source",
    [
        LINK,
        "function B() {\n  return <>text // not a comment</>;\n}\n",
        "const c = ok && <b>/* kept */</b>;\n",
        "const d = <li key={1}>x</li>;\n",
    ],
)
def test_jsx_is_refused_by_the_lexer(source: str) -> None:
    with pytest.raises(JsxError):
        lex_js(source)
    with pytest.raises(JsxError):
        compress_js(source, 1)


@pytest.mark.parametrize(
    "source",
    ["if (i<n) f();\n", "x = 1<<n;\n", "while (i++<max) {}\n", "ok = a < b && c > d;\n"],
)
def test_comparisons_and_shifts_are_not_jsx(source: str) -> None:
    assert compress_js(source, 1) == source


def test_a_whole_jsx_file_can_still_be_applied() -> None:
    changed = LINK.replace("now", "today")
    assert restore(LINK, changed, "a.jsx").text == changed


def test_jsx_with_something_left_out_is_refused() -> None:
    with pytest.raises(RestoreError, match="JSX"):
        restore(LINK, "export const A = () => (\n  <div>{/* ... */}</div>\n);\n", "a.jsx")
