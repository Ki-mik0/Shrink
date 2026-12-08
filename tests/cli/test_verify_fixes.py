"""Cases an independent check of the first audit fixes still reproduced."""

from __future__ import annotations

import pytest

from shrink.apply import parse_sections
from shrink.compressors.log import compress_log
from shrink.compressors.translate import translate_text
from shrink.compressors.web import compress_js
from shrink.integrations.adapters import reads_files
from shrink.integrations.shrinker import _compress_tool_output
from shrink.restore import RestoreError, restore

STORE = """\
class Store {
  open(key) {
    return localStorage.getItem(key);
  }

  save(key, value) {
    localStorage.setItem(key, value);
  }
}
"""


def test_a_stubbed_method_gets_its_body_back() -> None:
    answer = (
        "class Store {\n  open(key) { /* ... */ }\n\n  save(key, value) {\n"
        "    sessionStorage.setItem(key, value);\n  }\n}\n"
    )
    result = restore(STORE, answer, "s.js")
    assert "return localStorage.getItem(key);" in result.text
    assert "sessionStorage" in result.text
    assert "/* ... */" not in result.text


@pytest.mark.parametrize(
    ("path", "original", "answer"),
    [
        ("a.py", "for i in x:\n    use(i)\n", "for i in x:\n    ...\n"),
        ("c.js", "const cfg = { a: 1 };\n", "const cfg = { /* ... */ };\n"),
        ("c.js", "class A {\n  x = 1;\n}\n", "class A { /* ... */ }\n"),
        ("t.ts", "const a = 1;\nconst b = 2;\n", "const a = 3;\n// ...\n"),
        ("c.yml", "a: 1\nb: 2\n", "a: 3\n# ... rest unchanged\n"),
    ],
)
def test_other_empty_markers_are_refused(path: str, original: str, answer: str) -> None:
    with pytest.raises(RestoreError, match="left-out code"):
        restore(original, answer, path)


@pytest.mark.parametrize(
    "answer",
    [
        "x = 2\n# ...and then the rest follows\n",
        'x = """\n# ... text\n"""\n',
    ],
)
def test_ordinary_dots_are_not_markers(answer: str) -> None:
    assert restore("x = 1\n", answer, "a.py").text == answer


def test_a_heading_swallowed_by_a_stray_fence_is_an_error() -> None:
    stray = "Here:\n```\n## File: a.py\n```python\nx = 1\n```\n## File: b.py\n```\ny\n```\n"
    wrapped = "```markdown\n## File: a.py\n```python\nx = 1\n```\n```\n"
    assert any("a.py" in problem for problem in parse_sections(stray)[1])
    assert any("a.py" in problem for problem in parse_sections(wrapped)[1])


def test_an_example_after_a_file_is_not_part_of_it() -> None:
    answer = "## File: README.md\n```\n# T\n```\n\nRun it:\n```bash\nrun\n```\n"
    found, problems = parse_sections(answer)
    assert problems == []
    assert [section.content for section in found] == ["# T\n"]


@pytest.mark.parametrize("path", ["notes.txt", "c.yml", "README.MD"])
def test_a_bare_fence_inside_a_file_is_ambiguous(path: str) -> None:
    answer = f"## File: {path}\n```\n# T\n```\ncode\n```\nmore\n```\n"
    found, problems = parse_sections(answer)
    assert found == [] and "fences may have cut it" in problems[0]


def test_tilde_fences_hold_backtick_blocks() -> None:
    answer = "## File: README.md\n~~~\n# T\n```\ncode\n```\n~~~\n"
    assert parse_sections(answer)[0][0].content == "# T\n```\ncode\n```\n"


class Upper:
    """A translator that shows what it was given."""

    def detect(self, text: str) -> tuple[str, float]:
        return ("uk" if any("а" <= c <= "я" for c in text.lower()) else "en"), 0.99

    def translate(self, texts: list[str], sources: list[str]) -> list[str]:
        words = (f"{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(200))
        return ["EN " + " ".join(next(words) for _ in range(len(t) // 6)) for t in texts]


def test_tags_inside_a_fence_are_code() -> None:
    text = (
        "```html\n<router-view></router-view>\nconst title = 'Привіт світ';\n```\n\n"
        "Після блоку йде звичайний український абзац тексту.\n"
    )
    out = translate_text(text, Upper(), len)
    assert "'Привіт світ'" in out
    assert "Після блоку" not in out


def test_a_placeholder_does_not_protect_the_rest() -> None:
    text = "Запиши шлях у <FILE_PATH> і запусти.\n\nДругий абзац теж треба перекласти.\n"
    out = translate_text(text, Upper(), len)
    assert "Другий абзац" not in out and "<FILE_PATH>" in out


def test_english_with_mixed_line_endings_is_untouched() -> None:
    text = "One line of English.\r\nAnother one.\nThe last one.\r\n"
    assert translate_text(text, Upper(), len) == text


@pytest.mark.parametrize(
    "command",
    [
        "timeout 5 cat a.py",
        "find . -name '*.py' -exec cat {} +",
        "sh -ec 'cat a.py'",
        "ls | ForEach-Object { Get-Content $_ }",
        "ssh host cat a.py",
        "docker exec box cat a.py",
        "jq . a.json",
    ],
)
def test_more_ways_to_read_a_file(command: str) -> None:
    assert reads_files(command)


@pytest.mark.parametrize(
    "head",
    ["diff -ru a b\n--- a/x\n+++ b/x\n", "From 1a2b\nSubject: [PATCH]\n\n", "changes:\n"],
)
def test_a_diff_after_a_header_is_left_alone(head: str) -> None:
    text = head + "@@ -1,6 +1,6 @@\n" + "+    pass\n" * 6
    assert _compress_tool_output(text, 2) == text


def test_export_default_jsx_is_left_alone() -> None:
    source = "export default <p>http://x.com</p>;\n"
    with pytest.raises(Exception, match="JSX"):
        compress_js(source, 1)


def test_a_property_named_like_a_keyword_is_not_jsx() -> None:
    assert compress_js("if (page.of<total) go(); // x\n", 1) == "if (page.of<total) go();\n"


@pytest.mark.parametrize(
    "stamp",
    ["2026-01-03\t10:00:0{}", "2026-01-03 - 10:00:0{}", "[2026-01-03] [10:00:0{}]"],
)
def test_split_stamps_are_still_removed(stamp: str) -> None:
    text = "".join(f"{stamp.format(i)} retrying the connection\n" for i in range(5))
    assert compress_log(text, 2) == "retrying the connection [x5]\n"


def test_a_zone_is_not_the_content_of_a_stamp_line() -> None:
    assert compress_log("2026-01-03 10:00:00 UTC\n", 2) == "2026-01-03 10:00:00 UTC\n"


def test_a_new_method_is_not_the_hidden_function_of_the_same_name() -> None:
    original = "function render() {\n  draw(1);\n}\n"
    shown = "function render() {/* ... */}\n"
    answer = "class Widget {\n  render() {\n    return 'hi';\n  }\n}\n"
    result = restore(original, answer, "w.js", partial=True, shown=shown)
    assert "return 'hi';" in result.text and result.report.reverted == []


def test_accessors_keep_their_own_bodies() -> None:
    original = (
        "class A {\n  get x() {\n    return this._x;\n  }\n  set x(v) {\n    this._x = v;\n  }\n}\n"
    )
    answer = "class A {\n  set x(v) {/* ... */}\n  get x() {/* ... */}\n  y = 1;\n}\n"
    text = restore(original, answer, "a.js").text
    assert text.index("this._x = v;") < text.index("return this._x;")


@pytest.mark.parametrize(
    "answer",
    [
        "try:\n    import x\nexcept ImportError:\n    ...\n",
        "class P(Protocol):\n    name: str\n    ...\n",
    ],
)
def test_common_ellipsis_idioms_are_accepted(answer: str) -> None:
    assert restore("x = 1\n", answer, "a.py").text == answer


@pytest.mark.parametrize("path", ["a.html", "a.css"])
def test_a_page_cut_by_its_own_fence_is_refused(path: str) -> None:
    answer = f"## File: {path}\n```\na\n```\nb\n```\nc\n```\n"
    assert parse_sections(answer)[0] == []


def test_tildes_in_prose_do_not_open_a_block() -> None:
    answer = "Result\n~~~~~~\n## File: a.py\n```python\nx = 1\n```\n"
    found, problems = parse_sections(answer)
    assert problems == [] and [s.path for s in found] == ["a.py"]
