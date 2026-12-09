"""shrink apply must refuse rather than lose code or write where it may not (audit
of December 2026: H1-H3, M5-M7)."""

from __future__ import annotations

from pathlib import Path

import pytest

from shrink.apply import apply_answer, safe_target
from shrink.restore import RestoreError, restore

FENCE = "`" * 3


def section(path: str, body: str, kind: str = "File", fence: str = FENCE) -> str:
    return f"## {kind}: {path}\n{fence}\n{body}{fence}\n"


@pytest.mark.parametrize(
    "path",
    [".git/hooks/pre-commit", ".GIT/config", "sub/.git/config", ".git./x", "git~1/config"],
)
def test_nothing_is_written_inside_git(tmp_path: Path, path: str) -> None:
    assert safe_target(tmp_path, path) is None
    _, errors = apply_answer(section(path, "echo owned\n"), tmp_path)
    assert errors
    assert not any(tmp_path.rglob("*"))


def test_a_file_that_only_looks_like_git_is_fine(tmp_path: Path) -> None:
    assert safe_target(tmp_path, ".github/workflows/ci.yml") is not None
    assert safe_target(tmp_path, ".gitignore") is not None


@pytest.mark.parametrize(
    ("path", "original", "answer"),
    [
        (
            "page.html",
            "<!doctype html>\n<html><body>\n<nav>n</nav>\n<main>m</main>\n</body></html>\n",
            "<!doctype html>\n<html><body>\n<!-- ... -->\n<main>new</main>\n</body></html>\n",
        ),
        (
            "a.py",
            "def f(x):\n    a = x + 1\n    b = a * 2\n    return b\n",
            "def f(x):\n    a = x + 1\n    ...\n    return a\n",
        ),
        (
            "a.py",
            "def f():\n    return 1\n\n\ndef g():\n    return 2\n",
            "# ... existing code ...\n\n\ndef g():\n    return 3\n",
        ),
        (
            "a.js",
            "function f(x) {\n  const a = x + 1;\n  const b = a * 2;\n  return b;\n}\n",
            "function f(x) {\n  const a = x + 1;\n  // ...\n  return a;\n}\n",
        ),
        (
            "a.css",
            ".a {\n  color: red;\n  margin: 0;\n}\n",
            ".a {\n  color: blue;\n  /* ... */\n}\n",
        ),
    ],
)
def test_a_gap_inside_a_body_is_refused(path: str, original: str, answer: str) -> None:
    with pytest.raises(RestoreError, match="left-out code"):
        restore(original, answer, path)


def test_a_stub_body_and_the_files_own_ellipsis_are_not_gaps() -> None:
    original = "class P:\n    def f(self) -> int:\n        ...\n\n\ndef g():\n    return 1\n"
    changed = original.replace("return 1", "return 2")
    assert restore(original, changed, "a.py").text == changed


@pytest.mark.parametrize(
    ("path", "original", "answer"),
    [
        (
            "a.py",
            "def f(xs):\n    for x in xs:\n        print(x)\n        return x\n",
            "def f(xs):\n    for x in xs:\n        print(x)\n    return x\n",
        ),
        ("a.py", 'SEP = " "\n', 'SEP = "  "\n'),
        ("a.js", 'const SEP = " ";\n', 'const SEP = "  ";\n'),
        ("c.yml", "a:\n  b: 1\n  c: 2\n", "a:\n  b: 1\nc: 2\n"),
        ("Makefile", "all:\n    echo hi\n", "all:\n\techo hi\n"),
    ],
)
def test_a_change_of_indentation_or_string_is_a_change(
    path: str, original: str, answer: str
) -> None:
    result = restore(original, answer, path)
    assert result.text == answer
    assert result.report.status == "changed"


def test_a_patch_that_only_dedents_a_line_is_applied() -> None:
    original = "def f(xs):\n    for x in xs:\n        print(x)\n        return x\n"
    patch = "def f(xs):\n    for x in xs:\n        print(x)\n    return x\n"
    assert restore(original, patch, "a.py", partial=True).text == patch


def test_a_heading_inside_a_block_is_content(tmp_path: Path) -> None:
    (tmp_path / "config.py").write_text("KEEP = 1\n", encoding="utf-8")
    body = f"Answer like this:\n\n## File: config.py\n{FENCE}\nKEEP = 0\n{FENCE}\n"
    reports, errors = apply_answer(section("docs/format.md", body, fence="````"), tmp_path)
    assert not errors
    assert [r.path for r in reports] == ["docs/format.md"]
    assert (tmp_path / "config.py").read_text(encoding="utf-8") == "KEEP = 1\n"


@pytest.mark.parametrize(
    "inner",
    [f"{FENCE}bash\npip install p\n{FENCE}\n", f"{FENCE}\npip install p\n{FENCE}\n"],
)
def test_a_nested_fence_of_the_same_length_is_refused(tmp_path: Path, inner: str) -> None:
    answer = section("README.md", f"# p\n\n{inner}\nMore text.\n")
    _, errors = apply_answer(answer, tmp_path)
    assert errors
    assert not (tmp_path / "README.md").exists()


def test_a_cut_off_answer_writes_nothing(tmp_path: Path) -> None:
    answer = section("a.py", "A = 1\n") + f"## File: b.py\n{FENCE}python\nB = "
    _, errors = apply_answer(answer, tmp_path)
    assert any("b.py" in error and "not closed" in error for error in errors)
    assert not (tmp_path / "a.py").exists()


def test_a_byte_order_mark_hides_no_section(tmp_path: Path) -> None:
    answer = "\ufeff" + section("a.py", "A = 1\n") + section("b.py", "B = 2\n")
    reports, errors = apply_answer(answer, tmp_path)
    assert not errors
    assert [r.path for r in reports] == ["a.py", "b.py"]


CODE = "def f():\n    return 1\n"


@pytest.mark.parametrize("path", ["app/db.py", "db.py"])
def test_a_file_missing_from_the_context_is_not_overwritten(tmp_path: Path, path: str) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "db.py").write_text(CODE, encoding="utf-8")
    (tmp_path / "db.py").write_text(CODE, encoding="utf-8")
    other = "src/db.py"  # the context names the files with another prefix
    context = f"{other}\n---\ndef f():\n    ...\n\n---\n"
    answer = section(path, "def f():\n    return 0\n")
    _, errors = apply_answer(answer, tmp_path, context=context)
    assert any("not in --context" in error for error in errors)
    assert (tmp_path / path).read_text(encoding="utf-8") == CODE


@pytest.mark.parametrize(
    "context",
    [
        "\ufeffdb.py\n---\ndef f():\n    ...\n\n---\n",
        '\ufeff<documents>\n<document index="1">\n<source>db.py</source>\n'
        "<document_content>\ndef f():\n    ...\n</document_content>\n</document>\n</documents>\n",
    ],
)
def test_a_byte_order_mark_does_not_switch_the_guard_off(tmp_path: Path, context: str) -> None:
    (tmp_path / "db.py").write_text(CODE, encoding="utf-8")
    answer = section("db.py", "def f():\n    return 0\n")
    reports, errors = apply_answer(answer, tmp_path, context=context)
    assert not errors
    assert reports[0].reverted == ["f"]
    assert (tmp_path / "db.py").read_text(encoding="utf-8") == CODE


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig", "utf-8"])
def test_answer_and_context_files_may_be_utf16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, encoding: str
) -> None:
    """Windows PowerShell 5.1 writes `>` redirections as UTF-16 with a byte order mark."""
    from shrink import cli as cli_module

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    context = "a.py\n---\nx = 1\n---\n"
    answer = section("a.py", "x = 2  # \u043f\u0440\u0438\u0432\u0456\u0442\n")
    (tmp_path / "answer.md").write_bytes(answer.encode(encoding))
    (tmp_path / "context.txt").write_bytes(context.encode(encoding))
    args = ["apply", "answer.md", "--context", "context.txt", "--root", str(tmp_path)]
    monkeypatch.chdir(tmp_path)
    assert cli_module.main(args) == 0
    assert (tmp_path / "a.py").read_text(
        encoding="utf-8"
    ) == "x = 2  # \u043f\u0440\u0438\u0432\u0456\u0442\n"
