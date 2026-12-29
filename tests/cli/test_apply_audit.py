"""The critical and high findings of the audit of 2026-12-23 (F-01..F-19): every
case here was written over a file wrongly, with exit code 0."""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from shrink import cli
from shrink.apply import apply_answer, context_files
from shrink.check import fix_request
from shrink.integrations import commands
from shrink.restore import restore

F = "`" * 3


def block(kind: str, path: str, code: str, lang: str = "python", fence: str = F) -> str:
    return f"## {kind}: {path}\n{fence}{lang}\n{code}{fence}\n"


def write(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def read(root: Path, path: str) -> str:
    return (root / path).read_text(encoding="utf-8")


def compress(runner: CliRunner, path: str, text: str, *args: str) -> tuple[str, str]:
    """The context shrink would give the model, and what it shows of the file."""
    result = runner.invoke(cli.cli, list(args), input=f"{path}\n---\n{text}---\n")
    assert result.exit_code == 0, result.stderr
    packed = result.stdout
    view = packed.split("---\n", 1)[1].split("\n---\n", 1)[0] + "\n"
    return packed, view


def run(code: str) -> dict[str, object]:
    """Import ``code`` as a module (dataclasses look theirs up by name)."""
    module = types.ModuleType("m")
    sys.modules["m"] = module
    try:
        exec(compile(code, "m.py", "exec"), module.__dict__)
    finally:
        del sys.modules["m"]
    return module.__dict__


# ---------------------------------------------------------------- F-01 lossy views


def test_a_cut_json_view_is_not_written_over_the_file(tmp_path: Path, runner: CliRunner) -> None:
    source = (
        '{\n  "name": "shop",\n  "stores": [\n'
        + ",\n".join(f'    "store-{i}"' for i in range(40))
        + "\n  ]\n}\n"
    )
    write(tmp_path, "stores.json", source)
    packed, view = compress(runner, "stores.json", source)
    assert "more items" in view
    answer = block("File", "stores.json", view.replace('"shop"', '"other"'), "json")
    _, errors = apply_answer(answer, tmp_path, context=packed)
    assert errors and "shortened" in errors[0]
    assert read(tmp_path, "stores.json") == source


def test_markers_for_cut_data_are_refused_without_a_context(tmp_path: Path) -> None:
    write(tmp_path, "s.json", '{"a": [1, 2, 3]}\n')
    _, errors = apply_answer(
        block("File", "s.json", '{"a": [1, "... +2 more items"]}\n', "json"), tmp_path
    )
    assert errors
    assert read(tmp_path, "s.json") == '{"a": [1, 2, 3]}\n'


def test_a_shortened_readme_is_not_written(tmp_path: Path, runner: CliRunner) -> None:
    source = "# Shop\n\nSee [the docs](https://example.com/docs) and press <kbd>F1</kbd>.\n"
    write(tmp_path, "README.md", source)
    packed, view = compress(runner, "README.md", source, "-l", "3")
    assert "https://example.com" not in view
    answer = block("File", "README.md", view.replace("press", "hit"), "markdown", F + "`")
    _, errors = apply_answer(answer, tmp_path, context=packed)
    assert errors
    assert read(tmp_path, "README.md") == source


# ---------------------------------------------------- F-02 statements without a name


@pytest.mark.parametrize("level", ["1", "3"])
def test_a_commented_call_is_not_duplicated(tmp_path: Path, runner: CliRunner, level: str) -> None:
    source = (
        "from plugins import register\n\n# the core plugin, once\nregister('core')\n\n\n"
        "def name():\n    return 'x'\n"
    )
    write(tmp_path, "m.py", source)
    packed, view = compress(runner, "m.py", source, "-l", level, "--keep", "name")
    answer = block("File", "m.py", view.replace("return 'x'", "return 'y'"))
    _, errors = apply_answer(answer, tmp_path, context=packed)
    assert not errors
    assert read(tmp_path, "m.py").count("register('core')") == 1
    assert "return 'y'" in read(tmp_path, "m.py")


def test_a_commented_listener_is_not_duplicated(tmp_path: Path, runner: CliRunner) -> None:
    source = (
        "const items = [];\n\n// wire up the form once\n"
        "document.querySelector('#add').addEventListener('click', addItem);\n\n"
        "function addItem() {\n  items.push(1);\n}\n"
    )
    write(tmp_path, "app.js", source)
    packed, view = compress(runner, "app.js", source, "-l", "1")
    answer = block("File", "app.js", view.replace("[];", "[0];"), "javascript")
    _, errors = apply_answer(answer, tmp_path, context=packed)
    assert not errors
    assert read(tmp_path, "app.js").count("addEventListener") == 1


def test_a_changed_call_replaces_the_old_one_in_a_patch(tmp_path: Path) -> None:
    write(tmp_path, "m.py", "app = make()\n\napp.add(Cors, origins=['*'])\n")
    _, errors = apply_answer(block("Patch", "m.py", "app.add(Cors, origins=['a'])\n"), tmp_path)
    assert not errors
    text = read(tmp_path, "m.py")
    assert "origins=['a']" in text and "'*'" not in text


# ---------------------------------------------------------------- F-03 CSS rules


@pytest.mark.parametrize(
    "patch",
    [".card{color:#b00}\n", "@media (max-width: 600px){.card{color:#b00}}\n"],
)
def test_a_css_patch_keeps_the_properties_the_model_never_saw(
    tmp_path: Path, runner: CliRunner, patch: str
) -> None:
    source = (
        ".card { padding: 1rem; border: 1px solid #ddd; }\n.title { font-size: 2rem; }\n"
        "@media (max-width: 600px) {\n  .card { padding: 0; margin: 0; }\n"
        "  .title { display: none; }\n}\n"
    )
    write(tmp_path, "s.css", source)
    packed, _ = compress(runner, "s.css", source, "-l", "3", "--patch")
    _, errors = apply_answer(block("Patch", "s.css", patch, "css"), tmp_path, context=packed)
    assert not errors
    text = read(tmp_path, "s.css")
    for kept in ("padding: 1rem", "solid #ddd", "margin: 0", "display: none", "font-size"):
        assert kept in text
    assert "color:#b00" in text


# -------------------------------------------------------------- F-04 definition order


@pytest.mark.parametrize("with_context", [True, False])
def test_new_definitions_come_before_their_first_use(
    tmp_path: Path, runner: CliRunner, with_context: bool
) -> None:
    source = "from dataclasses import dataclass\n\n\ndef show(item):\n    return str(item)\n"
    new = (
        "from dataclasses import dataclass\n\nLIMIT = 10\n\n\n@dataclass\nclass Item:\n"
        "    name: str\n\n\ndef show(item: Item, width: int = LIMIT):\n"
        "    return item.name[:width]\n"
    )
    write(tmp_path, "m.py", source)
    packed, _ = compress(runner, "m.py", source, "-l", "3", "--keep", "show")
    context = packed if with_context else None
    _, errors = apply_answer(block("File", "m.py", new), tmp_path, context=context)
    assert not errors
    run(read(tmp_path, "m.py"))


def test_a_new_helper_goes_above_the_main_block(tmp_path: Path) -> None:
    write(tmp_path, "m.py", "def main():\n    return 1\n\n\nif __name__ == 'm':\n    main()\n")
    patch = "def main():\n    return helper()\n\n\ndef helper():\n    return 2\n"
    _, errors = apply_answer(block("Patch", "m.py", patch), tmp_path)
    assert not errors
    run(read(tmp_path, "m.py"))


# ---------------------------------------------------------------- F-05 JS imports


def test_a_patch_import_adds_to_the_import_of_the_file(tmp_path: Path) -> None:
    write(
        tmp_path,
        "app.mjs",
        "import { apiFetch } from './api.js';\n\n"
        "export function load() {\n  return apiFetch('/todos');\n}\n",
    )
    patch = (
        "import { showMessage } from './api.js';\n\n"
        "export function fail() {\n  showMessage('x');\n}\n"
    )
    _, errors = apply_answer(block("Patch", "app.mjs", patch, "javascript"), tmp_path)
    assert not errors
    assert "import { apiFetch, showMessage } from './api.js';" in read(tmp_path, "app.mjs")


def test_a_patch_require_declares_each_name_once(tmp_path: Path) -> None:
    write(
        tmp_path,
        "app.js",
        "const { loadUser } = require('./db');\n\nfunction who(id) {\n  return loadUser(id);\n}\n",
    )
    patch = (
        "const { loadUser, saveUser } = require('./db');\n\n"
        "function keep(u) {\n  return saveUser(u);\n}\n"
    )
    _, errors = apply_answer(block("Patch", "app.js", patch, "javascript"), tmp_path)
    assert not errors
    text = read(tmp_path, "app.js")
    assert text.count("require(") == 1
    assert "const { loadUser, saveUser } = require('./db');" in text


# --------------------------------------------------- F-06, F-12 hidden function bodies

GUARDED = """\
import sys

try:
    import orjson

    def dumps(obj):
        return orjson.dumps(obj).decode()

except ImportError:
    import json

    def dumps(obj):
        return json.dumps(obj, separators=(',', ':'))

if sys.platform == 'win32':
    def data_dir():
        return 'C:/data'
else:
    def data_dir():
        return '/var/data'


def version():
    return 1
"""


@pytest.mark.parametrize("with_context", [True, False])
def test_functions_under_try_and_if_keep_their_bodies(
    tmp_path: Path, runner: CliRunner, with_context: bool
) -> None:
    write(tmp_path, "m.py", GUARDED)
    packed, view = compress(runner, "m.py", GUARDED, "-l", "3", "--patch")
    answer = block("File", "m.py", view + "\n\ndef banner():\n    return 'hi'\n")
    context = packed if with_context else None
    _, errors = apply_answer(answer, tmp_path, context=context)
    text = read(tmp_path, "m.py")
    if errors:  # refusing is fine, writing stubs is not
        assert text == GUARDED
        return
    names = run(text)
    assert names["dumps"]({"a": 1}) and names["data_dir"]()  # type: ignore[operator]


def test_an_invented_setter_body_is_not_written(tmp_path: Path, runner: CliRunner) -> None:
    source = (
        "class Account:\n    @property\n    def balance(self):\n        return self._balance\n\n"
        "    @balance.setter\n    def balance(self, value):\n        if value < 0:\n"
        "            raise ValueError('overdraft')\n        self._balance = value\n"
    )
    write(tmp_path, "a.py", source)
    packed, view = compress(runner, "a.py", source, "-l", "3", "--patch")
    invented = view.replace(
        "def balance(self, value):\n        ...",
        "def balance(self, value):\n        self._balance = value",
    )
    assert invented != view
    _, errors = apply_answer(block("File", "a.py", invented), tmp_path, context=packed)
    assert not errors
    assert "overdraft" in read(tmp_path, "a.py")


# ---------------------------------------------------- F-13, F-14 patches of classes

VALUE = (
    "class A:\n    def __init__(self):\n        self._v = 1\n\n    @property\n"
    "    def value(self):\n        return self._v\n\n    @value.setter\n"
    "    def value(self, v):\n        self._v = v\n"
)


def test_a_setter_patch_leaves_the_getter(tmp_path: Path) -> None:
    write(tmp_path, "m.py", VALUE)
    patch = "class A:\n    @value.setter\n    def value(self, v):\n        self._v = max(v, 0)\n"
    _, errors = apply_answer(block("Patch", "m.py", patch), tmp_path)
    assert not errors
    a = run(read(tmp_path, "m.py"))["A"]()  # type: ignore[operator]
    a.value = -5
    assert a.value == 0


def test_a_bare_class_header_keeps_decorators_and_bases(tmp_path: Path) -> None:
    write(
        tmp_path,
        "m.py",
        "from dataclasses import dataclass\n\n\nclass Base:\n    def hello(self):\n"
        "        return 'hi'\n\n\n@dataclass\nclass A(Base):\n    x: int = 0\n\n"
        "    def f(self):\n        return 1\n",
    )
    patch = "class A:\n    def f(self):\n        return 2\n"
    _, errors = apply_answer(block("Patch", "m.py", patch), tmp_path)
    assert not errors
    a = run(read(tmp_path, "m.py"))["A"](x=3)  # type: ignore[operator]
    assert a.hello() == "hi" and a.f() == 2


# ------------------------------------------------ F-07, F-08, F-11 reading the answer

APP = "items = []\n\n\ndef add(x):\n    items.append(x)\n"


@pytest.mark.parametrize(
    ("lang", "example"),
    [
        ("python", "add('demo item')\nprint('count:', len(items))\n"),
        ("bash", "pytest\n"),
        ("json", '{"count": 1}\n'),
    ],
)
def test_an_example_after_a_patch_is_not_applied(tmp_path: Path, lang: str, example: str) -> None:
    write(tmp_path, "app.py", APP)
    answer = (
        block("Patch", "app.py", "def count():\n    return len(items)\n")
        + f"\nExample usage:\n\n{F}{lang}\n{example}{F}\n"
    )
    _, errors = apply_answer(answer, tmp_path)
    assert not errors
    text = read(tmp_path, "app.py")
    assert "def count" in text
    assert "demo item" not in text and "pytest" not in text and '"count"' not in text


def test_a_later_success_does_not_hide_an_earlier_failure(tmp_path: Path) -> None:
    write(tmp_path, "app.py", "def main():\n    return 'a'\n")
    answer = (
        "## Patch: app.py\n"
        f"{F}python\n    marker = 1\n{F}\n"
        f"{F}python\ndef main():\n    return SUFFIX\n{F}\n"
    )
    _, errors = apply_answer(answer, tmp_path)
    assert errors
    assert "SUFFIX" not in read(tmp_path, "app.py")


@pytest.mark.parametrize(
    ("path", "lang", "code"),
    [
        ("js/app.js", "js:js/app.js", "const total = 1;\n"),
        ("s.css", "css:s.css", "body {\n  margin: 0;\n}\n"),
        ("README.md", "markdown", "# Demo\n\n```js{1,3}\nconst a = 1;\n```\n"),
    ],
)
def test_fence_info_is_not_taken_for_code(tmp_path: Path, path: str, lang: str, code: str) -> None:
    _, errors = apply_answer(block("File", path, code, lang, F + "`"), tmp_path)
    assert not errors
    assert read(tmp_path, path) == code


def test_a_first_line_glued_to_the_fence_is_still_code(tmp_path: Path) -> None:
    answer = f"## File: i.html\n{F}html<!doctype html>\n<p>x</p>\n{F}\n"
    _, errors = apply_answer(answer, tmp_path)
    assert not errors
    assert read(tmp_path, "i.html") == "<!doctype html>\n<p>x</p>\n"


# ---------------------------------------------------------------- F-09, F-10 HTML


def test_an_invented_inline_script_body_is_not_written(tmp_path: Path, runner: CliRunner) -> None:
    source = (
        "<!doctype html>\n<html>\n<body>\n<main></main>\n<script>\n"
        "function total(items) {\n  return items.reduce((s, i) => s + i.price * i.qty, 0);\n}\n"
        "</script>\n</body>\n</html>\n"
    )
    write(tmp_path, "page.html", source)
    packed, view = compress(runner, "page.html", source, "-l", "3")
    invented = view.replace("{/* ... */}", "{\n  return items.length;\n}")
    assert invented != view
    apply_answer(block("File", "page.html", invented, "html"), tmp_path, context=packed)
    text = read(tmp_path, "page.html")
    assert "i.price" in text and "items.length" not in text


def test_a_second_form_does_not_replace_the_first(tmp_path: Path) -> None:
    write(
        tmp_path,
        "i.html",
        '<!doctype html>\n<html>\n<body>\n<form id="search">\n  <input name="q">\n</form>\n'
        "</body>\n</html>\n",
    )
    patch = '<form id="login">\n  <input name="user">\n</form>\n'
    apply_answer(block("Patch", "i.html", patch, "html"), tmp_path)
    assert 'id="search"' in read(tmp_path, "i.html")


def test_a_script_patch_changes_the_one_inline_script(tmp_path: Path) -> None:
    write(
        tmp_path,
        "i.html",
        '<!doctype html>\n<html>\n<body>\n<button id="go">Go</button>\n<script>\n'
        "  const btn = document.querySelector('#go');\n"
        "  btn.addEventListener('click', () => save(1));\n</script>\n</body>\n</html>\n",
    )
    patch = (
        "<script>\n  const btn = document.querySelector('#go');\n"
        "  btn.addEventListener('click', () => save(2));\n</script>\n"
    )
    _, errors = apply_answer(block("Patch", "i.html", patch, "html"), tmp_path)
    assert not errors
    text = read(tmp_path, "i.html")
    assert text.count("<script>") == 1 and text.count("const btn") == 1
    assert "save(2)" in text and "save(1)" not in text


# ------------------------------------------------- F-15 decorators, F-16 fragments


def test_a_new_decorator_is_kept_when_the_body_was_hidden(
    tmp_path: Path, runner: CliRunner
) -> None:
    source = (
        "router = make()\n\n\n@router.delete('/items')\ndef delete_item(item_id: int, db=None):\n"
        "    db.delete(item_id)\n    return {'ok': True}\n"
    )
    write(tmp_path, "r.py", source)
    packed, _ = compress(runner, "r.py", source, "-l", "3", "--patch")
    patch = (
        "@router.delete('/items', guard=admin)\ndef delete_item(item_id: int, db=None):\n    ...\n"
    )
    _, errors = apply_answer(block("Patch", "r.py", patch), tmp_path, context=packed)
    assert not errors
    text = read(tmp_path, "r.py")
    assert "guard=admin" in text and "db.delete(item_id)" in text


def test_context_lines_of_a_fragment_are_not_written_twice(tmp_path: Path) -> None:
    source = (
        "def deposit(acc, x):\n    acc.check()\n    acc.balance += x\n    acc.save()\n\n\n"
        "def withdraw(acc, x):\n    acc.check()\n    acc.balance -= x\n    acc.save()\n"
    )
    write(tmp_path, "bank.py", source)
    patch = "    acc.check()\n    acc.balance += x\n    acc.balance -= acc.fee\n    acc.save()\n"
    _, errors = apply_answer(block("Patch", "bank.py", patch), tmp_path)
    text = read(tmp_path, "bank.py")
    if errors:
        assert text == source
        return
    assert text.count("acc.check()") == 2 and text.count("acc.save()") == 2
    assert "acc.fee" in text


# ------------------------------------------------------------- F-17 the repair round


def test_a_fix_is_applied_on_top_of_the_first_answer(tmp_path: Path) -> None:
    write(tmp_path, "main.py", "def build():\n    return []\n")
    first = write(
        tmp_path,
        "answer.md",
        block("File", "money.py", "def cents(text):\n    return int(float(text))\n")
        + block(
            "Patch",
            "main.py",
            "from money import cents\n\n\ndef build():\n    return [cents('2.00')]\n",
        ),
    )
    fix = write(
        tmp_path,
        "fix.md",
        block("Patch", "money.py", "def cents(text):\n    return round(float(text) * 100)\n"),
    )
    code = cli.main(["apply", str(first), str(fix), "--root", str(tmp_path)])
    assert code == 0
    assert "round(" in read(tmp_path, "money.py")
    assert "cents('2.00')" in read(tmp_path, "main.py")


def test_a_fix_request_quotes_the_code_the_output_points_at(tmp_path: Path) -> None:
    merged = b"def a():\n    return 1\n\n\ndef cents(t):\n    return int(t)\n"
    output = f'File "{tmp_path / "money.py"}", line 6, in cents\nValueError'
    request = fix_request("pytest", output, tmp_path, [(tmp_path / "money.py", merged)])
    assert "def cents(t):" in request and "def a():" not in request
    assert "## Patch:" in request and "previous answer stays" in request.lower()


# ----------------------------------------------------------- F-18 the --context file

LOAD = "def load(path):\n    return open(path).read()\n"
INVENTED = block("Patch", "m.py", "def load(path):\n    return 'invented'\n")


@pytest.mark.parametrize("preamble", ["Add caching to load().\n\n", "\n"])
def test_text_before_the_first_file_keeps_the_context(tmp_path: Path, preamble: str) -> None:
    write(tmp_path, "m.py", LOAD)
    context = preamble + "m.py\n---\ndef load(path):\n    ...\n---\n"
    assert list(context_files(context)) == ["m.py"]
    apply_answer(INVENTED, tmp_path, context=context)
    assert read(tmp_path, "m.py") == LOAD


def test_a_context_without_files_is_an_error(tmp_path: Path) -> None:
    write(tmp_path, "m.py", LOAD)
    _, errors = apply_answer(INVENTED, tmp_path, context="just the task\n")
    assert errors
    assert read(tmp_path, "m.py") == LOAD


# ---------------------------------------------------------------- F-19 .cmd agents

windows = pytest.mark.skipif(os.name != "nt", reason="batch files are a Windows thing")


@windows
def test_an_npm_shim_is_started_without_cmd(tmp_path: Path) -> None:
    script = write(tmp_path, "node_modules/agent/cli.js", "\n")
    write(tmp_path, "node.exe", "")
    shim = write(
        tmp_path, "agent.cmd", '@ECHO off\n"%_prog%"  "%dp0%\\node_modules\\agent\\cli.js" %*\n'
    )
    argv = commands._argv(str(shim), ['say "x & echo INJECTED"'])
    assert argv == [str(tmp_path / "node.exe"), str(script), 'say "x & echo INJECTED"']


@windows
def test_a_plain_batch_file_refuses_command_characters(tmp_path: Path) -> None:
    shim = write(tmp_path, "agent.cmd", "@echo off\necho %*\n")
    assert commands._argv(str(shim), ["plain words"]) == [str(shim), "plain words"]
    with pytest.raises(click.UsageError):
        commands._argv(str(shim), ["x & echo INJECTED"])


# ------------------------------------------------------------- the editing profile


def test_edit_is_the_safe_profile_in_one_option(runner: CliRunner) -> None:
    source = (
        "def parse(text):\n    return text.split(',')\n\n\n"
        "def other(value):\n    total = value + 1\n    return total * 2\n"
    )
    packed = f"m.py\n---\n{source}---\n"
    task = "use parse() for the new column"
    one = runner.invoke(cli.cli, ["--edit", task], input=packed)
    long = runner.invoke(
        cli.cli, ["-l", "3", "--task", task, "--brief", "--dedent", "--patch"], input=packed
    )
    assert one.exit_code == 0, one.stderr
    assert one.stdout == long.stdout
    assert "split(',')" in one.stdout and "total * 2" not in one.stdout


# ---------------------------------------------------- formatting stays as it was


def test_a_css_merge_adds_no_blank_lines(tmp_path: Path, runner: CliRunner) -> None:
    source = "* { margin: 0; }\n\n.a {\n  color: red;\n}\n\n.b {\n  color: blue;\n}\n"
    write(tmp_path, "s.css", source)
    packed, _ = compress(runner, "s.css", source, "-l", "2")
    patch = block("Patch", "s.css", ".b {\n  color: green;\n}\n", "css")
    _, errors = apply_answer(patch, tmp_path, context=packed)
    assert not errors
    assert read(tmp_path, "s.css") == source.replace("blue", "green")


def test_a_joined_import_in_a_page_keeps_its_indentation(tmp_path: Path) -> None:
    write(
        tmp_path,
        "i.html",
        '<!doctype html>\n<html>\n<body>\n  <script type="module">\n'
        '    import { a } from "./m.js";\n\n    a();\n  </script>\n</body>\n</html>\n',
    )
    patch = '<script type="module">\nimport { b } from "./m.js";\n\nb();\n</script>\n'
    _, errors = apply_answer(block("Patch", "i.html", patch, "html"), tmp_path)
    assert not errors
    assert '\n    import { a, b } from "./m.js";\n' in read(tmp_path, "i.html")
    assert "\n    b();\n" in read(tmp_path, "i.html")


# ------------------------------------------- what the check of these fixes found


@pytest.mark.parametrize(
    ("path", "source", "patch", "both"),
    [
        (
            "server.js",
            "const app = express();\n\napp.use(express.json());\n",
            "app.use(express.static('public'));\n",
            ("express.json()", "express.static('public')"),
        ),
        (
            "ui.js",
            "document.getElementById('f').addEventListener('submit', () => {\n  save();\n});\n",
            "document.getElementById('f').addEventListener('reset', () => {\n  clear();\n});\n",
            ("'submit'", "'reset'"),
        ),
        ("r.py", "registry.append(Route('/a'))\n", "registry.append(Route('/b'))\n", ("/a", "/b")),
        ("u.py", "urls += [path('a')]\n", "urls += [path('b')]\n", ("'a'", "'b'")),
        (
            "boot.py",
            "with app.context():\n    create_all()\n",
            "with app.context():\n    seed()\n",
            ("create_all()", "seed()"),
        ),
        (
            "main.js",
            "const { createApp } = Vue;\n\ncreateApp({}).mount('#a');\n",
            "const { ref } = Vue;\n",
            ("createApp", "ref }"),
        ),
    ],
)
def test_a_patch_adding_a_similar_statement_keeps_the_first(
    tmp_path: Path, path: str, source: str, patch: str, both: tuple[str, str]
) -> None:
    write(tmp_path, path, source)
    lang = "javascript" if path.endswith("js") else "python"
    _, errors = apply_answer(block("Patch", path, patch, lang), tmp_path)
    assert not errors
    text = read(tmp_path, path)
    assert all(part in text for part in both), text


def test_a_fragment_line_is_not_anchored_in_another_method(tmp_path: Path) -> None:
    source = (
        "class Bank:\n    def withdraw(self, acc, x):\n        acc.balance -= x\n\n"
        "    def deposit(self, acc, x):\n        acc.balance += x\n        acc.save()\n\n"
        "    def close(self, acc):\n        acc.open = False\n        acc.save()\n"
    )
    write(tmp_path, "b.py", source)
    patch = "        acc.balance -= x\n        acc.save()\n"
    _, errors = apply_answer(block("Patch", "b.py", patch), tmp_path)
    assert not errors
    assert read(tmp_path, "b.py").count("acc.save()") == 3


def test_a_rejected_body_keeps_async_comments_and_decorators(
    tmp_path: Path, runner: CliRunner
) -> None:
    source = (
        "import functools\n\n\nasync def load(db):\n    # SECURITY: check first\n"
        "    rows = await db.all()\n    return rows\n\n\ndef retry(f):\n"
        "    @functools.wraps(f)\n    def wrapper():\n        return f()\n\n    return wrapper\n"
    )
    write(tmp_path, "m.py", source)
    packed, _ = compress(runner, "m.py", source, "-l", "3", "--patch")
    patch = "def load(db):\n    return []\n\n\ndef retry(f):\n    return f\n"
    _, errors = apply_answer(block("Patch", "m.py", patch), tmp_path, context=packed)
    assert not errors
    assert read(tmp_path, "m.py") == source


@pytest.mark.parametrize(
    ("path", "lang", "source", "first", "second"),
    [
        (
            "s.js",
            "javascript",
            "const app = express();\n\napp.listen(3000);\n",
            "function list(req, res) {\n  res.json([]);\n}\n",
            "app.get('/b', list);\n",
        ),
        (
            "m.py",
            "python",
            "app = make()\n",
            "from todos import router\n",
            "app.include_router(router)\n",
        ),
    ],
)
def test_a_second_patch_block_that_is_part_of_the_change_is_applied(  # noqa: PLR0917
    tmp_path: Path, path: str, lang: str, source: str, first: str, second: str
) -> None:
    write(tmp_path, path, source)
    answer = block("Patch", path, first, lang) + f"\nThen register it:\n\n{F}{lang}\n{second}{F}\n"
    _, errors = apply_answer(answer, tmp_path)
    assert not errors
    assert second.strip() in read(tmp_path, path)


@pytest.mark.parametrize("kind", ["application/json", "text/template", "importmap"])
def test_a_data_script_is_replaced_not_merged(tmp_path: Path, kind: str) -> None:
    ident = "" if kind == "importmap" else ' id="d"'
    page = (
        f'<!doctype html>\n<html>\n<body>\n<script type="{kind}"{ident}>\n'
        '  {"theme": "light"}\n</script>\n</body>\n</html>\n'
    )
    write(tmp_path, "i.html", page)
    patch = f'<script type="{kind}"{ident}>\n  {{"theme": "dark"}}\n</script>\n'
    _, errors = apply_answer(block("Patch", "i.html", patch, "html"), tmp_path)
    assert not errors
    text = read(tmp_path, "i.html")
    assert "dark" in text and "light" not in text


def test_a_css_addition_leaves_rules_of_the_same_selector_alone(
    tmp_path: Path, runner: CliRunner
) -> None:
    source = (
        ".a {\n  color: red;\n}\n\n@media print {\n  .a {\n    margin: 0;\n  }\n}\n\n"
        ".a {\n  height: 5px;\n}\n\n@media print {\n  .b {\n    padding: 4px;\n  }\n}\n"
    )
    write(tmp_path, "s.css", source)
    packed, _ = compress(runner, "s.css", source, "-l", "3")
    patch = block("Patch", "s.css", ".hero {\n  color: blue;\n}\n", "css")
    _, errors = apply_answer(patch, tmp_path, context=packed)
    assert not errors
    assert read(tmp_path, "s.css").startswith(source)


def test_an_object_key_is_not_a_use_of_the_name(tmp_path: Path) -> None:
    write(tmp_path, "m.js", "const state = { render: null };\n\nstart(state);\n")
    patch = "const render = make(state);\n"
    _, errors = apply_answer(block("Patch", "m.js", patch, "javascript"), tmp_path)
    assert not errors
    text = read(tmp_path, "m.js")
    assert text.index("const state") < text.index("const render")


def test_a_fix_may_change_the_function_the_tests_pointed_at(
    tmp_path: Path, runner: CliRunner
) -> None:
    source = "def total(xs):\n    return 0\n\n\ndef other():\n    return 1\n"
    write(tmp_path, "m.py", source)
    packed, _ = compress(runner, "m.py", source, "-l", "3", "--patch")
    first = block("Patch", "m.py", "def other():\n    return 2\n")
    fix = block("Patch", "m.py", "def total(xs):\n    return sum(xs)\n")
    apply_answer(first, tmp_path, context=packed, fixes=[fix], check=lambda changes: True)
    assert "return sum(xs)" in read(tmp_path, "m.py")


@pytest.mark.parametrize(
    ("path", "source", "patch", "kept"),
    [
        (
            "a.js",
            "app.use((req, res, next) => {\n  log(req);\n  next();\n});\n",
            "app.use((req, res, next) => {\n  auth(req);\n  next();\n});\n",
            "log(req)",
        ),
        ("r.js", "routes.push({ path: '/a' });\n", "routes.push({ path: '/b' });\n", "'/a'"),
        (
            "c.js",
            "document.addEventListener('click', onDelete);\n",
            "document.addEventListener('click', onEdit);\n",
            "onDelete",
        ),
        (
            "t.js",
            "try {\n  loadTheme();\n} catch (e) {\n  console.error(e);\n}\n",
            "try {\n  loadUser();\n} catch (e) {\n  console.error(e);\n}\n",
            "loadTheme()",
        ),
        (
            "w.py",
            "with app.context():\n    create_all()\n    commit()\n",
            "with app.context():\n    seed()\n    commit()\n",
            "create_all()",
        ),
        (
            "f.py",
            "for p in PLUGINS:\n    p.load()\n    log(p)\n",
            "for p in PLUGINS:\n    p.check()\n    log(p)\n",
            "p.load()",
        ),
    ],
)
def test_a_patch_never_drops_a_statement_it_only_resembles(
    tmp_path: Path, path: str, source: str, patch: str, kept: str
) -> None:
    write(tmp_path, path, source)
    lang = "javascript" if path.endswith("js") else "python"
    _, errors = apply_answer(block("Patch", path, patch, lang), tmp_path)
    assert not errors
    assert kept in read(tmp_path, path)


def test_a_block_that_keeps_every_line_replaces_the_old_one(tmp_path: Path) -> None:
    write(tmp_path, "m.py", "if DEBUG:\n    trace()\n")
    _, errors = apply_answer(
        block("Patch", "m.py", "if DEBUG:\n    trace()\n    profile()\n"), tmp_path
    )
    assert not errors
    assert read(tmp_path, "m.py").count("trace()") == 1


def test_stubbed_listeners_are_not_written_twice(tmp_path: Path, runner: CliRunner) -> None:
    source = (
        "document.querySelector('#a').addEventListener('click', () => {\n  add(1);\n  show();\n"
        "});\n\ndocument.querySelector('#b').addEventListener('click', () => {\n  reset();\n"
        "  show();\n});\n\nfunction show() {\n  draw();\n}\n"
    )
    write(tmp_path, "app.js", source)
    packed, view = compress(runner, "app.js", source, "-l", "3")
    answer = block("File", "app.js", view + "\nfunction clear() {\n  reset();\n}\n", "javascript")
    _, errors = apply_answer(answer, tmp_path, context=packed)
    assert not errors
    text = read(tmp_path, "app.js")
    assert text.count("addEventListener") == 2 and "add(1)" in text and "function clear" in text


def test_a_new_line_that_stands_deeper_elsewhere_is_inserted(tmp_path: Path) -> None:
    source = (
        "def a():\n    save()\n\n\ndef run(x):\n    prepare()\n    if x:\n        save()\n"
        "    finish()\n"
    )
    write(tmp_path, "m.py", source)
    _, errors = apply_answer(block("Patch", "m.py", "    prepare()\n    save()\n"), tmp_path)
    assert not errors
    assert "    prepare()\n    save()\n    if x:\n" in read(tmp_path, "m.py")


@pytest.mark.parametrize(
    "prose", ["Then add the health check route:", "Now add the usage endpoint:"]
)
def test_prose_words_do_not_drop_part_of_a_patch(tmp_path: Path, prose: str) -> None:
    write(tmp_path, "s.js", "const app = make();\n")
    answer = (
        block("Patch", "s.js", "function usage(req, res) {\n  res.end();\n}\n", "javascript")
        + f"\n{prose}\n\n{F}javascript\napp.get('/h', usage);\n{F}\n"
    )
    _, errors = apply_answer(answer, tmp_path)
    assert not errors
    assert "app.get('/h', usage);" in read(tmp_path, "s.js")


def test_a_body_on_the_last_line_of_a_long_signature_is_kept(
    tmp_path: Path, runner: CliRunner
) -> None:
    source = "def add(a,\n        b): return a + b\n\n\ndef other():\n    return 1\n"
    write(tmp_path, "m.py", source)
    packed, _ = compress(runner, "m.py", source, "-l", "3", "--patch")
    patch = block("Patch", "m.py", "def add(a, b):\n    return a - b\n")
    _, errors = apply_answer(patch, tmp_path, context=packed)
    assert not errors
    assert "return a + b" in read(tmp_path, "m.py")


OVERLOADED = (
    "import typing as t\n\n\n"
    "class Group:\n"
    "    @t.overload\n"
    "    def command(self, f: int) -> int: ...\n\n"
    "    @t.overload\n"
    "    def command(self, f: str) -> str: ...\n\n"
    "    def command(self, f):\n"
    "        return f\n"
)


def test_a_patch_of_an_overloaded_method_replaces_the_implementation() -> None:
    patch = "class Group:\n    def command(self, f):\n        return f * 2\n"
    out = restore(OVERLOADED, patch, "core.py", partial=True).text
    assert "return f * 2" in out and out.count("@t.overload") == 2
    assert out.count("def command") == 3


def test_a_fix_request_shows_the_code_the_model_could_not_change(tmp_path: Path) -> None:
    (tmp_path / "core.py").write_text(OVERLOADED, encoding="utf-8")
    text = fix_request("pytest", "failed", tmp_path, kept=[("core.py", "Group.command")])
    assert "their signatures" in text and "def command(self, f):\n        return f" in text
    assert "overload" not in text  # the implementation, not the signatures
    assert "their signatures" not in fix_request("pytest", "failed", tmp_path)


def test_a_body_a_fix_wrote_is_not_reported_as_rejected(tmp_path: Path) -> None:
    (tmp_path / "h.py").write_text("def h():\n    return 1\n", encoding="utf-8")
    patch = "## Patch: h.py\n```python\ndef h():\n    return {}\n```\n"
    context = "h.py\n---\ndef h():\n    ...\n---\n"
    check = lambda changes: True  # noqa: E731 - the tests pass
    reports, errors = apply_answer(
        patch.format(2), tmp_path, context=context, fixes=[patch.format(3)], check=check
    )
    assert errors == [] and reports[0].reverted == []
    assert "return 3" in (tmp_path / "h.py").read_text(encoding="utf-8")


def test_a_fix_request_quotes_the_getter_that_was_rejected(tmp_path: Path) -> None:
    code = (
        "class C:\n    @property\n    def x(self):\n        return 'GET'\n\n"
        "    @x.setter\n    def x(self, v):\n        self.v = 'SET'\n"
    )
    (tmp_path / "c.py").write_text(code, encoding="utf-8")
    text = fix_request("pytest", "failed", tmp_path, kept=[("c.py", "C.x")])
    assert "'GET'" in text and "'SET'" not in text


def test_a_same_named_method_of_another_class_stays_reported(tmp_path: Path) -> None:
    code = (
        "class A:\n    def go(self):\n        return 1\n\n\n"
        "class B:\n    def go(self):\n        return 2\n"
    )
    (tmp_path / "h.py").write_text(code, encoding="utf-8")
    context = "h.py\n---\nclass A:\n    def go(self):\n        ...\n\n"
    context += "class B:\n    def go(self):\n        ...\n---\n"
    patch = "## Patch: h.py\n```python\nclass {}:\n    def go(self):\n        return 9\n```\n"
    check = lambda changes: True  # noqa: E731 - the tests pass
    reports, errors = apply_answer(
        patch.format("A"), tmp_path, context=context, fixes=[patch.format("B")], check=check
    )
    assert errors == [] and reports[0].reverted == ["A.go"]


def test_a_new_signature_with_the_old_body_stays_reported(tmp_path: Path) -> None:
    code = "def f(a):\n    return a\n\n\ndef g():\n    return 1\n"
    (tmp_path / "h.py").write_text(code, encoding="utf-8")
    context = "h.py\n---\ndef f(a):\n    ...\n\ndef g():\n    ...\n---\n"
    first = "## Patch: h.py\n```python\ndef f(a, b=0):\n    return a + b\n```\n"
    fix = "## Patch: h.py\n```python\ndef g():\n    return 2\n```\n"
    check = lambda changes: True  # noqa: E731 - the tests pass
    reports, errors = apply_answer(first, tmp_path, context=context, fixes=[fix], check=check)
    assert errors == [] and reports[0].reverted == ["f"]


# ------------------------------------------------ a method patched without its class
# Indented lines are only added. A method the file has would keep its old lines beside
# the new ones, so it is written only if it comes out exactly as it was sent.

STORE = (
    "class Store:\n    def price(self, raw):\n        value = float(raw)\n"
    "        return round(value, 2)\n\n    def name(self):\n        return 'a'\n"
)


@pytest.mark.parametrize(
    ("source", "method"),
    [
        (  # a changed line
            STORE,
            "    def price(self, raw):\n        value = float(raw.strip())\n"
            "        return round(value, 2)\n",
        ),
        (  # a new signature
            STORE,
            "    def price(self, raw, digits=2):\n        value = float(raw)\n"
            "        return round(value, digits)\n",
        ),
        (  # lines left out: added, or the whole new body?
            STORE,
            "    def price(self, raw):\n        raw = raw.strip()\n",
        ),
        (  # which class?
            "class A:\n    def get(self):\n        return 1\n\n\n"
            "class B(A):\n    def get(self):\n        return 2\n",
            "    def get(self):\n        return 3\n",
        ),
        (  # a top-level function sent indented
            "def total(x):\n    return x\n",
            "    def total(x):\n        return x + 1\n",
        ),
        (  # a gap marker beside the method
            STORE,
            "    ...\n    def name(self):\n        return 'b'\n",
        ),
        (  # tabs in the file
            "class C:\n\tdef f(self):\n\t\treturn 1\n",
            "    def f(self):\n        return 2\n",
        ),
    ],
)
def test_a_changed_method_sent_without_its_class_is_not_written(
    tmp_path: Path, source: str, method: str
) -> None:
    write(tmp_path, "s.py", source)
    _, errors = apply_answer(block("Patch", "s.py", method), tmp_path)
    assert errors and "class Name:" in errors[0]
    assert read(tmp_path, "s.py") == source


def test_the_same_method_under_its_class_line_replaces_the_old_one(tmp_path: Path) -> None:
    write(tmp_path, "s.py", STORE)
    patch = "class Store:\n    def price(self, raw):\n        return float(raw)\n"
    _, errors = apply_answer(block("Patch", "s.py", patch), tmp_path)
    assert not errors
    text = read(tmp_path, "s.py")
    assert "round" not in text and "def name" in text


def test_a_method_that_only_gains_lines_keeps_its_decorator(tmp_path: Path) -> None:
    source = "class C:\n    @cached\n    def size(self):\n        return len(self)\n"
    write(tmp_path, "s.py", source)
    patch = "    def size(self):\n        check(self)\n        return len(self)\n"
    _, errors = apply_answer(block("Patch", "s.py", patch), tmp_path)
    assert not errors
    assert read(tmp_path, "s.py") == source.replace(
        "        return", "        check(self)\n        return"
    )


CART = (
    "export class Cart extends Base {\n  items = [];\n\n  total() {\n    let sum = 0;\n"
    "    return sum;\n  }\n\n  static of(x) {\n    return x;\n  }\n\n"
    "  of() {\n    return 1;\n  }\n}\n"
)


@pytest.mark.parametrize(
    "patch",
    [
        "  total() {\n    let sum = 1;\n    return sum;\n  }\n",  # without its class
        "  // adds up\n  total() {\n    let sum = 1;\n    return sum;\n  }\n",
        "class Cart {\n  total() {\n    let sum = 1;\n    return sum;\n  }\n}\n",  # half
        CART.replace("  static of(x) {\n    return x;\n  }\n\n", ""),  # a static twin gone
    ],
)
def test_a_javascript_method_patch_does_not_break_the_class(tmp_path: Path, patch: str) -> None:
    write(tmp_path, "cart.js", CART)
    _, errors = apply_answer(block("Patch", "cart.js", patch, "javascript"), tmp_path)
    assert errors and read(tmp_path, "cart.js") == CART


def test_a_javascript_class_patched_with_all_its_members_is_applied(tmp_path: Path) -> None:
    source = CART.replace("items = [];", "items =\n    base;")
    write(tmp_path, "cart.js", source)
    patch = source.replace("let sum = 0;", "let sum = 1;")
    _, errors = apply_answer(block("Patch", "cart.js", patch, "javascript"), tmp_path)
    assert not errors and read(tmp_path, "cart.js") == patch


def test_a_javascript_method_at_the_left_edge_is_not_appended(tmp_path: Path) -> None:
    write(tmp_path, "cart.js", CART)
    patch = "total() {\nlet sum = 1;\nreturn sum;\n}\n"  # the compact layout
    _, errors = apply_answer(block("Patch", "cart.js", patch, "javascript"), tmp_path)
    assert errors and read(tmp_path, "cart.js") == CART


@pytest.mark.parametrize(
    "head",
    [
        "#secret() {",
        "static #secret() {",
        "async #secret() {",
        "[Symbol.iterator]() {",
        "static [key]() {",
        "*[Symbol.iterator]() {",
        '"a-b"() {',
    ],
)
def test_a_javascript_method_with_an_unusual_name_is_not_appended(
    tmp_path: Path, head: str
) -> None:
    write(tmp_path, "cart.js", CART)
    _, errors = apply_answer(
        block("Patch", "cart.js", f"{head}\n  return 2\n}}\n", "javascript"), tmp_path
    )
    assert "without its class" in str(errors) and read(tmp_path, "cart.js") == CART


@pytest.mark.parametrize(
    "call",
    [
        'describe("x", function () {\n  go();\n});\n',
        "if (ready(1)) {\n  go();\n}\n",
        "init(app)\n{\n  go();\n}\n",
        "[first, second].forEach(x => {\n  go();\n});\n",
        ";[first].map(function (x) {\n  go();\n});\n",
        '"use strict";\nif (app) {\n  go();\n}\n',
    ],
)
def test_a_javascript_statement_that_looks_like_a_method_is_added(
    tmp_path: Path, call: str
) -> None:
    write(tmp_path, "app.js", "const app = 1;\n")
    _, errors = apply_answer(block("Patch", "app.js", call, "javascript"), tmp_path)
    assert not errors and "go();" in read(tmp_path, "app.js")


def test_a_line_ending_in_an_increment_does_not_hide_the_next_member(tmp_path: Path) -> None:
    source = "class C {\n  a = i++;\n  b = 2;\n}\n"
    write(tmp_path, "c.js", source)
    patch = "class C {\n  a = i++\n  b = 3;\n}\n"
    _, errors = apply_answer(block("Patch", "c.js", patch, "javascript"), tmp_path)
    assert not errors and "b = 3" in read(tmp_path, "c.js")


@pytest.mark.parametrize("doc", ["", '  """Both\n  lines."""\n'])
def test_an_anchor_method_may_leave_out_or_reindent_its_docstring(tmp_path: Path, doc: str) -> None:
    source = 'class C:\n    def f(self):\n        """Both\n        lines."""\n        return 1\n'
    write(tmp_path, "s.py", source)
    patch = f" def f(self):\n{doc}  return 1\n def g(self):\n  return 2\n"
    _, errors = apply_answer(block("Patch", "s.py", patch), tmp_path)
    assert not errors, errors
    text = read(tmp_path, "s.py")
    assert text.startswith(source) and "def g(self):" in text
