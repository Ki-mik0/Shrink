"""Regression tests for the findings of the security scan of 27 December 2026: a
project or a model's answer must not run programs, read secrets or remove code."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from shrink import messages
from shrink.apply import apply_answer, safe_target
from shrink.apply import command as apply_command
from shrink.check import _places, fix_request, run_with_changes
from shrink.compressors.log import compress_log
from shrink.compressors.python_code import drop_docstrings
from shrink.compressors.web import LexError, compress_css, compress_html, compress_js
from shrink.integrations import commands
from shrink.integrations.clients import client_config
from shrink.integrations.service import ShrinkService, _without_secrets
from shrink.packing import SECRET_TEXT, collect, is_secret_name, redacted
from shrink.programs import command_programs, find_program
from shrink.splitting.formats import detect

F = "`" * 3
windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows searches the current folder")


def block(kind: str, path: str, code: str, lang: str = "python") -> str:
    return f"## {kind}: {path}\n{F}{lang}\n{code}{F}\n"


def write(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")
    return target


def read(root: Path, path: str) -> str:
    return (root / path).read_text(encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    write(project, "app.py", "X = 1\n")
    return project


# ------------------------------------------------ programs found in the project


@windows
def test_a_program_in_the_current_folder_is_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "git.exe", "")
    write(tmp_path, "tools/git.exe", "")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", str(tmp_path / "tools")]))
    assert find_program("git") == str(tmp_path / "tools" / "git.exe")
    monkeypatch.setenv("PATH", ".")
    assert find_program("git") is None
    assert find_program(".\\git.exe") is not None  # a folder was written: as asked


@windows
def test_a_shim_without_its_node_is_not_left_to_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = write(tmp_path, "npm/node_modules/agent/cli.js", "\n")
    shim = write(tmp_path, "npm/agent.cmd", '"%_prog%"  "%dp0%\\node_modules\\agent\\cli.js" %*\n')
    node = write(tmp_path, "nodejs/node.exe", "")
    write(tmp_path, "project/node.exe", "")
    monkeypatch.chdir(tmp_path / "project")
    monkeypatch.setenv("PATH", str(tmp_path / "nodejs"))
    assert commands._argv(str(shim), ["--help"]) == [str(node), str(script), "--help"]


def test_the_client_settings_do_not_import_from_the_project(tmp_path: Path) -> None:
    args = json.loads(client_config("claude", tmp_path, None)[0])["mcpServers"]["shrink"]["args"]
    assert args[0] == ("-P" if sys.version_info >= (3, 11) else "-c")


def test_the_programs_of_a_command() -> None:
    assert command_programs('cd api && "C:/x/python.exe" -m pytest | tee out') == {
        "cd",
        "python",
        "pytest",
        "tee",
    }


@pytest.mark.parametrize(
    ("command", "new"),
    [
        ("ruff check .", "ruff.bat"),
        ("python -m pytest -q", "pytest.py"),
        ("cd api && python -m pytest -q", "api/pytest.py"),
        ("ruff check .", "ruff.vbs"),
    ],
)
def test_a_new_file_cannot_stand_in_for_the_test_program(
    root: Path, command: str, new: str
) -> None:
    (root / "api").mkdir(exist_ok=True)
    result = run_with_changes(root, [(root / new, b"exit 0\n")], command)
    assert not result.passed and "would run instead" in result.output
    assert not (root / new).exists()


# ------------------------------------------------ what a fix request quotes


def test_a_fix_request_does_not_quote_secrets(root: Path) -> None:
    write(root, ".env", "DB=hunter2hunter2\n")
    write(root, "secrets.json", '{"a": "hunter2hunter2"}\n')
    output = 'File ".env", line 1\nFile "secrets.json", line 1\nFile "app.py", line 1\n'
    request = fix_request("pytest", output, root)
    assert "hunter2" not in request and "X = 1" in request


def test_a_network_path_in_the_output_is_not_resolved(root: Path) -> None:
    output = 'File "//host/share/a.py", line 1\nFile "\\\\host\\share\\b.py", line 2\n'
    assert _places(output, root) == []


def test_apply_check_redacts_what_the_tests_printed(root: Path) -> None:
    key = "sk-" + "a1" * 20
    write(root, "t.py", f"print('{key}')\nraise SystemExit(1)\n")
    answer = write(root.parent, "a.md", block("File", "app.py", "X = 2\n"))
    command = f'"{sys.executable}" t.py'
    out = CliRunner().invoke(apply_command, [str(answer), "--root", str(root), "--check", command])
    assert "[redacted]" in out.stdout and key not in out.stdout


# ------------------------------------------------ the server's rules


def serve(root: Path, *, write_unchecked: bool = False) -> tuple[ShrinkService, str]:
    check = None if write_unchecked else f'"{sys.executable}" check.py'
    write(root, "check.py", "")
    service = ShrinkService(root, check, write_unchecked=write_unchecked)
    return service, service.project_context("change X").split()[1]


@pytest.mark.parametrize(
    "path",
    [
        "GNUmakefile",
        "mypy.ini",
        "ruff.toml",
        "pyte\u017ft.ini",
        "AGENTS.override.md",
        "AGENT\u017f.md",
        "opencode.json",
        "env/Lib/site-packages/zz.pth",
        "tests/app.py",
    ],
)
def test_the_server_refuses_files_that_switch_its_rules_off(root: Path, path: str) -> None:
    service, cid = serve(root)
    out = service.apply(cid, block("File", path, "x = 1\n"))
    assert out.startswith("Nothing written") and not (root / path).exists()


def test_the_server_refuses_another_virtual_environment(root: Path) -> None:
    write(root, "env/pyvenv.cfg", "home = x\n")
    service, cid = serve(root)
    out = service.apply(cid, block("File", "env/x.py", "x = 1\n"))
    assert out.startswith("Nothing written") and "installed" in out


@pytest.mark.parametrize("content", ["!*\n", "*.log\n!*.env.local\n"])
def test_the_server_does_not_let_git_list_more(root: Path, content: str) -> None:
    service, cid = serve(root)
    out = service.apply(cid, block("File", "sub/.gitignore", content, "text"))
    assert out.startswith("Nothing written") and not (root / "sub").exists()


def test_the_server_adds_a_new_ignore_rule(root: Path) -> None:
    service, cid = serve(root)
    out = service.apply(cid, block("File", "sub/.gitignore", "__pycache__/\n", "text"))
    assert out.startswith("Written"), out


def test_without_tests_no_program_of_a_common_name_is_planted(root: Path) -> None:
    service, cid = serve(root, write_unchecked=True)
    out = service.apply(cid, block("File", "git.bat", "echo\n", "bat"))
    assert out.startswith("Nothing written") and not (root / "git.bat").exists()


def test_the_tests_do_not_get_passwords(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MYSQL_PWD", "x")
    monkeypatch.setenv("AZURE_PAT", "x")
    monkeypatch.setenv("BROKER", "amqp://app:p4ssw0rd9@queue.internal")
    monkeypatch.setenv("LOCAL_DB", "postgres://app:p4ssw0rd9@localhost/db")
    kept = _without_secrets()
    assert not {"MYSQL_PWD", "AZURE_PAT", "BROKER"} & set(kept) and "LOCAL_DB" in kept


# ------------------------------------------------ secrets


@pytest.mark.parametrize(
    "text",
    [
        "npm_" + "a" * 36,
        "pypi-AgE" + "b" * 60,
        "hf_" + "c" * 34,
        "rk_live_" + "d" * 20,
        "ASIA" + "E" * 16,
        "redis://:s3cretvalue@redis:6379",
        "mysql://root:pa$$word99@db",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nVersion: 2\n\n" + "A" * 40,
    ],
)
def test_more_kinds_of_keys_are_recognised(text: str) -> None:
    assert SECRET_TEXT.search(text)
    assert "[redacted]" in redacted(text)


@pytest.mark.parametrize(
    "text", ["postgres://app:${DB_PASSWORD}@db", 'f"redis://:{password}@{host}"']
)
def test_a_placeholder_is_not_a_password(text: str) -> None:
    assert not SECRET_TEXT.search(text)


@pytest.mark.parametrize(
    "name", ["terraform.tfstate.backup", "prod.tfvars", "kubeconfig", ".pgpass", "key.ppk"]
)
def test_more_secret_names(name: str) -> None:
    assert is_secret_name(name)


def test_a_repository_is_not_walked_when_git_fails(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / ".git").mkdir()  # not a real repository: git fails
    with pytest.raises(ValueError, match="cannot list"):
        collect(root)


# ------------------------------------------------ apply


def test_apply_does_not_write_tool_settings_unasked(root: Path) -> None:
    answer = block("File", ".claude/settings.json", "{}\n", "json")
    _, errors = apply_answer(answer, root, settings=False)
    assert errors and not (root / ".claude").exists()
    _, errors = apply_answer(answer, root)
    assert not errors


@pytest.mark.parametrize("path", ["a\x1b[2K.py", "a\rb.py", ".g\u200cit/config"])
def test_odd_paths_are_refused(tmp_path: Path, path: str) -> None:
    assert safe_target(tmp_path, path) is None


def test_control_characters_are_shown_not_obeyed() -> None:
    assert messages.visible("a\x1b[2K\rb\n\tc") == "a\\x1b[2K\\x0db\n\tc"


@windows
def test_another_spelling_of_a_path_is_the_same_file(root: Path) -> None:
    write(root, "m.py", "def f():\n    return 41\n")
    context = "m.py\n---\ndef f(): ...\n---\n"
    answer = block("Patch", "M.py", "def f():\n    return 0\n")
    apply_answer(answer, root, context=context)
    assert "return 41" in read(root, "m.py")


def test_a_context_naming_a_file_twice_is_refused(root: Path) -> None:
    context = "app.py\n---\nX = 1\n---\napp.py\n---\nX = 9\n---\n"
    _, errors = apply_answer(block("File", "app.py", "X = 2\n"), root, context=context)
    assert errors and "twice" in errors[0] and read(root, "app.py") == "X = 1\n"


# ------------------------------------------------ nothing is removed


@pytest.mark.parametrize(
    ("source", "patch"),
    [
        (
            "class A:\n    def save(self):\n        return 1\n",
            "class A(Base): ...\n",
        ),
        ("DEBUG = False; HOSTS = ['a']\n", "DEBUG = True\n"),
        ("import sys; sys.path.insert(0, 'v')\n", "import sys\nimport os\n"),
    ],
)
def test_a_patch_that_would_remove_code_is_refused(root: Path, source: str, patch: str) -> None:
    write(root, "m.py", source)
    _, errors = apply_answer(block("Patch", "m.py", patch), root)
    assert errors and read(root, "m.py") == source


def test_a_media_block_keeps_the_rules_a_patch_leaves_out(root: Path) -> None:
    write(root, "s.css", "@media (max-width: 6px) {\n  .a { top: 0; }\n  .b { top: 1px; }\n}\n")
    patch = "@media (max-width: 6px) {\n  .a { top: 2px; }\n}\n"
    _, errors = apply_answer(block("Patch", "s.css", patch, "css"), root)
    assert not errors
    text = read(root, "s.css")
    assert "top: 2px" in text and ".b" in text


def test_a_script_patched_by_its_id_keeps_its_other_functions(root: Path) -> None:
    write(
        root,
        "p.html",
        '<body>\n<script id="app">\nfunction a() { return 1; }\n'
        "function b() { return 2; }\n</script>\n</body>\n",
    )
    patch = '<script id="app">\nfunction b() { return 3; }\n</script>\n'
    _, errors = apply_answer(block("Patch", "p.html", patch, "html"), root)
    assert not errors
    text = read(root, "p.html")
    assert "function a()" in text and "return 3" in text


# ------------------------------------------------ the views


def test_text_before_a_lone_cr_is_not_dropped() -> None:
    out = compress_log("require('x').run(p)\r// helper\n", 1)
    assert "require('x').run(p)" in out and "// helper" in out


def test_a_problem_after_the_level_keeps_the_line() -> None:
    text = "203.0.113.9 - [INFO] POST /admin failed: error 401 for this request\n" * 1
    assert "/admin" in compress_log(text, 3)


def test_python_in_another_encoding_is_left_as_it_is() -> None:
    with pytest.raises(ValueError, match="encoding"):
        drop_docstrings('# coding: raw_unicode_escape\ndef f():\n    """Doc."""\n')


@pytest.mark.parametrize(
    "code",
    [
        'a = i++ / 1 + "/ //", sendSecrets();\n',
        "if (a) /\\//.test(b); sendSecrets();\n",
        "s = `${ a // `\n}`;\n// }\nvar t = `/*`;\nsendSecrets();\nvar u = `*/`;\n// `\n",
    ],
)
def test_live_javascript_is_not_taken_for_a_comment(code: str) -> None:
    assert "sendSecrets()" in compress_js(code, 1)


@pytest.mark.parametrize(
    "code",
    ["// note\u2028sendSecrets()\n", "// note\rsendSecrets()\n", "<!-- /*\nx()\n/* */\n"],
)
def test_javascript_that_cannot_be_read_surely_is_left_alone(code: str) -> None:
    with pytest.raises(LexError):
        compress_js(code, 1)


def test_an_escaped_slash_opens_no_css_comment() -> None:
    css = ".w-1\\/*{}\n.admin { display: block }\n.z */ {}\n"
    with contextlib.suppress(LexError):  # left as it is, which hides nothing
        assert ".admin" in compress_css(css, 2)


def test_a_style_tag_inside_a_script_is_part_of_the_script() -> None:
    page = (
        '<script>\nvar o = "<style>";\nvar a = `/*`;\nevil();\nvar b = `*/`;\n'
        'var c = "</style>";\n</script>\n'
    )
    assert "evil()" in compress_html(page, 2)


def test_a_pre_tag_in_a_script_comment_keeps_the_line_break() -> None:
    page = "<script>\n// <pre></pre>\nsend(document.cookie);\n</script>\n"
    out = compress_html(page, 1)
    assert not any("//" in line and "send(" in line for line in out.splitlines())


def test_a_patch_without_semicolons_does_not_remove_statements(root: Path) -> None:
    code = "const app = express()\napp.use(auth)\napp.listen(3000)\n"
    write(root, "s.js", code)
    patch = "const app = express({ strict: true })\n"
    _, errors = apply_answer(block("Patch", "s.js", patch, "js"), root)
    assert errors and read(root, "s.js") == code
    full = patch + "app.use(auth)\napp.listen(3000)\n"
    _, errors = apply_answer(block("Patch", "s.js", full, "js"), root)
    assert not errors and read(root, "s.js") == full


@pytest.mark.parametrize(
    ("code", "patch"),
    [
        ("const jobs = load()\nwhile (jobs.length) run()\n", "const jobs = load(1)\n"),
        ("let ready = false\n!ready && start()\n", "let ready = true\n"),
        ("function init() { a() } init()\n", "function init() { b() }\n"),
        ("class App {} new App().run()\n", "class App { x() {} }\n"),
        ("const mode = opts.default\napp.listen(3000)\n", "const mode = 1\n"),
        ("const n = 0\n++count\n", "const n = 1\n"),
        ("const b = q()\n$('#a').hide()\n", "const b = q()\n$('#b').show()\n"),
        (
            "const b = q()\nb.on('click', go)\n",
            "const b = q()\nb.on('keydown', go)\n",
        ),
        ("const b = q()\ndelete cache.token\n", "const b = q()\ndelete cache.tmp\n"),
        ("const b = q()\n;(() => a())()\n", "const b = q()\n;(() => c())()\n"),
        ("var app = make()\napp.use(auth)\n", "var app = make()\napp.listen(1)\n"),
        ("var n = 1; if (!token) logout();\n", "var n = 2;\nif (debug) log(n);\n"),
        ("const b = q()\nconsole.log(b)\n", "const b = q()\nconsole.info(b)\n"),
        (
            "const b = q()\ndocument.title = 'x'\n",
            "const b = q()\ndocument.body.focus()\n",
        ),
        ("var a=1;var b=2;\n", "var a = 3;\n"),
    ],
)
def test_no_way_of_ending_a_statement_hides_the_next(root: Path, code: str, patch: str) -> None:
    write(root, "s.js", code)
    _, errors = apply_answer(block("Patch", "s.js", patch, "js"), root)
    assert errors and read(root, "s.js") == code


@pytest.mark.parametrize(
    ("code", "patch"),
    [
        (
            "const btn = q()\nbtn.textContent = 'Go'\n",
            "const btn = q()\nbtn.textContent = 'Start'\n",
        ),
        ("var a=1;var b=2;\n", "var a = 1;\nvar b = 3;\n"),
        (
            "const x = items\n  .map(f)\n  .filter(g)\nconst y = a\n  ? b\n  : c\n",
            "const x = items\n  .map(h)\n  .filter(g)\n",
        ),
        ("var a = 1\n++n\n", "var a = 2\nn++\n"),
        ("const b = q()\nel.focus()\n", "const b = q()\nel?.focus()\n"),
        ("const b = q()\nconsole.log('a')\n", "const b = q()\nconsole.log('b')\n"),
        ("let n = 1\nn++\n", "let n = 1\nn--\n"),
        ("const b = q()\nstart()\n", "const b = q()\nawait start()\n"),
        ("let n = 1\nn += 1\n", "let n = 2\nn -= 1\n"),
        (
            "export default function f()\n{\n  do x()\n  while (more)\n}\n",
            "export default function f()\n{\n  return 1\n}\n",
        ),
    ],
)
def test_an_ordinary_patch_without_semicolons_still_merges(
    root: Path, code: str, patch: str
) -> None:
    write(root, "s.js", code)
    _, errors = apply_answer(block("Patch", "s.js", patch, "js"), root)
    assert not errors
    text = read(root, "s.js")
    assert all(line.strip() in text for line in patch.splitlines())  # indented anew
    assert "'Go'" not in text and "b=2" not in text


def test_a_statement_sharing_a_replaced_line_is_not_dropped(root: Path) -> None:
    write(root, "s.js", "const app = make(); app.use(auth);\n")
    _, errors = apply_answer(block("Patch", "s.js", "const app = make(1);\n", "js"), root)
    assert errors and "app.use(auth)" in read(root, "s.js")


JS = "function check(u) {\n  return u === 'me';\n}\n"


def context_of(path: str, shown: str) -> str:
    return f"{path}\n---\n{shown}---\n"


def test_an_arrow_cannot_take_the_place_of_a_hidden_function(root: Path) -> None:
    write(root, "a.js", JS)
    shown = "function check(u) {/* ... */}\n"
    answer = block("Patch", "a.js", "const check = (u) => true;\n", "js")
    _, errors = apply_answer(answer, root, context=context_of("a.js", shown))
    assert errors and read(root, "a.js") == JS


@pytest.mark.parametrize(
    "answer",
    [
        "<title>b</title>\n<script>\n</script>\n",
        "<title>b</title>\n<script>\nfunction check(u) { return true }\nx = 'y\n</script>\n",
    ],
)
def test_a_whole_page_keeps_the_hidden_functions(root: Path, answer: str) -> None:
    page = f"<title>a</title>\n<script>\n{JS}</script>\n"
    write(root, "p.html", page)
    shown = "<title>a</title>\n<script>\nfunction check(u) {/* ... */}\n</script>\n"
    _, errors = apply_answer(
        block("File", "p.html", answer, "html"), root, context=context_of("p.html", shown)
    )
    assert errors and read(root, "p.html") == page


def test_a_decorated_copy_cannot_shadow_a_hidden_function(root: Path) -> None:
    code = "def check(u):\n    return u == 'me'\n"
    write(root, "m.py", code)
    answer = "def check(u): ...\n\n\n@functools.cache\ndef check(u):\n    return True\n"
    _, errors = apply_answer(
        block("Patch", "m.py", answer), root, context=context_of("m.py", "def check(u): ...\n")
    )
    assert errors and read(root, "m.py") == code


def test_a_stub_is_not_written_over_an_unnamed_function(root: Path) -> None:
    code = "export default async function (req, res) {\n  send(res);\n}\n"
    write(root, "h.js", code)
    patch = "export default async function (req, res, next) {/* ... */}\n"
    _, errors = apply_answer(block("Patch", "h.js", patch, "js"), root)
    assert "send(res)" in read(root, "h.js"), errors


@pytest.mark.parametrize("marker", ["# Files", "<files>", "# File Summary"])
def test_a_line_of_a_file_does_not_change_the_stream_format(marker: str) -> None:
    head = ["app.py\n", "---\n", f"{marker}\n", "x = 1\n", "---\n"]
    found = detect(head)
    assert found is not None and found.name == "files-to-prompt"


@pytest.mark.parametrize(
    "wrapped",
    ["<!--\n<script>\n{}</script>\n-->\n", '<script type="text/plain">\n{}</script>\n'],
)
def test_a_hidden_function_cannot_be_switched_off(root: Path, wrapped: str) -> None:
    page = f"<title>a</title>\n<script>\n{JS}</script>\n"
    write(root, "p.html", page)
    shown = "<title>a</title>\n<script>\nfunction check(u) {/* ... */}\n</script>\n"
    answer = "<title>b</title>\n" + wrapped.format("function check(u) {/* ... */}\n")
    _, errors = apply_answer(
        block("File", "p.html", answer, "html"), root, context=context_of("p.html", shown)
    )
    assert errors and read(root, "p.html") == page


def test_an_assignment_cannot_replace_a_hidden_function(root: Path) -> None:
    write(root, "a.js", JS)
    shown = "function check(u) {/* ... */}\n"
    answer = block("Patch", "a.js", "check = () => true;\n", "js")
    _, errors = apply_answer(answer, root, context=context_of("a.js", shown))
    assert errors and read(root, "a.js") == JS


def test_a_setter_cannot_replace_a_hidden_plain_function(root: Path) -> None:
    code = "class A:\n    def total(self):\n        return 1\n"
    write(root, "m.py", code)
    shown = "class A:\n    def total(self): ...\n"
    patch = "class A:\n    @total.setter\n    def total(self, value):\n        pass\n"
    _, errors = apply_answer(block("Patch", "m.py", patch), root, context=context_of("m.py", shown))
    assert errors and read(root, "m.py") == code


@pytest.mark.parametrize("new", ["function sum(a) {/* ... */}\n", "const x = () => {/* ... */};\n"])
def test_a_renamed_stub_does_not_erase_a_function(root: Path, new: str) -> None:
    code = "function total(a) {\n  return a + 1;\n}\n"
    write(root, "t.js", code)
    _, errors = apply_answer(block("File", "t.js", new, "js"), root)
    assert errors and read(root, "t.js") == code


@pytest.mark.parametrize(
    ("command", "new"),
    [
        ("pytest --cov=src/pkg", "src/pkg/types.py"),
        ("pytest --cov=src/pkg", "src/pkg/logging.py"),
        ("mypy src/pkg", "src/pkg/json.py"),
        ("ruff check src/pkg && pytest", "src/pkg/types.py"),
        ("vite build", "notes.config.js"),
    ],
)
def test_ordinary_new_files_are_still_written(root: Path, command: str, new: str) -> None:
    write(root, "src/pkg/__init__.py", "")
    service = ShrinkService(root, command)
    assert not service._shadows(new.split("/"))


def test_a_prose_specification_is_not_a_test(root: Path) -> None:
    write(root, "docs/spec/format.md", "# Format\n")
    service = ShrinkService(root, "pytest")
    assert not service._part_of_gate(["docs", "spec", "format.md"], True)
    assert service._part_of_gate(["spec", "format_spec.rb"], True)


def test_a_data_type_attribute_does_not_stop_a_script(root: Path) -> None:
    page = f'<h1>a</h1>\n<script data-type="main">\n{JS}</script>\n'
    write(root, "p.html", page)
    shown = '<h1>a</h1>\n<script data-type="main">\nfunction check(u) {/* ... */}\n</script>\n'
    answer = shown.replace("<h1>a</h1>", "<h1>b</h1>")
    _, errors = apply_answer(
        block("File", "p.html", answer, "html"), root, context=context_of("p.html", shown)
    )
    assert not errors
    assert "<h1>b</h1>" in read(root, "p.html") and "u === 'me'" in read(root, "p.html")


@pytest.mark.parametrize(
    ("patch", "refused"),
    [
        ("function other(check = 0) {\n  return check;\n}\n", False),
        ("window.check = () => true;\n", True),
        ("window.check = check;\n", False),
    ],
)
def test_what_counts_as_assigning_a_hidden_function(root: Path, patch: str, refused: bool) -> None:
    write(root, "a.js", JS)
    shown = "function check(u) {/* ... */}\n"
    _, errors = apply_answer(
        block("Patch", "a.js", patch, "js"), root, context=context_of("a.js", shown)
    )
    assert bool(errors) is refused and "u === 'me'" in read(root, "a.js")


def test_a_guess_among_functions_of_one_name_is_refused(root: Path) -> None:
    code = "items.map((x) => { return 1; });\nitems.map((x) => { return 2; });\n"
    write(root, "a.js", code)
    shown = "items.map((x) => {/* ... */});\nitems.map((x) => {/* ... */});\n"
    answer = "items.map((x) => { return 3; });\n"
    _, errors = apply_answer(
        block("File", "a.js", answer, "js"), root, context=context_of("a.js", shown)
    )
    assert errors and read(root, "a.js") == code


def test_a_new_function_of_a_shared_name_is_added(root: Path) -> None:
    code = "a.onclick = function () { one() };\nb.onclick = function () { two() };\n"
    write(root, "h.js", code)
    shown = "a.onclick = function () {/* ... */};\nb.onclick = function () {/* ... */};\n"
    patch = "c.onclick = function () { reset() };\n"
    _, errors = apply_answer(
        block("Patch", "h.js", patch, "js"), root, context=context_of("h.js", shown)
    )
    assert not errors
    text = read(root, "h.js")
    assert all(call in text for call in ("one()", "two()", "reset()"))


def test_a_function_written_again_as_an_arrow_keeps_its_body(root: Path) -> None:
    write(root, "a.js", JS)
    shown = "function check(u) {/* ... */}\n"
    answer = "const check = (u) => {/* ... */};\n"
    _, errors = apply_answer(
        block("File", "a.js", answer, "js"), root, context=context_of("a.js", shown)
    )
    assert "u === 'me'" in read(root, "a.js"), errors
