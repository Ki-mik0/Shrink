"""``shrink pack``: which files go to a model, and that they read back."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from shrink import cli as cli_module
from shrink.apply import context_files
from shrink.packing import collect, is_secret_name, pack_text

git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def make(root: Path, files: dict[str, str | bytes]) -> None:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))


def names(root: Path, *paths: str) -> list[str]:
    return [path for path, _ in collect(root, [Path(p) for p in paths]).files]


def test_only_safe_text_files_are_collected(tmp_path: Path) -> None:
    make(
        tmp_path,
        {
            "app/main.py": "X = 1\r\n",
            ".env": "TOKEN=abc\n",
            ".env.example": "TOKEN=\n",
            "server.pem": "x\n",
            "logo.png": b"\x89PNG\0\0",
            "latin.txt": b"caf\xe9",
            "uv.lock": "lock\n",
            "notes.txt": "key AKIAABCDEFGHIJKLMNOP\n",
            "node_modules/pkg/index.js": "x\n",
            "big.json": "[" + "1," * 300_000 + "1]",
        },
    )
    project = collect(tmp_path)
    assert project.files == [(".env.example", "TOKEN=\n"), ("app/main.py", "X = 1\n")]
    left_out = " ".join(project.skipped)
    for name in (".env (", "server.pem", "logo.png", "latin.txt", "uv.lock", "notes.txt", "big"):
        assert name in left_out


def test_a_named_lock_file_is_read_but_a_secret_is_not(tmp_path: Path) -> None:
    make(tmp_path, {"uv.lock": "lock\n", ".env": "A=1\n"})
    assert names(tmp_path, "uv.lock", ".env") == ["uv.lock"]


@pytest.mark.parametrize("path", ["..", "missing.py"])
def test_a_path_outside_or_missing_is_an_error(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError, match=r"outside|no such"):
        collect(tmp_path, [Path(path)])


@pytest.mark.parametrize(
    ("name", "secret"),
    [
        ("config/.env.local", True),
        ("prod.env", True),
        ("id_ed25519", True),
        ("id_ed25519.pub", False),
        ("secrets.yaml", True),
        ("secrets.py", False),
    ],
)
def test_secret_names(name: str, secret: bool) -> None:
    assert is_secret_name(name) is secret


@git
def test_gitignored_files_are_left_out(tmp_path: Path) -> None:
    make(tmp_path, {".gitignore": "local.py\n", "local.py": "x\n", "app.py": "y\n"})
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert names(tmp_path) == [".gitignore", "app.py"]


def test_separators_inside_a_file_change_the_format(tmp_path: Path) -> None:
    files = [("a.md", "example:\n---\nb.py\n---\nx\n"), ("c.py", "y = 1\n")]
    text, fmt = pack_text(files)
    assert fmt == "cxml"
    assert sorted(context_files(text)) == ["a.md", "c.py"]
    assert pack_text(files[1:])[1] == "files-to-prompt"


def test_pack_gives_what_the_filter_gives(
    tmp_path: Path, capsysbinary: pytest.CaptureFixture[bytes], runner: CliRunner
) -> None:
    code = "def total(lines):\n    result = 0\n    for line in lines:\n        result += line\n"
    make(tmp_path, {"m.py": code + "    return result\n"})
    args = ["--edit", "Add a discount."]
    piped = runner.invoke(cli_module.cli, args, input=pack_text(collect(tmp_path).files)[0])
    assert cli_module.main(["pack", "--root", str(tmp_path), *args]) == 0
    assert capsysbinary.readouterr().out == piped.stdout_bytes


def test_pack_writes_utf8_and_does_not_read_its_own_output(tmp_path: Path) -> None:
    make(tmp_path, {"a.md": "привіт\n", "context.txt": "old\n"})
    out = tmp_path / "context.txt"
    assert cli_module.main(["pack", "--root", str(tmp_path), "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "привіт" in text and "old" not in text


@pytest.mark.parametrize("args", [[], ["nowhere"]])
def test_pack_with_nothing_to_read_fails(tmp_path: Path, args: list[str]) -> None:
    paths = [str(tmp_path / a) for a in args]
    assert cli_module.main(["pack", "--root", str(tmp_path), *paths]) == 2


def test_the_pack_is_read_back_as_apply_reads_it(tmp_path: Path) -> None:
    rule = "=" * 16
    files = [("a.txt", f"{rule}\nFile: q.py\n{rule}\nx\n"), ("app.py", "y = 1\n")]
    text, _ = pack_text(files)
    assert sorted(context_files(text)) == ["a.txt", "app.py"]


@pytest.mark.parametrize(
    "content",
    [
        "k = 'github_pat_" + "a" * 50 + "'\n",
        "k = 'glpat-" + "a" * 24 + "'\n",
        '{"private_key": "-----BEGIN PRIVATE KEY-----\\n' + "A" * 40 + '"}\n',
        "url = 'postgres://admin:hunter2password@db/app'\n",
    ],
)
def test_keys_and_passwords_are_not_packed(tmp_path: Path, content: str) -> None:
    make(tmp_path, {"settings.txt": content})
    assert collect(tmp_path).files == []


@pytest.mark.parametrize("path", [r"\\host\share\x.py", "//host/share/x.py"])
def test_a_network_path_is_not_looked_up(tmp_path: Path, path: str) -> None:
    with pytest.raises(ValueError, match="network"):
        collect(tmp_path, [Path(path)])


@pytest.mark.parametrize(
    "content",
    [
        "url = 'postgres://user:password@localhost/db'\n",
        "url = 'postgres://admin:hunter2x@127.0.0.1/db'\n",
        "url = 'https://user:changeme@host.test/'\n",
    ],
)
def test_placeholder_passwords_are_not_secrets(tmp_path: Path, content: str) -> None:
    make(tmp_path, {"README.md": content})
    assert names(tmp_path) == ["README.md"]
