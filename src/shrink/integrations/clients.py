"""Settings that connect ``shrink mcp`` to a client. They are printed or packed,
never written into a client's own files."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from shrink import __version__

CLIENTS = ("claude", "cursor", "qwen-code", "qwen-chat")

_WHERE = {
    "claude": "add to claude_desktop_config.json (Claude Desktop: Settings, Developer, Edit "
    "Config; the Microsoft Store version may keep it under %LOCALAPPDATA%\\Claude-Data\\Claude_* "
    "or %LOCALAPPDATA%\\Packages\\Claude_*), then restart Claude",
    "cursor": "save as .cursor/mcp.json in the project",
    "qwen-code": "merge into .qwen/settings.json in the project",
    "qwen-chat": "paste into Qwen Chat's MCP settings (its format is not documented; not checked)",
}


def _module_args() -> list[str]:
    """Start shrink with this Python without looking for modules in the current
    folder: a client may start the server in a project that brings its own
    ``shrink`` or ``click``."""
    if sys.version_info >= (3, 11):
        return ["-P", "-m", "shrink"]
    code = "import sys; sys.path.pop(0); from shrink.cli import main; sys.exit(main(sys.argv[1:]))"
    return ["-c", code]


def client_config(client: str, root: Path | None, check: str | None) -> tuple[str, str]:
    """``(JSON, where it goes)``. The server is this Python with this shrink."""
    if root is not None:
        folder = str(root.resolve())
    else:  # Cursor names the open project itself
        folder = "${workspaceFolder}" if client == "cursor" else str(Path.cwd())
    args = [*_module_args(), "mcp", "--root", folder]
    if check:
        args += ["--check", check]
    server: dict[str, object] = {"command": sys.executable, "args": args}
    if client == "qwen-code":
        server["timeout"] = 900_000  # a test run may take long
    return json.dumps({"mcpServers": {"shrink": server}}, indent=2, ensure_ascii=False), _WHERE[
        client
    ]


def _manifest() -> dict[str, object]:
    return {
        "manifest_version": "0.4",
        "name": "shrink",
        "display_name": "shrink",
        "version": __version__,
        "description": "Shows a project compressed to save tokens and merges the model's "
        "changes back, keeping them only if your tests pass.",
        "author": {"name": "Viktoriia Andrusyk"},
        "server": {
            "type": "uv",
            "entry_point": "server.py",
            "mcp_config": {
                "command": "uv",
                "args": [
                    "run",
                    "--directory",
                    "${__dirname}",
                    "server.py",
                    "--root",
                    "${user_config.project}",
                    "--check",
                    "${user_config.check}",
                ],
            },
        },
        "tools": [
            {"name": "project_context", "description": "The project's code, compressed"},
            {"name": "expand", "description": "Show files or functions in full"},
            {"name": "apply_answer", "description": "Write changes, gated by your tests"},
        ],
        "user_config": {
            "project": {
                "type": "directory",
                "title": "Project folder",
                "description": "The only folder the extension reads and writes.",
                "required": True,
            },
            "check": {
                "type": "string",
                "title": "Test command",
                "description": "For example: python -m pytest -q. Changes are kept only if it "
                "passes; without it nothing is written.",
                "required": False,
                "default": "",
            },
        },
    }


_SERVER = """\
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from shrink.cli import main

sys.exit(main(["mcp", *sys.argv[1:]]))
"""

_PYPROJECT = """\
[project]
name = "shrink-extension"
version = "{version}"
requires-python = ">=3.10"
dependencies = ["click>=8.1", "mcp>=2,<3"]
"""


def write_bundle(path: Path) -> None:
    """The extension: the manifest, this copy of shrink and what it depends on
    (Claude Desktop installs those with uv)."""
    package = Path(__file__).resolve().parents[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("manifest.json", json.dumps(_manifest(), indent=2))
        bundle.writestr("pyproject.toml", _PYPROJECT.format(version=__version__))
        bundle.writestr("server.py", _SERVER)
        for source in sorted(package.rglob("*")):
            if source.suffix == ".py" or source.name == "py.typed":
                bundle.write(source, f"src/shrink/{source.relative_to(package).as_posix()}")
