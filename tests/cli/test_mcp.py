"""``shrink mcp``: the protocol, and the settings it prints for clients."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from shrink import cli as cli_module
from shrink.integrations.clients import CLIENTS, client_config

pytest.importorskip("mcp")

from mcp import Client, StdioServerParameters

SRC = str(Path(__file__).resolve().parents[2] / "src")
F = "`" * 3


def text_of(result: object) -> str:
    return "\n".join(item.text for item in result.content)  # type: ignore[attr-defined]


def test_a_client_reads_and_writes_over_stdio(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("X = 1\n", encoding="utf-8")
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "shrink", "mcp", "--root", str(tmp_path), "--write-unchecked"],
        env={"PYTHONPATH": SRC, "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")},
    )

    async def talk() -> None:
        async with Client(server) as client:
            tools = [tool.name for tool in (await client.list_tools()).tools]
            assert tools == ["project_context", "expand", "apply_answer"]
            shown = await client.call_tool("project_context", {"task": "Set X to 2."})
            assert not shown.is_error and shown.structured_content is None
            context_id = text_of(shown).split()[1]
            expanded = await client.call_tool(
                "expand", {"context_id": context_id, "names": ["app.py"]}
            )
            assert "X = 1" in text_of(expanded)
            answer = f"## File: app.py\n{F}python\nX = 2\n{F}\n"
            written = await client.call_tool(
                "apply_answer", {"context_id": context_id, "answer": answer}
            )
            assert text_of(written).startswith("Written")
            failed = await client.call_tool("expand", {"context_id": "no", "names": []})
            assert failed.is_error and "unknown context_id" in text_of(failed)

    asyncio.run(talk())
    assert (tmp_path / "app.py").read_text(encoding="utf-8") == "X = 2\n"


@pytest.mark.parametrize("client", CLIENTS)
def test_printed_settings_start_this_server(tmp_path: Path, client: str) -> None:
    text, hint = client_config(client, tmp_path, "pytest -q")
    server = json.loads(text)["mcpServers"]["shrink"]
    assert server["command"] == sys.executable
    assert server["args"][-4:] == ["--root", str(tmp_path.resolve()), "--check", "pytest -q"]
    assert hint


def test_cursor_names_the_open_project(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_module.main(["mcp", "--print-config", "cursor"]) == 0
    args = json.loads(capsys.readouterr().out)["mcpServers"]["shrink"]["args"]
    assert "${workspaceFolder}" in args


@pytest.mark.parametrize(
    "args", [["--check", "a\nb"], ["--root", "no-such-folder-42"], ["--print-config", "x"]]
)
def test_bad_options_are_usage_errors(args: list[str]) -> None:
    assert cli_module.main(["mcp", *args]) == 2


def test_the_extension_holds_a_server_that_runs(tmp_path: Path) -> None:
    bundle = tmp_path / "shrink.mcpb"
    assert cli_module.main(["mcp", "--mcpb", str(bundle)]) == 0
    with zipfile.ZipFile(bundle) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        archive.extractall(tmp_path / "unpacked")
    assert manifest["server"]["type"] == "uv"
    assert set(manifest["user_config"]) == {"project", "check"}
    # an unset test command arrives as an empty argument
    done = subprocess.run(
        [sys.executable, "server.py", "--print-config", "claude", "--check", ""],
        cwd=tmp_path / "unpacked",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "--check" not in json.loads(done.stdout)["mcpServers"]["shrink"]["args"]
