"""``shrink mcp --root DIR``: a project served over MCP (stdio) to Claude
Desktop, Cursor, Qwen Code and any other MCP client.

The work is in :mod:`shrink.integrations.service`; this module only declares the
tools. The ``mcp`` package is imported when the server starts, not before.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import click

from shrink import messages
from shrink.check import command_problem, recover
from shrink.integrations.clients import CLIENTS, client_config, write_bundle

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from shrink.integrations.service import ShrinkService

INSTRUCTIONS = (
    "This server shows one project compressed, to save tokens. Start with "
    "project_context(task) instead of reading files one by one; call expand for the "
    "bodies you need; write changes with apply_answer, not with other file tools."
)


def build_server(service: ShrinkService) -> MCPServer:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    from shrink.integrations.service import ServiceError

    server = MCPServer("shrink", instructions=INSTRUCTIONS, log_level="WARNING")

    def call(run: Callable[[], str]) -> str:
        try:
            return run()
        except ServiceError as exc:
            raise ToolError(str(exc)) from None

    # structured_output=False: otherwise every result is sent twice
    @server.tool(structured_output=False)
    def project_context(
        task: str = "", paths: list[str] | None = None, context_id: str = "", part: int = 1
    ) -> str:
        """The project's code, compressed for a task: function bodies as `...` except
        those the task names. Give the whole task text. `paths` narrows it to some
        files or folders. Large projects come in parts: pass context_id and part."""
        return call(lambda: service.project_context(task, paths or (), context_id, part))

    @server.tool(structured_output=False)
    def expand(context_id: str, names: list[str]) -> str:
        """Show in full what project_context cut: files by path, or Python functions
        by name (`create_app`, `Store.open`). Needed before changing a hidden body."""
        return call(lambda: service.expand(context_id, names))

    @server.tool(structured_output=False)
    def apply_answer(context_id: str, answer: str, restart: bool = False) -> str:
        """Write changes to the project. `answer` holds `## File: <path>` sections
        (new files, whole) and `## Patch: <path>` sections (changed definitions of
        existing files), each with a fenced code block. Runs the project's tests if
        the user set them up; after a failure send only the fix."""
        return call(lambda: service.apply(context_id, answer, restart))

    return server


@click.command("mcp", context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--root",
    type=click.Path(file_okay=False, path_type=Path),
    help="Project folder to serve (default: the current one).",
)
@click.option(
    "--check",
    metavar="CMD",
    help="Test command run on every change before it is kept. Without it apply_answer "
    "writes nothing.",
)
@click.option("--write-unchecked", is_flag=True, help="Write changes without a test command.")
@click.option(
    "--allow-test-changes",
    is_flag=True,
    help="With --check, also let the model change existing tests and their settings.",
)
@click.option(
    "--print-config",
    type=click.Choice(CLIENTS),
    help="Print the settings to paste into a client, then exit. Nothing is changed.",
)
@click.option(
    "--mcpb",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write a Claude Desktop extension (.mcpb) to FILE, then exit.",
)
def command(  # noqa: PLR0917 - one parameter per Click option
    root: Path | None,
    check: str | None,
    write_unchecked: bool,
    allow_test_changes: bool,
    print_config: str | None,
    mcpb: Path | None,
) -> int:
    """Serve a project to Claude Desktop, Cursor or Qwen over MCP.

    \b
    Examples:
      shrink mcp --print-config cursor --check "python -m pytest -q"
      shrink mcp --mcpb shrink.mcpb
      shrink mcp --root . --check "python -m pytest -q"    (what the client runs)
    """
    # an empty optional setting of a .mcpb arrives as "" or as the placeholder itself
    check = None if check is None or not check.strip() or check.startswith("${") else check
    if mcpb is not None:
        write_bundle(mcpb)
        messages.info(f"wrote {mcpb}; in Claude Desktop: Settings, Extensions, install it")
        return 0
    if check is not None:
        problem = command_problem(check)
        if problem:
            raise click.UsageError(f"--check: {problem}")
    if print_config is not None:
        text, hint = client_config(print_config, root, check)
        click.echo(text)
        messages.info(hint)
        return 0
    folder = Path.cwd() if root is None else root
    if not folder.is_dir():
        raise click.UsageError(f"--root: no folder {folder}")
    try:
        from shrink.integrations.service import ShrinkService

        service = ShrinkService(
            folder,
            check,
            notices=recover(folder),  # a killed run may have left its changes in place
            write_unchecked=write_unchecked,
            allow_test_changes=allow_test_changes,
        )
        server = build_server(service)
    except ImportError as exc:
        messages.error(
            f"{exc}; install the MCP support in the shrink folder with: pip install -e .[mcp]"
        )
        return 1
    server.run("stdio")
    return 0


def run(args: list[str]) -> int:
    """Entry point used by ``shrink.cli.main`` for ``shrink mcp ...``."""
    try:
        result = command.main(args=args, prog_name="shrink mcp", standalone_mode=False)
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.exceptions.Exit as exc:
        return exc.exit_code
    except (KeyboardInterrupt, click.exceptions.Abort):
        return 130
    return result if isinstance(result, int) else 0
