"""Does the changed click work? Behaviour checks for ``task.md``.

The starter project is the installed click package (:data:`VERSION`), copied by
:func:`materialize`: third-party code is not kept in this repository. The checks
run the copy with the answer's files over it, in a separate Python process with a
minimal environment, like the other tasks' checks.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

STARTER = Path(__file__).resolve().parent / "starter"
VERSION = "8.5.1"
TIMEOUT = 120

Check = Callable[[Any], None]
CHECKS: list[tuple[str, Check]] = []


def check(name: str) -> Callable[[Check], Check]:
    def register(function: Check) -> Check:
        CHECKS.append((name, function))
        return function

    return register


def available() -> bool:
    try:
        return importlib.metadata.version("click") == VERSION
    except importlib.metadata.PackageNotFoundError:
        return False


def materialize() -> None:
    """The installed package as the task's starter project."""
    if not available():
        sys.exit(f"the click task needs click=={VERSION}: pip install click=={VERSION}")
    spec = importlib.util.find_spec("click")
    assert spec is not None and spec.origin is not None
    target = STARTER / "click"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(spec.origin).parent.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        copy = target / path.name
        # written only when different: another run may be reading the starter
        if not copy.is_file() or copy.read_text(encoding="utf-8") != text:
            copy.write_text(text, encoding="utf-8", newline="\n")


def run_checks(files: dict[str, str]) -> dict[str, str | None] | None:
    """``{check name: None if it passed, else why not}`` for the starter with
    ``files`` written over it; ``None`` if the right click is not installed."""
    if not available():
        return None
    materialize()
    with tempfile.TemporaryDirectory(prefix="shrink-eval-", ignore_cleanup_errors=True) as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(STARTER, project, ignore=shutil.ignore_patterns("__pycache__"))
        for path, text in files.items():
            target = (project / path).resolve()
            if not target.is_relative_to(project.resolve()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "WINDIR")}
        env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(project)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT,
                env=env,
                cwd=tmp,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {name: f"timed out after {TIMEOUT} s" for name, _ in CHECKS}
    last = done.stdout.strip().rsplit("\n", 1)[-1] if done.stdout.strip() else ""
    try:
        result: dict[str, str | None] = json.loads(last)
    except json.JSONDecodeError:
        why = (done.stderr.strip().splitlines() or ["the checks did not report"])[-1]
        return {name: why for name, _ in CHECKS}
    return result


# ------------------------------------------------------------------ checks (child)


def invoke(click: Any, command: Any, *args: str) -> Any:
    from click.testing import CliRunner

    result = CliRunner().invoke(command, list(args))
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result


def output(click: Any, command: Any, *args: str) -> str:
    result = invoke(click, command, *args)
    assert result.exit_code == 0, f"{' '.join(args)}: exit {result.exit_code}: {result.output!r}"
    return str(result.output)


def group_with_remove(click: Any, **settings: Any) -> Any:
    @click.group(**settings)
    def cli() -> None:
        pass

    @cli.command("remove", aliases=["rm", "del"])
    @click.pass_context
    def remove(ctx: Any) -> None:
        """Remove it."""
        click.echo(f"removed as {ctx.info_name}")

    @cli.command()
    def add() -> None:
        """Add it."""
        click.echo("added")

    return cli


def duration_command(click: Any, **option: Any) -> Any:
    @click.command()
    @click.option("--t", type=click.DURATION, **option)
    def cli(t: Any) -> None:
        click.echo(f"{type(t).__name__}:{t}")

    return cli


@check("existing groups, options and help still work")
def _existing(click: Any) -> None:
    @click.group()
    def cli() -> None:
        """Tool."""

    @cli.command()
    @click.option("--count", type=click.INT, default=2)
    def repeat(count: int) -> None:
        """Say it."""
        click.echo("hi " * count)

    assert output(click, cli, "repeat").strip() == "hi hi"
    assert "repeat  Say it." in output(click, cli, "--help")
    missing = invoke(click, cli, "nope")
    assert missing.exit_code == 2 and "No such command 'nope'" in missing.output, missing.output


@check("aliases: add_command registers them")
def _add_command(click: Any) -> None:
    @click.command()
    def status() -> None:
        click.echo("ok")

    cli = click.Group("cli")
    cli.add_command(status, aliases=["st"])
    assert output(click, cli, "st") == "ok\n" and output(click, cli, "status") == "ok\n"


@check("aliases: the command decorator registers them")
def _decorator(click: Any) -> None:
    cli = group_with_remove(click)
    for name in ("remove", "rm", "del"):
        assert "removed as" in output(click, cli, name), name


@check("aliases: the group decorator registers them")
def _nested(click: Any) -> None:
    @click.group()
    def cli() -> None:
        pass

    @cli.group("remote", aliases=["rem"])
    def remote() -> None:
        pass

    @remote.command()
    def show() -> None:
        click.echo("shown")

    assert output(click, cli, "rem", "show") == "shown\n"


@check("aliases: ctx.info_name is the command's name")
def _info_name(click: Any) -> None:
    assert output(click, group_with_remove(click), "rm") == "removed as remove\n"


@check("aliases: each command is listed once")
def _listed(click: Any) -> None:
    cli = group_with_remove(click)
    names = cli.list_commands(click.Context(cli))
    assert sorted(names) == ["add", "remove"], names


@check("aliases: --help shows them after the name")
def _help(click: Any) -> None:
    text = output(click, group_with_remove(click), "--help")
    rows = [line.strip() for line in text.split("Commands:", 1)[1].splitlines() if line.strip()]
    assert len(rows) == 2, rows
    assert rows[1].startswith("remove (rm, del)") and rows[1].endswith("Remove it."), rows


@check("aliases: a taken name or alias raises ValueError")
def _taken(click: Any) -> None:
    for name, aliases, taken in (
        ("other", ["rm"], "rm"),
        ("other", ["add"], "add"),
        ("rm", None, "rm"),
    ):
        cli = group_with_remove(click)
        try:
            cli.add_command(click.Command(name, callback=lambda: None), aliases=aliases)
        except ValueError as exc:
            assert taken in str(exc), f"{name} {aliases}: {exc}"
        else:
            raise AssertionError(f"{name} {aliases}: no ValueError")


@check("aliases: token_normalize_func applies to them")
def _normalized(click: Any) -> None:
    cli = group_with_remove(click, context_settings={"token_normalize_func": str.lower})
    assert output(click, cli, "RM") == "removed as remove\n"


@check("duration: the units are turned into seconds")
def _parses(click: Any) -> None:
    for text, seconds in (
        ("90", 90),
        ("0", 0),
        ("15s", 15),
        ("2m", 120),
        ("1h30m", 5400),
        ("1d2h", 93600),
        ("1d2h3m4s", 93784),
    ):
        got = output(click, duration_command(click), f"--t={text}")
        assert got == f"int:{seconds}\n", f"{text}: {got!r}"


@check("duration: anything else is refused")
def _refuses(click: Any) -> None:
    for text in ("", "-5", "5x", "h", "1m1h", "1h1h", "1.5h", "2h30", "abc"):
        result = invoke(click, duration_command(click), f"--t={text}")
        assert result.exit_code == 2, f"{text!r}: exit {result.exit_code}: {result.output!r}"
        message = f"'{text}' is not a valid duration."
        assert message in result.output, f"{text!r}: {result.output!r}"


@check("duration: an int default stays")
def _default(click: Any) -> None:
    assert output(click, duration_command(click, default=30)) == "int:30\n"


@check("duration: help shows DURATION")
def _metavar(click: Any) -> None:
    text = output(click, duration_command(click), "--help")
    assert "--t DURATION" in text, text


@check("duration: the class and the instance are exported")
def _exported(click: Any) -> None:
    assert isinstance(click.DURATION, click.DurationParamType)
    assert click.DURATION.name == "duration", click.DURATION.name
    assert click.DURATION.convert("1m", None, None) == 60


def child(project: str) -> None:
    sys.path.insert(0, project)
    results: dict[str, str | None] = {}
    try:
        import click

        where = Path(click.__file__ or "").resolve()
        assert where.is_relative_to(Path(project).resolve()), f"imported {where}"
    except BaseException as exc:
        results = {name: f"{type(exc).__name__}: {exc}" for name, _ in CHECKS}
    else:
        for name, function in CHECKS:
            try:
                function(click)
                results[name] = None
            except BaseException as exc:
                why = f"{type(exc).__name__}: {exc}"
                results[name] = " / ".join(why.splitlines())[:300]
    print()
    print(json.dumps(results))


if __name__ == "__main__":
    child(sys.argv[1])
