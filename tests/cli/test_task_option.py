"""--task: functions the task names stay whole at level 3."""

from __future__ import annotations

from click.testing import CliRunner

from shrink.cli import cli, task_names

CODE = (
    "def parse_price(text):\n"
    '    """Parse."""\n'
    '    return int(text.replace(",", ""))\n'
    "\n"
    "class Store:\n"
    "    def open(self):\n"
    "        return 1\n"
    "\n"
    "def other(x):\n"
    "    return x * 2\n"
)


def run(*args: str) -> str:
    result = CliRunner().invoke(cli, ["-l", "3", *args], input=CODE)
    assert result.exit_code == 0, result.output
    return result.stdout


def test_named_functions_keep_their_bodies() -> None:
    out = run("--task", "Reuse parse_price and Store.open in the new store.")
    assert 'return int(text.replace(",", ""))' in out
    assert "return 1" in out
    assert "return x * 2" not in out


def test_without_task_everything_is_a_skeleton() -> None:
    out = run()
    assert "return int" not in out and "return 1" not in out


def test_task_words_that_name_nothing_are_not_reported() -> None:
    result = CliRunner().invoke(cli, ["-l", "3", "--task", "add a nonexistent thing"], input=CODE)
    assert result.exit_code == 0
    assert "--keep" not in result.stderr


def test_task_and_keep_together() -> None:
    out = run("--task", "use parse_price", "--keep", "other")
    assert "return int" in out and "return x * 2" in out


def test_task_names_include_dotted_parts() -> None:
    names = task_names("call app.state.fetcher and Store.open()")
    assert {"app.state.fetcher", "fetcher", "state.fetcher", "Store.open", "open"} <= names
    assert task_names(None) == frozenset()


def test_level_3_warns_when_the_answer_is_unprotected() -> None:
    result = CliRunner().invoke(cli, ["-l", "3"], input=CODE)
    assert "shrink apply --context" in result.stderr


def test_no_warning_with_patch_or_below_level_3() -> None:
    for args in (["-l", "3", "--patch"], ["-l", "2"], ["-l", "3", "--stats", "--patch"]):
        result = CliRunner().invoke(cli, args, input=CODE)
        assert "shrink apply --context" not in result.stderr, args


def test_warning_also_with_stats() -> None:
    result = CliRunner().invoke(cli, ["-l", "3", "--stats"], input=CODE)
    assert "shrink apply --context" in result.stderr


def test_no_warning_for_prose() -> None:
    result = CliRunner().invoke(cli, ["-l", "3"], input="Some notes.\n\n\nMore notes.\n")
    assert "shrink apply --context" not in result.stderr
