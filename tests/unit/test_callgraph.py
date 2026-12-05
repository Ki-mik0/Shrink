from __future__ import annotations

import pytest
from click.testing import CliRunner

from shrink.cli import cli
from shrink.compressors.auto import AutoCompressor
from shrink.document import Document
from shrink.retrieval.callgraph import CallGraph
from shrink.retrieval.planner import Planner

DB = """\
def connect(path):
    return open_raw(path)


def open_raw(path):
    return path


class Store:
    def __init__(self, path):
        self.conn = connect(path)

    def save(self, item):
        return self.check(item)

    def check(self, item):
        return item

    @classmethod
    def make(cls):
        return cls.check(None, 1)
"""

MAIN = """\
from app import db
from app.db import Store, connect as dial
import app.db as storage


def start():
    Store("x")
    return dial("y")


def other():
    db.open_raw("a")
    storage.Store.check(None, 2)
"""


def graph(*files: tuple[str | None, str]) -> CallGraph:
    return CallGraph([(i, path, text) for i, (path, text) in enumerate(files)])


def project() -> CallGraph:
    return graph(("backend/app/db.py", DB), ("backend/app/main.py", MAIN))


@pytest.mark.parametrize(
    ("caller", "callees"),
    [
        ((0, "connect"), {(0, "open_raw")}),
        ((0, "Store.__init__"), {(0, "connect")}),
        ((0, "Store.save"), {(0, "Store.check")}),
        ((0, "Store.make"), {(0, "Store.check")}),
        ((1, "start"), {(0, "Store.__init__"), (0, "connect")}),
        ((1, "other"), {(0, "open_raw"), (0, "Store.check")}),
    ],
)
def test_calls_are_resolved(caller: tuple[int, str], callees: set[tuple[int, str]]) -> None:
    assert project().callees[caller] == callees


@pytest.mark.parametrize(
    "source",
    [
        "def f(conn):\n    conn.save(1)\n",  # a value of unknown type
        "def f(save):\n    save(1)\n",  # a parameter shadows the name
        "def f():\n    save = None\n    save(1)\n",  # so does a variable
        "def f():\n    save(1)\n",  # never imported
        "from other import save\n\ndef f():\n    save(1)\n",  # outside the input
        "def f():\n    g()()\n    x[0].save()\n",
        "def f():\n    self.save()\n",  # no enclosing class
    ],
)
def test_unclear_calls_make_no_edge(source: str) -> None:
    found = graph(("a.py", "def save(x):\n    pass\n"), ("b.py", source))
    assert (1, "f") not in found.callees


def test_a_module_name_matching_two_files_is_ambiguous() -> None:
    source = "from util import f\n\ndef g():\n    f()\n"
    one = "def f():\n    pass\n"
    assert graph(("a/util.py", one), ("main.py", source)).callees == {(1, "g"): {(0, "f")}}
    assert graph(("a/util.py", one), ("b/util.py", one), ("main.py", source)).callees == {}


def test_standard_library_names_do_not_match_a_nested_file() -> None:
    found = graph(
        ("pkg/logging.py", "def info(x):\n    pass\n"),
        ("main.py", "import logging\n\ndef g():\n    logging.info(1)\n"),
    )
    assert found.callees == {}


def test_relative_imports_and_packages() -> None:
    found = graph(
        ("pkg/__init__.py", "def boot():\n    pass\n"),
        (
            "pkg/sub/a.py",
            "from .. import boot\nfrom .b import g\n\ndef f():\n    boot()\n    g()\n",
        ),
        ("pkg\\sub\\b.py", "def g():\n    pass\n"),
        ("c.py", "from ...... import x\n\ndef h():\n    x()\n"),
    )
    assert found.callees == {(1, "f"): {(0, "boot"), (2, "g")}}


def test_import_inside_a_function() -> None:
    found = graph(
        ("a.py", "def g():\n    pass\n"),
        ("b.py", "def f():\n    if True:\n        from a import g\n    g()\n"),
    )
    assert found.callees == {(1, "f"): {(0, "g")}}


def test_unparseable_files_are_skipped() -> None:
    assert graph(("bad.py", "def (:\n"), ("ok.py", "﻿def f():\n    f()\n")).callees == {}


CHAIN = "def a():\n    b()\n\ndef b():\n    c()\n\ndef c():\n    a()\n\ndef d():\n    pass\n"


@pytest.mark.parametrize(
    ("seed", "depth", "names"),
    [("a", 0, []), ("a", 1, ["b", "c"]), ("a", 5, ["b", "c"]), ("d", 2, [])],
)
def test_neighbours_follow_calls_both_ways(seed: str, depth: int, names: list[str]) -> None:
    found = graph(("x.py", CHAIN))
    assert [n.node[1] for n in found.neighbours(found.named([seed]), depth)] == names


LINE = "def a():\n    b()\n\ndef b():\n    c()\n\ndef c():\n    return 'deep'\n"


@pytest.mark.parametrize(("depth", "kept"), [(1, {"b"}), (2, {"b", "c"})])
def test_depth_limits_the_walk(depth: int, kept: set[str]) -> None:
    found = graph(("x.py", LINE))
    assert {n.node[1] for n in found.neighbours(found.named(["a"]), depth)} == kept


# ------------------------------------------------------------------ planner

SERVICE = """\
def login(user):
    return verify(user)


def verify(user):
    return user.secret == lookup_secret(user)


def lookup_secret(user):
    return "stored-value"


def unrelated():
    return render_template_everywhere()
"""


def auto(doc: Document, level: int) -> Document:
    return AutoCompressor().compress(doc, level)


def test_query_expands_to_neighbours() -> None:
    said: list[str] = []
    planner = Planner(query="login", expand=1, report=said.append)
    plan = planner.plan([Document(SERVICE, path="s.py")], 3, auto)[0]
    assert plan.doc.keep == frozenset({"login", "verify"})
    assert plan.expanded == frozenset({"verify"})
    assert said[-1] == "expand: +1 function(s): s.py:verify (called by s.py:login)"


def test_named_functions_expand_without_a_query() -> None:
    said: list[str] = []
    planner = Planner(names=frozenset({"verify"}), expand=1, report=said.append)
    plan = planner.plan([Document(SERVICE, path="s.py")], 3, auto)[0]
    assert plan.expanded == frozenset({"login", "lookup_secret"})
    assert "s.py:login (calls s.py:verify)" in said[0]


def test_expansion_reaches_other_files_and_skips_other_modes() -> None:
    docs = [
        Document("def helper():\n    return 1\n", path="h.py"),
        Document("from h import helper\n\ndef main():\n    helper()\n", path="m.py"),
        Document("main() is described here.\n", path="notes.md"),
    ]
    plans = Planner(names=frozenset({"main"}), expand=1).plan(docs, 3, auto)
    assert [p.expanded for p in plans] == [frozenset({"helper"}), frozenset(), frozenset()]


def test_expand_zero_changes_nothing() -> None:
    plan = Planner(query="login", expand=0).plan([Document(SERVICE, path="s.py")], 3, auto)[0]
    assert plan.doc.keep == frozenset({"login"})
    assert plan.expanded == frozenset()


def test_names_that_match_nothing_expand_nothing() -> None:
    said: list[str] = []
    planner = Planner(names=frozenset({"missing"}), expand=1, report=said.append)
    assert planner.plan([Document(SERVICE, path="s.py")], 3, auto)[0].expanded == frozenset()
    assert said == []


def test_budget_drops_expanded_functions_before_matched_ones() -> None:
    doc = Document(SERVICE, path="s.py")
    full = Planner(query="login", expand=1).plan([doc], 3, auto)[0].output
    assert full is not None
    planner = Planner(query="login", expand=1, budget=len(full.text) - 1, count=len)
    plan = planner.plan([doc], 3, auto)[0]
    assert plan.doc.keep == frozenset({"login"})
    assert plan.expanded == frozenset()


# ------------------------------------------------------------------ CLI

PACKED = f"s.py\n---\n{SERVICE}\n---\n"


@pytest.mark.parametrize("option", ["--keep", "--query"])
def test_cli_expands_by_one_call_by_default(runner: CliRunner, option: str) -> None:
    result = runner.invoke(cli, ["-l", "3", option, "login", "--stats"], input=PACKED)
    assert result.exit_code == 0
    assert "user.secret" in result.stdout
    assert "stored-value" not in result.stdout
    assert "shrink: expand: +1" in result.stderr


def test_cli_expand_depth(runner: CliRunner) -> None:
    deeper = runner.invoke(cli, ["-l", "3", "--keep", "login", "--expand", "2"], input=PACKED)
    assert "stored-value" in deeper.stdout
    off = runner.invoke(cli, ["-l", "3", "--keep", "login", "--expand", "0"], input=PACKED)
    assert "user.secret" not in off.stdout


def test_cli_expand_needs_something_to_start_from(runner: CliRunner) -> None:
    result = runner.invoke(cli, ["--expand", "1"], input="x")
    assert result.exit_code == 2


# ------------------------------------------------------------------ rationale comments


@pytest.mark.parametrize(
    ("comment", "kept"),
    [
        ("# NOTE: order matters", True),
        ("# WHY the lock", True),
        ("#TODO: retry", True),
        ("# XXX", True),
        ("# note that this is prose", False),
        ("# NOTES from the meeting", False),
        ("# adds one", False),
    ],
)
def test_level_1_keeps_rationale_comments(comment: str, kept: bool) -> None:
    out = auto(Document(f"{comment}\nx = 1\n", path="a.py"), 1).text
    assert (comment in out) is kept
