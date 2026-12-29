"""Checks that a Python transformation kept what it promised to keep.

Each check parses the output again (so it is valid Python for this interpreter)
and compares syntax trees, which ignore formatting and comments:

* :func:`check_same_code`: the program is unchanged (optionally ignoring
  docstrings);
* :func:`check_same_signatures`: everything outside function bodies is
  unchanged, so names, parameters, defaults, annotations, decorators, classes,
  imports and module-level code all survived.

A failed check raises :class:`ValidationError`; the pipeline then passes the
file through unchanged (fail-open).
"""

from __future__ import annotations

import ast
import contextlib
from collections.abc import Iterator


class ValidationError(ValueError):
    pass


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPES = (ast.Module, ast.ClassDef, *_FUNCTIONS)


def check_same_code(
    before: ast.Module,
    after_text: str,
    *,
    ignore_docstrings: bool = False,
    ignore_stubs: bool = False,
) -> None:
    """``ignore_stubs``: a body that is only ``...`` counts as empty (where a removed
    docstring had to leave something behind)."""
    after = _parse(after_text)
    if _dump(before, ignore_docstrings, ignore_stubs) != _dump(
        after, ignore_docstrings, ignore_stubs
    ):
        what = "code other than docstrings" if ignore_docstrings else "the code"
        raise ValidationError(f"output changed {what}")


def check_same_signatures(before: ast.Module, after_text: str) -> None:
    after = _parse(after_text)
    with _hollow(before), _hollow(after):
        if _dump(before, True) != _dump(after, True):
            raise ValidationError("output changed something outside function bodies")


def _parse(text: str) -> ast.Module:
    try:
        return ast.parse(text)
    except SyntaxError as exc:
        raise ValidationError(f"output is not valid Python: {exc.msg}") from exc


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


# The trees are cut in place and put back: a copy of a large one costs far more
# than everything else these checks do.


def _dump(tree: ast.Module, ignore_docstrings: bool, ignore_stubs: bool = False) -> str:
    if not (ignore_docstrings or ignore_stubs):
        return ast.dump(tree)
    bodies: list[tuple[ast.AST, list[ast.stmt]]] = []
    try:
        for node in ast.walk(tree):
            if not isinstance(node, _SCOPES):
                continue
            body = node.body
            if ignore_docstrings and body and _is_docstring(body[0]):
                body = body[1:]
            if ignore_stubs and len(body) == 1 and _is_ellipsis(body[0]):
                body = []
            if body is not node.body:
                bodies.append((node, node.body))
                node.body = body
        return ast.dump(tree)
    finally:
        _put_back(bodies)


def _put_back(bodies: list[tuple[ast.AST, list[ast.stmt]]]) -> None:
    for node, body in reversed(bodies):
        node.body = body  # type: ignore[attr-defined]


def _is_ellipsis(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


@contextlib.contextmanager
def _hollow(tree: ast.Module) -> Iterator[None]:
    """Meanwhile every outermost function keeps only its docstring."""
    bodies: list[tuple[ast.AST, list[ast.stmt]]] = []
    try:
        _hollow_children(tree, bodies)
        yield
    finally:
        _put_back(bodies)


def _hollow_children(node: ast.AST, bodies: list[tuple[ast.AST, list[ast.stmt]]]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _FUNCTIONS):
            bodies.append((child, child.body))
            child.body = child.body[:1] if child.body and _is_docstring(child.body[0]) else []
        else:
            _hollow_children(child, bodies)
