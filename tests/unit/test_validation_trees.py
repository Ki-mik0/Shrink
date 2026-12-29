"""The checks cut a syntax tree in place while comparing; it must come back whole."""

from __future__ import annotations

import ast

import pytest

from shrink.validation import ValidationError, check_same_code, check_same_signatures

CODE = '''"""Module."""


class A:
    """Class."""

    def f(self) -> int:
        """Function."""

        def inner() -> int:
            return 1

        return inner()


def g() -> None:
    ...
'''


@pytest.mark.parametrize("other", [CODE, "x = 1\n"])
def test_the_callers_tree_is_left_as_it_was(other: str) -> None:
    tree = ast.parse(CODE)
    whole = ast.dump(tree)
    for check in (
        lambda: check_same_code(tree, other, ignore_docstrings=True, ignore_stubs=True),
        lambda: check_same_signatures(tree, other),
    ):
        try:
            check()
        except ValidationError:
            assert other != CODE
        assert ast.dump(tree) == whole
