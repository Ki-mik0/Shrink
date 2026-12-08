"""A call graph over the Python files of one input: ``--expand``.

``--query`` and ``--keep`` pick functions to keep whole. A task rarely stops at
them: changing a function needs the code it calls and the code that calls it,
and a model that only sees those as ``...`` has to guess them. So the picked
functions are widened along calls.

The nodes are the functions and methods :func:`~shrink.compressors.python_code.functions`
lists. A call becomes an edge only when the source says which definition it is:

* ``f()``: ``f`` defined in the same file, or imported from a file of the input;
* ``self.m()`` / ``cls.m()``: a method of the enclosing class;
* ``module.f()``, ``Class.m()``: through an import or a class of the same file;
* ``Class()``: that class's ``__init__``.

Anything else (``obj.method()`` on a value of unknown type, parameters and local
variables that shadow a name, modules outside the input) is left unlinked: a
missing edge costs a skeleton, a wrong one spends tokens on unrelated code.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import PurePosixPath

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)

#: ``(file index, qualified name)``
Node = tuple[int, str]


@dataclass(frozen=True)
class Neighbour:
    """A function reached from a picked one."""

    node: Node
    via: Node  # the function one step closer to the picked ones
    calls_via: bool  # True: ``node`` calls ``via``; False: ``via`` calls ``node``


@dataclass
class _Module:
    parts: tuple[str, ...]  # "backend/app/db.py" -> ("backend", "app", "db")
    package: tuple[str, ...]  # the package relative imports start from
    tree: ast.Module
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    #: local name -> (module parts, attribute or None for the module itself)
    imports: dict[str, tuple[tuple[str, ...], str | None]] = field(default_factory=dict)


class CallGraph:
    def __init__(self, files: Iterable[tuple[int, str | None, str]]) -> None:
        """``files``: ``(index, path or None, source)``; unparseable ones are skipped."""
        self._modules: dict[int, _Module] = {}
        for index, path, text in files:
            try:
                tree = ast.parse(text.removeprefix("﻿"))
                self._modules[index] = _module(path, tree)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue  # a file the graph cannot read just has no edges
        self.callees: dict[Node, set[Node]] = {}
        self.callers: dict[Node, set[Node]] = {}
        for index, module in self._modules.items():
            for name, func in module.functions.items():
                for target in self._targets(index, name, func):
                    if target != (index, name):
                        self.callees.setdefault((index, name), set()).add(target)
                        self.callers.setdefault(target, set()).add((index, name))

    def named(self, names: Iterable[str]) -> set[Node]:
        """Every function with one of these (qualified) names, in any file."""
        wanted = set(names)
        return {
            (index, name)
            for index, module in self._modules.items()
            for name in module.functions
            if name in wanted
        }

    def neighbours(self, seeds: Iterable[Node], depth: int) -> list[Neighbour]:
        """Functions within ``depth`` calls of ``seeds``, either direction, nearest first."""
        frontier = sorted(set(seeds))
        seen = set(frontier)
        found: list[Neighbour] = []
        for _ in range(depth):
            reached: list[Node] = []
            for via in frontier:
                for edges, calls_via in ((self.callees, False), (self.callers, True)):
                    for node in sorted(edges.get(via, ())):
                        if node not in seen:
                            seen.add(node)
                            reached.append(node)
                            found.append(Neighbour(node, via, calls_via))
            frontier = reached
        return found

    # ---------------------------------------------------------------- resolution

    def _targets(
        self, index: int, name: str, func: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> Iterator[Node]:
        module = self._modules[index]
        owner = name.rpartition(".")[0]  # the enclosing class of a method
        local = _local_names(func)
        imports = {**module.imports, **_imports(func, module.package)}
        for node in ast.walk(func):
            if not isinstance(node, ast.Call):
                continue
            chain = _dotted(node.func)
            if not chain:
                continue
            head, rest = chain[0], chain[1:]
            target: Node | None = None
            if head in ("self", "cls") and owner:
                if len(rest) == 1:
                    target = self._function(index, f"{owner}.{rest[0]}")
            elif head in local:
                continue  # a parameter or variable: whatever it holds is unknown
            elif head in imports:
                parts, attribute = imports[head]
                tail = rest if attribute is None else [attribute, *rest]
                target = self._lookup(parts, tail)
            else:
                target = self._in_module(index, chain)
            if target is not None:
                yield target

    def _function(self, index: int, name: str) -> Node | None:
        return (index, name) if name in self._modules[index].functions else None

    def _in_module(self, index: int, chain: list[str]) -> Node | None:
        name = ".".join(chain)
        if name in self._modules[index].classes:
            return self._function(index, f"{name}.__init__")
        return self._function(index, name)

    def _lookup(self, parts: tuple[str, ...], chain: list[str]) -> Node | None:
        """``chain`` seen from module ``parts``; leading items may name submodules."""
        for split in range(len(chain), -1, -1):
            index = self._find(parts + tuple(chain[:split]))
            if index is None:
                continue
            target = self._in_module(index, chain[split:]) if chain[split:] else None
            if target is not None:
                return target
        return None

    def _find(self, parts: tuple[str, ...]) -> int | None:
        """The one input file module ``parts`` can mean, or None."""
        if not parts:
            return None
        exact = [i for i, m in self._modules.items() if m.parts == parts]
        if len(exact) == 1:
            return exact[0]
        if parts[0] in sys.stdlib_module_names:
            return None  # ``import logging`` is not some ``pkg/logging.py``
        matches = [i for i, m in self._modules.items() if m.parts[-len(parts) :] == parts]
        return matches[0] if len(matches) == 1 else None


def _module(path: str | None, tree: ast.Module) -> _Module:
    pure = PurePosixPath((path or "").replace("\\", "/"))
    named = pure.with_suffix("") if pure.name else pure  # plain stdin has no path
    parts = tuple(part for part in named.parts if part not in (".", "/"))
    package = parts[:-1]
    if parts and parts[-1] == "__init__":
        parts = package
    module = _Module(parts, package, tree)
    _collect(tree, "", module)
    module.imports = _imports(tree, package)
    return module


def _collect(node: ast.AST, prefix: str, module: _Module) -> None:
    """Outermost functions and methods, named as ``functions()`` names them."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _FUNCTIONS):
            module.functions[prefix + child.name] = child
        elif isinstance(child, ast.ClassDef):
            module.classes.add(prefix + child.name)
            _collect(child, f"{prefix}{child.name}.", module)
        else:
            _collect(child, prefix, module)


def _imports(
    scope: ast.AST, package: tuple[str, ...]
) -> dict[str, tuple[tuple[str, ...], str | None]]:
    """Names bound by the imports of a module (outside functions) or of one function."""
    found: dict[str, tuple[tuple[str, ...], str | None]] = {}
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop(0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = tuple(alias.name.split("."))
                if alias.asname:
                    found[alias.asname] = (parts, None)
                else:
                    found[parts[0]] = (parts[:1], None)
        elif isinstance(node, ast.ImportFrom):
            base = tuple(node.module.split(".")) if node.module else ()
            if node.level:
                keep = len(package) - (node.level - 1)
                if keep < 0:
                    continue
                base = package[:keep] + base
            for alias in node.names:
                if alias.name != "*":
                    found[alias.asname or alias.name] = (base, alias.name)
        elif not isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    return found


def _local_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters and assigned variables anywhere in ``func``."""
    names: set[str] = set()
    for node in ast.walk(func):
        if isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
    return names


def _dotted(node: ast.expr) -> list[str]:
    """``a.b.c`` as ``["a", "b", "c"]``; empty for anything else (``f()()``, ``x[0].y``)."""
    chain: list[str] = []
    while isinstance(node, ast.Attribute):
        chain.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return []
    chain.append(node.id)
    return chain[::-1]
