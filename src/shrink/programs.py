"""Which program a name would start.

Windows looks for a bare program name in the current folder before ``PATH``, and
shrink is often run inside a project it did not write: a ``git.exe`` or
``pytest.bat`` committed there would run instead of the real one.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

_EXTENSIONS = ".COM;.EXE;.BAT;.CMD"
# cmd.exe runs these by name; a project has no ordinary use for a new one
_PROGRAM_FILES = frozenset({"bat", "cmd", "exe", "com"})
# also run by name, but an ordinary file unless it bears the name of a program
_SCRIPT_FILES = frozenset({"vbs", "vbe", "js", "jse", "wsf", "wsh", "msc"})
_MODULE_FILES = frozenset({"py", "pyw", "pyc", "pyd"})


def find_program(name: str) -> str | None:
    """``shutil.which``, except that on Windows a bare name is looked for in the
    folders of ``PATH`` only. A name with a folder in it is taken as written."""
    if sys.platform != "win32" or os.path.dirname(name) or os.path.splitdrive(name)[0]:
        return shutil.which(name)
    extensions = [e for e in os.environ.get("PATHEXT", _EXTENSIONS).split(os.pathsep) if e]
    named = os.path.splitext(name)[1].lower() in {e.lower() for e in extensions}
    suffixes = [""] if named else extensions
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        folder = Path(entry.strip('"'))
        if not folder.is_absolute():  # "" and "." are the current folder again
            continue
        for suffix in suffixes:
            candidate = folder / (name + suffix.lower())
            if candidate.is_file():
                return str(candidate)
    return None


def command_words(command: str) -> list[str]:
    return [w for w in re.findall(r"[^\s\"'&|<>;()=]+", command)]


def command_programs(command: str) -> frozenset[str]:
    """The names, without extension, of the programs and ``-m`` modules that a
    shell command starts; not its arguments."""
    found: list[str] = []
    for part in re.split(r"&&|\|\||[;|&]", command):
        words = re.findall(r"\"[^\"]*\"|'[^']*'|\S+", part)
        if words:
            found.append(Path(words[0].strip("\"'()")).name.casefold().split(".")[0])
        found.extend(module.split(".")[0].casefold() for module in command_modules(words))
    return frozenset(found)


def command_modules(words: Sequence[str]) -> Iterator[str]:
    for flag, module in itertools.pairwise(words):
        if flag == "-m":
            yield module


# an option naming a folder to report on, not one the command runs from
_PATH_OPTION = re.compile(r"--(cov|cov-report|ignore|deselect|junitxml|outDir|out-dir)[= ]\S+")


def run_folders(root: Path, command: str) -> list[tuple[str, ...]]:
    """The folders under ``root`` that the command may run from, as name parts:
    the root, and every folder the command names (``cd backend && ...``)."""
    base = root.resolve()
    found: dict[tuple[str, ...], None] = {(): None}
    for word in command_words(_PATH_OPTION.sub(" ", command)):
        if word.replace("\\", "/").startswith("//"):
            continue  # a network path is not even looked up
        try:
            path = (base / word).resolve()
            if path.is_dir() and path.is_relative_to(base):
                found[tuple(p.casefold() for p in path.relative_to(base).parts)] = None
        except (OSError, ValueError):
            continue
    return list(found)


def takes_the_place(
    parts: Sequence[str], programs: frozenset[str], modules: frozenset[str] = frozenset()
) -> bool:
    """Whether a new file (its casefolded path inside a folder a command runs
    from) would run instead of a program or module of ``programs``. ``modules``
    are further names that a module there must not take."""
    stem, _, suffix = parts[0].partition(".")  # the name a module has
    kind = suffix.rsplit(".")[-1]
    typed = parts[0].rsplit(".", 1)[0]  # what a shell finds: not "vite" in "vite.config.js"
    if len(parts) == 1:
        if kind in _PROGRAM_FILES:
            return True
        extensions = os.environ.get("PATHEXT", _EXTENSIONS).casefold().split(os.pathsep)
        if typed in programs and (kind in _SCRIPT_FILES or f".{kind}" in extensions):
            return True
        if kind not in _MODULE_FILES:
            return False
    elif len(parts) != 2 or not parts[1].startswith("__init__."):
        return False  # a folder without __init__ does not take a module's place
    return stem in programs or stem in modules
