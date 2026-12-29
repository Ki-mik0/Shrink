"""Diagnostics on stderr. stdout is reserved for data."""

from __future__ import annotations

import sys

PROG = "shrink"
# C0 and C1 control characters but tab and newline: a terminal would obey them
_CONTROLS = {
    code: f"\\x{code:02x}" for code in (*range(32), *range(127, 160)) if chr(code) not in "\t\n"
}


def visible(text: str) -> str:
    """Text from a file or a model as it can safely be shown on a terminal."""
    return text.translate(_CONTROLS)


def _emit(kind: str, message: str) -> None:
    stream = sys.stderr
    if stream is None:  # pragma: no cover - pythonw / detached process
        return
    stream.write(f"{PROG}: {kind}{visible(message)}\n")
    stream.flush()


def warn(message: str) -> None:
    _emit("warning: ", message)


def error(message: str) -> None:
    _emit("error: ", message)


def info(message: str) -> None:
    _emit("", message)
