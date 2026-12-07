"""Find the text an agent's API request lets shrink change, and nothing else.

Only two kinds of strings are rewritten, always in place, so the request keeps
its exact structure (block lists stay lists, ``cache_control``, thinking
blocks, ``system`` and tool definitions are never touched):

* ``tool``: what a tool returned (command output, search results);
* ``user``: what the user typed (only translated, with ``--translate``).

Results of tools that read or edit files are left alone: the agent edits a
file by quoting what it saw, and a shortened copy would make that fail. The
same holds for shell commands that print files (``cat``, ``sed -n``), which is
how some agents read them (:func:`reads_files`).

Supported request bodies: Anthropic Messages (``/v1/messages``, also
``count_tokens``), OpenAI Responses (``/responses``) and Chat Completions
(``/chat/completions``). Anything else is forwarded untouched.
"""

from __future__ import annotations

import json
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: rewrite(text, kind, tool_name) -> new text (the same object when unchanged)
Rewrite = Callable[[str, str, str | None], str]

READ_LIKE = re.compile(r"read|view|open|cat\b|edit|write|notebook|str_replace|patch", re.I)
#: Programs whose output is the content of a file.
_READERS = frozenset(
    {"cat", "head", "tail", "nl", "less", "more", "bat", "type", "get-content", "gc", "apply_patch"}
)
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "cmd", "powershell", "pwsh"})
_RUN_FLAGS = frozenset({"-c", "-lc", "-ic", "/c", "-command"})
_ASSIGNMENT = re.compile(r"\w+=")


@dataclass(frozen=True)
class _Call:
    """What a tool result answers: the tool's name and, for a shell, its command."""

    name: str
    command: str | list[str] | None = None


def _call(name: object, arguments: object) -> _Call:
    """``arguments``: the tool input, as an object or as the JSON text of one."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            arguments = None
    command = None
    if isinstance(arguments, dict):
        command = arguments.get("command") or arguments.get("cmd")
    if isinstance(command, list):
        command = [str(part) for part in command]
    elif not isinstance(command, str):
        command = None
    return _Call(str(name), command)


def reads_files(command: str | list[str]) -> bool:
    """Does a shell command print file contents? When in doubt, yes: leaving a
    result alone only costs some saving."""
    try:
        if isinstance(command, list):
            return _runs_reader(command)
        return any(_runs_reader(part) for line in command.splitlines() for part in _commands(line))
    except (ValueError, RecursionError):  # unbalanced quotes and the like
        return True


def _commands(line: str) -> list[list[str]]:
    """The commands of a shell line that are not fed by a pipe (``pytest | tail``
    only shortens pytest's output; ``cat a | head`` still prints a file)."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    found: list[list[str]] = [[]]
    piped = False
    for token in lexer:
        if token and set(token) <= set("();<>|&"):
            piped = token in ("|", "|&")
            found.append([])
        elif not piped:
            found[-1].append(token)
    return found


def _runs_reader(words: list[str]) -> bool:
    while words and _ASSIGNMENT.match(words[0]):
        words = words[1:]
    if not words:
        return False
    program = words[0].replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe")
    arguments = words[1:]
    if program in _SHELLS:
        for i, word in enumerate(arguments[:-1]):
            if word.lower() in _RUN_FLAGS:
                return reads_files(arguments[i + 1])
        return False
    if program == "sed":
        return "-n" in arguments
    if program == "awk":
        return any("NR" in word for word in arguments)
    return program in _READERS


def api_of(path: str) -> str | None:
    route = path.split("?", 1)[0].rstrip("/")
    if route.endswith(("/v1/messages", "/v1/messages/count_tokens")):
        return "anthropic"
    if route.endswith("/responses"):
        return "openai-responses"
    if route.endswith("/chat/completions"):
        return "openai-chat"
    return None


def rewrite_request(api: str, body: dict[str, Any], rewrite: Rewrite) -> bool:
    """Rewrite ``body`` in place; True if anything changed."""
    walkers = {
        "anthropic": _anthropic,
        "openai-responses": _openai_responses,
        "openai-chat": _openai_chat,
    }
    return walkers[api](body, rewrite)


def _skipped(call: _Call | None) -> bool:
    if call is None:
        return False
    if READ_LIKE.search(call.name) is not None:
        return True
    return call.command is not None and reads_files(call.command)


def _set(holder: dict[str, Any], key: str, kind: str, tool: _Call | None, rewrite: Rewrite) -> bool:
    value = holder.get(key)
    if not isinstance(value, str) or (kind == "tool" and _skipped(tool)):
        return False
    new = rewrite(value, kind, None if tool is None else tool.name)
    if new == value:
        return False
    holder[key] = new
    return True


def _text_blocks(
    holder: dict[str, Any],
    key: str,
    kind: str,
    tool: _Call | None,
    rewrite: Rewrite,
    *,
    types: set[str],
) -> bool:
    """``holder[key]`` is a string or a list of ``{"type": ..., "text": ...}`` blocks."""
    value = holder.get(key)
    if isinstance(value, str):
        return _set(holder, key, kind, tool, rewrite)
    changed = False
    if isinstance(value, list):
        for block in value:
            if isinstance(block, dict) and block.get("type") in types:
                changed |= _set(block, "text", kind, tool, rewrite)
    return changed


# ------------------------------------------------------------------ Anthropic


def _anthropic(body: dict[str, Any], rewrite: Rewrite) -> bool:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    tools: dict[str, _Call] = {}
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for block in message.get("content") or []:
                if isinstance(block, dict) and block.get("type") in ("tool_use", "server_tool_use"):
                    tools[str(block.get("id"))] = _call(block.get("name"), block.get("input"))
    changed = False
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            changed |= _set(message, "content", "user", None, rewrite)
            continue
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                changed |= _set(block, "text", "user", None, rewrite)
            elif block.get("type") == "tool_result":
                tool = tools.get(str(block.get("tool_use_id")))
                changed |= _text_blocks(block, "content", "tool", tool, rewrite, types={"text"})
    return changed


# ------------------------------------------------------------------ OpenAI


def _openai_responses(body: dict[str, Any], rewrite: Rewrite) -> bool:
    items = body.get("input")
    if isinstance(items, str):
        return _set(body, "input", "user", None, rewrite)
    if not isinstance(items, list):
        return False
    tools = {
        str(item.get("call_id")): _call(
            item.get("name") or item.get("type"), item.get("arguments") or item.get("action")
        )
        for item in items
        if isinstance(item, dict) and str(item.get("type", "")).endswith("_call")
    }
    changed = False
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type", "message"))
        if kind == "message" and item.get("role") == "user":
            changed |= _text_blocks(item, "content", "user", None, rewrite, types={"input_text"})
        elif kind.endswith("_call_output"):
            tool = tools.get(str(item.get("call_id")))
            changed |= _set(item, "output", "tool", tool, rewrite)
    return changed


def _openai_chat(body: dict[str, Any], rewrite: Rewrite) -> bool:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return False
    tools: dict[str, _Call] = {}
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if isinstance(call, dict):
                    function = call.get("function") or {}
                    tools[str(call.get("id"))] = _call(
                        function.get("name"), function.get("arguments")
                    )
    changed = False
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "user":
            changed |= _text_blocks(message, "content", "user", None, rewrite, types={"text"})
        elif role == "tool":
            tool = tools.get(str(message.get("tool_call_id")))
            changed |= _text_blocks(message, "content", "tool", tool, rewrite, types={"text"})
    return changed
