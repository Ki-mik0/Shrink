"""Compress the parts of an agent request that may change, and measure the saving.

Agents send the whole conversation again on every turn, so the same tool
output is seen many times. Results are cached by content: repeated text costs
nothing, and, because the compressors are deterministic, earlier turns come out
byte-identical every time, which keeps the provider's prompt cache working.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from shrink.compressors.base import Compressor
from shrink.document import Document
from shrink.integrations.adapters import api_of, rewrite_request

CACHE_SIZE = 4096
TRANSLATED_NOTE = "[machine-translated into English; the wording may be inaccurate]"


@dataclass(frozen=True)
class Saving:
    api: str
    blocks: int  # strings that changed
    tokens_before: int
    tokens_after: int


class RequestShrinker:
    def __init__(
        self,
        *,
        level: int = 1,
        translate: Compressor | None = None,
        count: Callable[[str], int] | None = None,
    ) -> None:
        self._level = level
        self._translate = translate
        self._count = count or (lambda text: (len(text) + 3) // 4)
        self._cache: OrderedDict[str, tuple[str, int, int]] = OrderedDict()
        self._lock = threading.Lock()  # guards the cache
        self._translating = threading.Lock()  # one translation at a time

    def process(
        self, path: str, body: bytes, content_encoding: str = ""
    ) -> tuple[bytes, Saving | None]:
        """The body to forward (the original bytes when nothing changed) and the saving."""
        api = api_of(path)
        if api is None or not body or content_encoding.strip().lower() not in ("", "identity"):
            return body, None
        try:
            return self._process(api, body)
        except Exception:  # fail-open, whatever the body: the request must go through
            return body, None

    def _process(self, api: str, body: bytes) -> tuple[bytes, Saving | None]:
        data = json.loads(body)
        if not isinstance(data, dict):
            return body, None
        totals = [0, 0, 0]  # blocks, before, after

        def rewrite(text: str, kind: str, tool: str | None) -> str:
            new, before, after = self._rewrite(text, kind)
            if new != text:
                totals[0] += 1
                totals[1] += before
                totals[2] += after
            return new

        if not rewrite_request(api, data, rewrite):
            return body, None
        return _encode(data), Saving(api, totals[0], totals[1], totals[2])

    def _rewrite(self, text: str, kind: str) -> tuple[str, int, int]:
        key = hashlib.sha1(f"{kind}\0{text}".encode("utf-8", "surrogatepass")).hexdigest()
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return hit
        # compressed outside the lock: parallel requests do not wait for each other
        new = self._compress(text, kind)
        result = (new, self._count(text), self._count(new)) if new != text else (text, 0, 0)
        with self._lock:
            result = self._cache.setdefault(key, result)  # the first answer stays
            if len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        return result

    def _translated(self, translator: Compressor, text: str) -> str:
        with self._translating:
            new = translator.compress(Document(text), self._level).text
        if new == text:
            return text
        new = f"{new.rstrip()}\n{TRANSLATED_NOTE}"  # the model must know
        return new if self._count(new) < self._count(text) else text

    def _compress(self, text: str, kind: str) -> str:
        try:
            if kind == "tool":
                return _compress_tool_output(text, self._level)
            if kind == "user" and self._translate is not None:
                return self._translated(self._translate, text)
        except Exception:  # fail-open: the agent gets the original text
            return text
        return text


def _encode(data: dict[str, Any]) -> bytes:
    try:
        return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate (output cut inside an emoji): escape it
        return json.dumps(data, separators=(",", ":")).encode("ascii")


_HUNK = re.compile(r"(?m)^@@+(?: -\d+(?:,\d+)?)+ \+\d+(?:,\d+)? @@")


def _compress_tool_output(text: str, level: int) -> str:
    from shrink.compressors.json_mode import compress_json, looks_like_json
    from shrink.compressors.log import compress_log
    from shrink.compressors.text import looks_like_diff

    # A merged line would break a hunk, and `git apply`. The diff may follow a header
    # (`git format-patch`, `diff -ru`, a line a script printed first).
    if looks_like_diff(text) or _HUNK.search(text):
        return text
    new = compress_json(text, level) if looks_like_json(text) else compress_log(text, level)
    return new if len(new) < len(text) else text


def describe(saving: Saving) -> dict[str, Any]:
    return {
        "api": saving.api,
        "blocks": saving.blocks,
        "tokens_before": saving.tokens_before,
        "tokens_after": saving.tokens_after,
    }
