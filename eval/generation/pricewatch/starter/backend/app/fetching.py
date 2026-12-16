"""Getting a page. A fetcher is any callable `(url) -> html text`.

Production uses `http_fetcher`; tests pass their own to `create_app(fetcher=...)`, so no
code outside this module touches the network. A fetcher raises `FetchError` on failure.
"""

import urllib.error
import urllib.request
from collections.abc import Callable

Fetcher = Callable[[str], str]


class FetchError(Exception):
    pass


def http_fetcher(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "pricewatch/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FetchError(str(exc)) from exc
