"""Does the generated Pricewatch app work? Behaviour checks for ``pricewatch/task.md``.

Same method as ``../functional.py`` (a separate process, a guard against network and writes
outside the temporary folder): the starter plus the answer's files are written to a
temporary folder and the backend is driven through FastAPI's ``TestClient`` with a fake
fetcher, so no store is ever contacted. The frontend is checked statically.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

STARTER = Path(__file__).resolve().parent / "starter"
TIMEOUT = 120
REQUIRED_MODULES = ("fastapi", "httpx")

Check = Callable[["Project"], None]
CHECKS: list[tuple[str, Check]] = []


def check(name: str) -> Callable[[Check], Check]:
    def register(function: Check) -> Check:
        CHECKS.append((name, function))
        return function

    return register


def available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in REQUIRED_MODULES)


# ------------------------------------------------------------------ host side


def run_checks(files: dict[str, str]) -> dict[str, str | None] | None:
    """``{check name: None if it passed, else why not}`` for the starter project
    with ``files`` written over it; ``None`` if FastAPI is not installed."""
    if not available():
        return None
    with tempfile.TemporaryDirectory(prefix="shrink-eval-", ignore_cleanup_errors=True) as tmp:
        project = Path(tmp) / "project"
        shutil.copytree(STARTER, project, ignore=shutil.ignore_patterns("__pycache__"))
        for path, text in files.items():
            target = (project / path).resolve()
            if not target.is_relative_to(project.resolve()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "WINDIR")}
        env.update(TEMP=tmp, TMP=tmp, TMPDIR=tmp)
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(project)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIMEOUT,
                env=env,
                cwd=tmp,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {name: f"timed out after {TIMEOUT} s" for name, _ in CHECKS}
    last = done.stdout.strip().rsplit("\n", 1)[-1] if done.stdout.strip() else ""
    try:
        result: dict[str, str | None] = json.loads(last)
    except json.JSONDecodeError:
        why = (done.stderr.strip().splitlines() or ["the checks did not report"])[-1]
        return {name: why for name, _ in CHECKS}
    return result


# ------------------------------------------------------------------ guard (child)


def _guard(root: Path) -> None:
    inside = os.path.normcase(str(root.resolve()))

    def allowed_path(value: Any) -> bool:
        if not isinstance(value, (str, bytes, os.PathLike)):
            return True  # an already open descriptor
        path = os.fsdecode(value)
        if path in (os.devnull, ":memory:"):
            return True
        return os.path.normcase(os.path.abspath(path)).startswith(inside)

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event.startswith(("subprocess.", "os.system", "os.exec", "os.spawn", "os.startfile",
                             "os.posix_spawn", "winreg.", "ctypes.dlopen")):  # fmt: skip
            raise PermissionError(f"blocked: {event}")
        if event == "socket.connect":
            address = args[1]
            host = address[0] if isinstance(address, tuple) else ""
            if host not in ("127.0.0.1", "::1", "localhost"):
                raise PermissionError(f"blocked: network connection to {host!r}")
        elif event == "open":
            path, mode, flags = args
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
                isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)
            )
            if writing and not allowed_path(path):
                raise PermissionError(f"blocked: writing {path!r}")
        elif event in ("os.remove", "os.rename", "os.rmdir", "shutil.rmtree") and not (
            allowed_path(args[0])
        ):
            raise PermissionError(f"blocked: {event} {args[0]!r}")

    sys.addaudithook(hook)


# ------------------------------------------------------------------ the app (child)


class Project:
    """The project under test: builds apps and talks to them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._databases = 0

    def database_path(self) -> str:
        self._databases += 1
        return str(self.root.parent / f"test-{self._databases}.sqlite3")

    def client(self, pages: dict[str, Any] | None = None, db_path: str | None = None) -> Any:
        """An app whose stores answer from ``pages`` (host -> html, or an exception to raise)."""
        from app.main import create_app
        from fastapi.testclient import TestClient

        served = pages or {}

        def fetcher(url: str) -> str:
            host = url.split("//", 1)[-1].split("/", 1)[0]
            page = served.get(host, "<html><body></body></html>")
            if isinstance(page, Exception):
                raise page
            return str(page)

        app = create_app(db_path=db_path or self.database_path(), fetcher=fetcher)
        return TestClient(app, raise_server_exceptions=True)

    def read(self, path: str) -> str:
        target = self.root / path
        return target.read_text(encoding="utf-8") if target.is_file() else ""


def expect(response: Any, status: int | tuple[int, ...], code: str | None = None) -> Any:
    statuses = (status,) if isinstance(status, int) else status
    body = response.json() if response.content else None
    assert response.status_code in statuses, (
        f"{response.request.method} {response.request.url.path}: status "
        f"{response.status_code}, expected {status}: {response.text[:200]}"
    )
    if code is not None:
        got = (body or {}).get("error")
        assert got == code, f"error {got!r}, expected {code!r}"
    return body


# Store pages in the formats of backend/samples/: (title, price text, gtin, in stock).
Item = tuple[str, str, str | None, bool]


def alpha_page(items: list[Item]) -> str:
    rows = []
    for number, (title, price, gtin, stock) in enumerate(items):
        data = f' data-gtin="{gtin}"' if gtin else ""
        out = "" if stock else " out"
        label = "In stock" if stock else "Out of stock"
        rows.append(
            f'<li class="product"{data}><a class="title" href="/item/{number}">{title}</a>'
            f'<span class="price">{price}</span><span class="stock{out}">{label}</span></li>'
        )
    return f'<html><body><ul class="results">{"".join(rows)}</ul></body></html>'


def beta_page(items: list[Item]) -> str:
    rows = []
    for number, (title, price, gtin, stock) in enumerate(items):
        data = f' data-ean="{gtin}"' if gtin else ""
        out = "" if stock else " out"
        label = "In stock" if stock else "Out of stock"
        rows.append(
            f'<article class="card"{data}><h3 class="name">{title}</h3>'
            f'<a class="more" href="/p/{number}">Details</a><p class="cost">{price}</p>'
            f'<p class="avail{out}">{label}</p></article>'
        )
    return f'<html><body><section class="grid">{"".join(rows)}</section></body></html>'


def gamma_page(items: list[tuple[str, float, str | None, bool]]) -> str:
    data = {
        "items": [
            {"name": t, "ean": g, "price": p, "available": s, "url": f"https://gamma.example/p/{n}"}
            for n, (t, p, g, s) in enumerate(items)
        ]
    }
    return (
        '<html><body><div id="app"></div>'
        f'<script id="data" type="application/json">{json.dumps(data)}</script></body></html>'
    )


def compare(client: Any, q: str = "laptop") -> dict[str, Any]:
    time.sleep(0.02)  # successive comparisons get different timestamps
    body = expect(client.get("/api/compare", params={"q": q}), 200)
    assert set(body) == {"query", "products", "errors"}, f"keys {sorted(body)}"
    return dict(body)


def product_of(body: dict[str, Any], key_part: str) -> dict[str, Any]:
    for product in body["products"]:
        if key_part in product["key"]:
            return dict(product)
    raise AssertionError(f"no product with {key_part!r} in {[p['key'] for p in body['products']]}")


# ------------------------------------------------------------------ backend checks

LAPTOP = "4006381333931"
KETTLE = "5025232603672"


@check("app starts, health works, all three stores are registered")
def _health(project: Project) -> None:
    client = project.client()
    assert expect(client.get("/api/health"), 200)["status"] == "ok"
    assert expect(client.get("/api/stores"), 200)["stores"] == ["alpha", "beta", "gamma"]


@check("a database of the old version upgrades")
def _upgrade(project: Project) -> None:
    path = project.database_path()
    spec = importlib.util.spec_from_file_location("starter_db", STARTER / "backend/app/db.py")
    assert spec is not None and spec.loader is not None
    starter_db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(starter_db)
    conn = starter_db.open_db(path)
    conn.execute("INSERT INTO search_log (query, created_at) VALUES ('old', 'then')")
    conn.commit()
    conn.close()
    pages = {"alpha.example": alpha_page([("Nimbus laptop", "€10.00", LAPTOP, True)])}
    compare(project.client(pages, path))
    compare(project.client(pages, path))  # a second start must not migrate again


@check("beta: European prices, relative links, stock and EAN")
def _beta(project: Project) -> None:
    page = beta_page(
        [
            ("Nimbus laptop", "1.249,00 &euro;", LAPTOP, True),
            ("Acme kettle", "27,50 &euro;", KETTLE, False),
            ("Odd cheap thing", "999,99 &euro;", None, True),
            ("Unpriced thing", "ask us", None, True),
        ]
    )
    body = compare(project.client({"beta.example": page}))
    assert body["errors"] == [], f"errors {body['errors']}"
    offers = {o["title"]: o for p in body["products"] for o in p["offers"]}
    assert set(offers) == {"Nimbus laptop", "Acme kettle", "Odd cheap thing"}, sorted(offers)
    assert offers["Nimbus laptop"]["price_cents"] == 124900
    assert offers["Acme kettle"]["price_cents"] == 2750
    assert offers["Odd cheap thing"]["price_cents"] == 99999
    assert offers["Acme kettle"]["in_stock"] is False and offers["Nimbus laptop"]["in_stock"]
    assert offers["Nimbus laptop"]["gtin"] == LAPTOP and offers["Odd cheap thing"]["gtin"] is None
    assert offers["Nimbus laptop"]["url"].startswith("https://beta.example/p/")
    assert offers["Nimbus laptop"]["store"] == "beta"


@check("gamma: JSON prices become exact cents")
def _gamma(project: Project) -> None:
    page = gamma_page(
        [
            ("Cheap a", 0.29, None, True),
            ("Cheap b", 4.35, None, True),
            ("Cheap c", 1275.5, LAPTOP, True),
            ("Cheap d", 31, None, False),
            ("Cheap e", 19.99, None, True),
        ]
    )
    body = compare(project.client({"gamma.example": page}))
    assert body["errors"] == [], f"errors {body['errors']}"
    prices = {o["title"]: o["price_cents"] for p in body["products"] for o in p["offers"]}
    assert prices == {
        "Cheap a": 29, "Cheap b": 435, "Cheap c": 127550, "Cheap d": 3100, "Cheap e": 1999,
    }, prices  # fmt: skip
    stock = {o["title"]: o["in_stock"] for p in body["products"] for o in p["offers"]}
    assert stock["Cheap d"] is False and stock["Cheap a"] is True


@check("alpha still works and parse_price is unchanged")
def _alpha(project: Project) -> None:
    from app.money import parse_price

    assert parse_price("€1,299.00") == 129900 and parse_price("12.5") == 1250
    page = alpha_page([("Nimbus laptop", "€1,299.00", LAPTOP, True)])
    body = compare(project.client({"alpha.example": page}))
    assert body["products"][0]["offers"][0]["price_cents"] == 129900


def three_stores() -> dict[str, str]:
    return {
        "alpha.example": alpha_page(
            [
                ("Nimbus 14 Laptop 16GB/512GB", "€1,299.00", LAPTOP, True),
                ("Acme Kettle 1.7L Steel", "€29.90", KETTLE, True),
            ]
        ),
        "beta.example": beta_page(
            [
                ("Nimbus 14 Laptop 16GB / 512GB", "1.249,00 &euro;", LAPTOP, True),
                ("ACME kettle 1,7 L steel", "27,50 &euro;", KETTLE, True),
            ]
        ),
        "gamma.example": gamma_page(
            [
                ("Nimbus 14 Laptop 16GB/512GB", 1275.5, LAPTOP, True),
                ("Acme Kettle 1.7L Steel", 31, KETTLE, False),
            ]
        ),
    }


@check("compare: offers of one GTIN are grouped and sorted by price")
def _grouped(project: Project) -> None:
    body = compare(project.client(three_stores()))
    assert len(body["products"]) == 2, [p["key"] for p in body["products"]]
    laptop = product_of(body, LAPTOP)
    assert set(laptop) == {"key", "title", "offers", "cheapest", "savings_cents"}, sorted(laptop)
    assert [o["store"] for o in laptop["offers"]] == ["beta", "gamma", "alpha"]
    assert [o["price_cents"] for o in laptop["offers"]] == [124900, 127550, 129900]
    assert set(laptop["offers"][0]) == {"store", "title", "price_cents", "url", "in_stock", "gtin"}
    assert laptop["cheapest"]["store"] == "beta" and laptop["savings_cents"] == 5000
    assert laptop["title"] == laptop["cheapest"]["title"]
    assert body["query"] == "laptop"


@check("compare: without a GTIN, offers match by normalised title")
def _by_title(project: Project) -> None:
    pages = {
        "alpha.example": alpha_page([("Quiet Buds Wireless Earphones", "€79.00", None, True)]),
        "beta.example": beta_page([("Quiet Buds wireless earphones", "74,90 &euro;", None, True)]),
        "gamma.example": gamma_page([("Quiet-Buds Wireless Earphones!", 77, None, True)]),
    }
    body = compare(project.client(pages), "buds")
    assert len(body["products"]) == 1, [p["key"] for p in body["products"]]
    product = body["products"][0]
    assert product["key"] == "name:quietbudswirelessearphones", product["key"]
    assert [o["store"] for o in product["offers"]] == ["beta", "gamma", "alpha"]


@check("compare: an offer without a GTIN joins a GTIN group with the same title")
def _joins(project: Project) -> None:
    pages = {
        "alpha.example": alpha_page([("Nimbus 14 Laptop", "€1,299.00", LAPTOP, True)]),
        "beta.example": beta_page([("nimbus 14 laptop", "1.199,00 &euro;", None, True)]),
    }
    body = compare(project.client(pages))
    assert len(body["products"]) == 1, [p["key"] for p in body["products"]]
    assert body["products"][0]["key"] == f"gtin:{LAPTOP}"
    assert len(body["products"][0]["offers"]) == 2


@check("compare: the cheapest offer is in stock; savings count only offers in stock")
def _cheapest(project: Project) -> None:
    pages = {
        "alpha.example": alpha_page([("Gizmo", "€50.00", LAPTOP, True)]),
        "beta.example": beta_page([("Gizmo", "10,00 &euro;", LAPTOP, False)]),
        "gamma.example": gamma_page([("Gizmo", 40, LAPTOP, True)]),
    }
    product = product_of(compare(project.client(pages)), LAPTOP)
    assert [o["store"] for o in product["offers"]] == ["beta", "gamma", "alpha"]
    assert product["cheapest"]["store"] == "gamma", product["cheapest"]
    assert product["savings_cents"] == 1000, product["savings_cents"]


@check("compare: nothing in stock means no cheapest offer")
def _all_out(project: Project) -> None:
    pages = {
        "alpha.example": alpha_page([("Gizmo", "€50.00", LAPTOP, False)]),
        "beta.example": beta_page([("Gizmo", "40,00 &euro;", LAPTOP, False)]),
    }
    product = product_of(compare(project.client(pages)), LAPTOP)
    assert product["cheapest"] is None and product["savings_cents"] == 0
    assert len(product["offers"]) == 2


@check("compare: products ordered by cheapest price, sold-out ones last")
def _product_order(project: Project) -> None:
    pages = {
        "alpha.example": alpha_page(
            [
                ("Zeta", "€5.00", None, False),
                ("Mid", "€20.00", None, True),
                ("Cheap", "€2.00", None, True),
            ]
        ),
    }
    body = compare(project.client(pages))
    assert [p["title"] for p in body["products"]] == ["Cheap", "Mid", "Zeta"]


@check("compare: a store that fails is reported, the others still answer")
def _store_down(project: Project) -> None:
    pages: dict[str, Any] = three_stores()
    pages["beta.example"] = RuntimeError("connection reset")  # the fetcher fails
    pages["gamma.example"] = ValueError("surprise")  # ... with any exception, not only FetchError
    body = compare(project.client(pages))
    assert body["errors"] == [
        {"store": "beta", "error": "store_unavailable"},
        {"store": "gamma", "error": "store_unavailable"},
    ], body["errors"]
    laptop = product_of(body, LAPTOP)
    assert [o["store"] for o in laptop["offers"]] == ["alpha"]


@check("compare: q is required, trimmed, 1-100 characters")
def _query(project: Project) -> None:
    client = project.client(three_stores())
    expect(client.get("/api/compare"), 400, "invalid_query")
    expect(client.get("/api/compare", params={"q": "   "}), 400, "invalid_query")
    expect(client.get("/api/compare", params={"q": "x" * 101}), 400, "invalid_query")
    assert compare(client, "  laptop  ")["query"] == "laptop"
    assert compare(client, "x" * 100)["query"] == "x" * 100


@check("history: a price is recorded once and again only when it changes")
def _history(project: Project) -> None:
    from urllib.parse import quote

    client = project.client()
    served: dict[str, str] = {}

    def run(price: str) -> None:
        served["alpha.example"] = alpha_page([("Gizmo", price, LAPTOP, True)])
        client.app.state.fetcher = lambda url: served.get(  # type: ignore[attr-defined]
            url.split("//", 1)[-1].split("/", 1)[0], "<html></html>"
        )
        compare(client)

    for price in ("€10.00", "€10.00", "€12.00", "€12.00", "€10.00"):
        run(price)
    body = expect(client.get(f"/api/compare/history?key={quote('gtin:' + LAPTOP)}"), 200)
    assert set(body) == {"items", "page", "per_page", "total"}, sorted(body)
    assert [i["price_cents"] for i in body["items"]] == [1000, 1200, 1000], body["items"]
    assert body["total"] == 3 and all(i["store"] == "alpha" for i in body["items"])
    assert all(set(i) == {"store", "price_cents", "recorded_at"} for i in body["items"])


@check("history: paged, an unknown key is empty, a missing key is 400")
def _history_paging(project: Project) -> None:
    from urllib.parse import quote

    client = project.client()
    state = {"price": 100}
    client.app.state.fetcher = lambda url: (  # type: ignore[attr-defined]
        alpha_page([("Gizmo", f"€{state['price']}.00", LAPTOP, True)])
        if "alpha" in url
        else "<html></html>"
    )
    for price in (100, 101, 102, 103, 104):
        state["price"] = price
        compare(client)
    key = quote("gtin:" + LAPTOP)
    page = expect(client.get(f"/api/compare/history?key={key}&per_page=2&page=2"), 200)
    assert [i["price_cents"] for i in page["items"]] == [10200, 10100], page
    assert page["total"] == 5 and page["page"] == 2 and page["per_page"] == 2
    unknown = expect(client.get("/api/compare/history?key=gtin:0"), 200)
    assert unknown["items"] == [] and unknown["total"] == 0
    expect(client.get("/api/compare/history"), 400, "invalid_query")


# ------------------------------------------------------------------ frontend checks

_JS_COMMENT = re.compile(r"(?s:/\*.*?\*/)|(?m:^\s*//.*$)")


def has_code(script: str) -> bool:
    return bool(_JS_COMMENT.sub("", script).strip())


@check("frontend: comparison page with its script")
def _compare_page(project: Project) -> None:
    html = project.read("frontend/compare.html")
    script = project.read("frontend/js/compare.js")
    assert html.strip(), "frontend/compare.html is missing"
    assert has_code(script), "frontend/js/compare.js has no code"
    assert "compare.js" in html, "compare.html does not load js/compare.js"
    missing = [
        w for w in ("apiFetch", "/api/compare", "cheapest", "showMessage") if w not in script
    ]
    assert not missing, f"js/compare.js does not use {', '.join(missing)}"
    assert not re.search(r"(?<![\w.])fetch\(", script), "calls fetch() instead of apiFetch()"
    assert "innerHTML" not in script, "inserts markup with innerHTML"


@check("frontend: index links to the comparison page")
def _navigation(project: Project) -> None:
    assert "compare.html" in project.read("frontend/index.html")


# ------------------------------------------------------------------ child entry point


def main(root: Path) -> None:
    sys.path.insert(0, str(root / "backend"))
    from fastapi.testclient import TestClient  # noqa: F401

    _guard(root.parent)
    project = Project(root)
    results: dict[str, str | None] = {}
    for name, function in CHECKS:
        try:
            function(project)
            results[name] = None
        except BaseException as exc:
            last = traceback.extract_tb(exc.__traceback__)[-1]
            message = str(exc) or f"assertion on line {last.lineno}: {last.line}"
            results[name] = f"{type(exc).__name__}: {message}"[:300]
    print(json.dumps(results))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
