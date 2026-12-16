import sqlite3
from dataclasses import asdict

from fastapi import APIRouter, Depends, Request

from app.db import get_db, utc_now
from app.errors import bad_request
from app.matching import group_offers
from app.paging import envelope, page_params
from app.stores import STORES

router = APIRouter(prefix="/api/compare")


def _product(key: str, offers: list) -> dict:
    ordered = sorted(offers, key=lambda o: (o.price_cents, o.store))
    stocked = [o for o in ordered if o.in_stock]
    cheapest = stocked[0] if stocked else None
    return {
        "key": key,
        "title": (cheapest or ordered[0]).title,
        "offers": [asdict(o) for o in ordered],
        "cheapest": asdict(cheapest) if cheapest else None,
        "savings_cents": stocked[-1].price_cents - stocked[0].price_cents if stocked else 0,
    }


@router.get("")
def compare(
    request: Request, q: str | None = None, conn: sqlite3.Connection = Depends(get_db)
) -> dict:
    query = (q or "").strip()
    if not 1 <= len(query) <= 100:
        raise bad_request("invalid_query")
    offers, errors = [], []
    for name in sorted(STORES):
        store = STORES[name]
        try:
            offers.extend(store.parse(request.app.state.fetcher(store.search_url(query))))
        except Exception:
            errors.append({"store": name, "error": "store_unavailable"})
    conn.execute("INSERT INTO search_log (query, created_at) VALUES (?, ?)", (query, utc_now()))
    products = [_product(key, group) for key, group in group_offers(offers).items()]
    products.sort(
        key=lambda p: (
            p["cheapest"] is None,
            (p["cheapest"] or p["offers"][0])["price_cents"],
            p["title"],
        )
    )
    for product in products:
        for offer in product["offers"]:
            last = conn.execute(
                "SELECT price_cents FROM price_history WHERE product_key = ? AND store = ? "
                "ORDER BY id DESC LIMIT 1",
                (product["key"], offer["store"]),
            ).fetchone()
            if last is None or last["price_cents"] != offer["price_cents"]:
                conn.execute(
                    "INSERT INTO price_history (store, product_key, price_cents, recorded_at) "
                    "VALUES (?, ?, ?, ?)",
                    (offer["store"], product["key"], offer["price_cents"], utc_now()),
                )
    return {"query": query, "products": products, "errors": errors}


@router.get("/history")
def history(
    key: str | None = None,
    paging: tuple[int, int] = Depends(page_params),
    conn: sqlite3.Connection = Depends(get_db),
) -> dict:
    if not key:
        raise bad_request("invalid_query")
    page, per_page = paging
    total = conn.execute(
        "SELECT COUNT(*) FROM price_history WHERE product_key = ?", (key,)
    ).fetchone()[0]
    rows = conn.execute(
        "SELECT store, price_cents, recorded_at FROM price_history WHERE product_key = ? "
        "ORDER BY id DESC LIMIT ? OFFSET ?",
        (key, per_page, (page - 1) * per_page),
    ).fetchall()
    return envelope([dict(r) for r in rows], total, page, per_page)
