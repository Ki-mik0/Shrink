"""Lists are returned as {"items": [...], "page": n, "per_page": n, "total": n}."""

from fastapi import Query


def page_params(
    page: int = Query(1, ge=1), per_page: int = Query(20, ge=1, le=100)
) -> tuple[int, int]:
    return page, per_page


def envelope(items: list, total: int, page: int, per_page: int) -> dict:
    return {"items": items, "page": page, "per_page": per_page, "total": total}
