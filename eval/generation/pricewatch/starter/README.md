# Pricewatch

Compares the price of a product across online stores. FastAPI + SQLite backend, plain
HTML/JS frontend served by the same process.

## Layout

    backend/app/main.py        create_app(db_path, fetcher); include routers here
    backend/app/db.py          MIGRATIONS (append only), get_db, utc_now
    backend/app/errors.py      ApiError, bad_request, not_found -> {"error", "message"}
    backend/app/paging.py      page_params, envelope for lists
    backend/app/money.py       prices are int cents; parse_price, format_price
    backend/app/fetching.py    Fetcher = (url) -> html; FetchError; http_fetcher
    backend/app/stores/        one module per store, registered in stores/__init__.py
    backend/samples/           a saved search page of every store (what its HTML looks like)
    frontend/js/api.js         apiFetch, withQuery, ApiError
    frontend/js/ui.js          el, clear, showMessage, formatPrice

## Conventions

- Money is an integer number of euro cents everywhere (`price_cents`). Parse with
  `app.money`; never use floats for prices.
- Routers live in `app/routers/<name>.py` with `APIRouter(prefix="/api/<name>")`.
  Take the connection with `Depends(get_db)` and the fetcher from `request.app.state.fetcher`.
- Fail with `raise bad_request("code")` / `not_found("code")`; the body is
  `{"error": "code", "message": "..."}`. Never return an HTTPException.
- Lists are paged with `page_params` and returned with `envelope`.
- SQL uses `?` placeholders only. Timestamps come from `utc_now()`.
- Stores never touch the network themselves: they build a URL and parse HTML. The router
  fetches. One store failing must not fail the request.
- The frontend calls the API only through `apiFetch`, builds DOM with `el()` (never
  `innerHTML` with API text) and reports errors with `showMessage(text, "error")`.

## Run

    cd backend && pip install -r requirements.txt
    python -c "from app.main import create_app; import uvicorn; uvicorn.run(create_app(), port=8000)"
