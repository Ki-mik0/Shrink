Teach Pricewatch to compare prices of a product across stores, from the backend to
the frontend. Follow the conventions in README.md and reuse what already exists
(Store, Offer, STORES, Fetcher and `request.app.state.fetcher`, get_db, MIGRATIONS,
utc_now, ApiError helpers, page_params, envelope, parse_price, apiFetch, withQuery,
el, clear, showMessage, formatPrice).

Backend (FastAPI, SQLite):

1. Two more stores, written like `app/stores/alpha.py` and registered in
   `app/stores/__init__.py`. Their pages look like `backend/samples/beta.html` and
   `backend/samples/gamma.html`.
   - `beta` (base_url `https://beta.example`): prices are written `1.249,00 &euro;`
     (dot for thousands, comma for decimals). The link is relative. The class `out`
     on `.avail` means out of stock. `data-ean` is the GTIN. A card without a
     readable price is skipped.
   - `gamma` (base_url `https://gamma.example`): the products are JSON inside
     `<script id="data" type="application/json">`; `price` is a number of euros,
     `available` is a boolean, `ean` may be null. Prices must become exact cents.
   Both `search_url` values start with the base_url. `/api/stores` must list
   alpha, beta and gamma.
2. `app/matching.py`: group the offers of all stores into products.
   - Offers with a GTIN group by it; the product key is `gtin:<digits>`.
   - Offers without a GTIN group by their normalised title: lower-case, keeping
     only letters and digits (`"Quiet-Buds Earphones!"` -> `quietbudsearphones`);
     the key is `name:<normalised>`.
   - An offer without a GTIN whose normalised title equals that of an offer in a
     GTIN group joins that group.
3. Router `app/routers/compare.py` with prefix `/api/compare`:
   - `GET ?q=` (trimmed, 1-100 characters, otherwise 400 `invalid_query`; a
     missing q is the same error). Fetch the search page of every store in
     STORES (in name order) with the app's fetcher and parse it. A store whose
     fetch or parse raises any exception is left out and listed in `errors`; the
     request still answers 200. Log the query in `search_log`. Answer:
     `{"query", "products", "errors"}` where `errors` is a list of
     `{"store", "error": "store_unavailable"}` ordered by store name.
   - A product is `{"key", "title", "offers", "cheapest", "savings_cents"}`.
     `offers` are `{"store", "title", "price_cents", "url", "in_stock", "gtin"}`,
     cheapest first (ties by store name). `cheapest` is the cheapest offer that is
     in stock, or null when none is. `savings_cents` is the price of the dearest
     in-stock offer minus the cheapest one (0 when nothing is in stock). `title`
     is the title of `cheapest`, or of the first offer when `cheapest` is null.
   - `products` are ordered by the price of their cheapest offer, products with no
     offer in stock last, then by title.
   - Price history: a migration creates `price_history` (store, product key,
     price in cents, time). Every comparison records, for each offer of each
     product, a row only if that store has no row for that product yet or the
     last row has a different price.
   - `GET /history?key=<product key>`: that product's rows, newest first, paged
     with page_params and envelope; items are `{"store", "price_cents",
     "recorded_at"}`. An unknown key gives an empty list; a missing key is 400
     `invalid_query`.
4. Register the router in `create_app()`.

Frontend (plain HTML/CSS/JS, no frameworks):

5. `frontend/compare.html` + `frontend/js/compare.js`: a search form; for each
   product a heading and a table of its offers (store, linked title, price with
   formatPrice); the row of the cheapest offer has the class `cheapest`, offers
   that are out of stock the class `out`. Report API errors and unavailable stores
   with showMessage.
6. Link the page from the navigation in `frontend/index.html`.

Return every new or changed file in full, each one as:

## File: <path relative to the repository root>
```<language>
<complete file content>
```

Do not explain the code outside these blocks.
