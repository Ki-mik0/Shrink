"""alpha.example: a <ul> of <li class="product"> items (see samples/alpha.html)."""

from html.parser import HTMLParser
from urllib.parse import quote, urljoin

from app.money import parse_price
from app.stores.base import Offer


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict] = []
        self._field: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if tag == "li" and "product" in classes:
            self.items.append({"gtin": a.get("data-gtin"), "title": "", "price": "", "stock": ""})
        elif self.items and tag == "a" and "title" in classes:
            self.items[-1]["href"] = a.get("href", "")
            self._field = "title"
        elif self.items and tag == "span" and "price" in classes:
            self._field = "price"
        elif self.items and tag == "span" and "stock" in classes:
            self._field = "stock"

    def handle_endtag(self, tag: str) -> None:
        if tag in ("a", "span"):
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field and self.items:
            self.items[-1][self._field] += data


class Alpha:
    name = "alpha"
    base_url = "https://alpha.example"

    def search_url(self, query: str) -> str:
        return f"{self.base_url}/search?q={quote(query)}"

    def parse(self, html: str) -> list[Offer]:
        page = _Page()
        page.feed(html)
        offers = []
        for item in page.items:
            try:
                price = parse_price(item["price"])
            except ValueError:
                continue  # a product without a price is not an offer
            offers.append(
                Offer(
                    store=self.name,
                    title=item["title"].strip(),
                    price_cents=price,
                    url=urljoin(self.base_url, item.get("href", "")),
                    in_stock="out" not in item["stock"].lower(),
                    gtin=item["gtin"] or None,
                )
            )
        return offers
