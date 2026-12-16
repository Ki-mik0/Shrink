from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Offer:
    store: str
    title: str
    price_cents: int
    url: str  # absolute
    in_stock: bool = True
    gtin: str | None = None  # EAN/GTIN digits when the store shows them


class Store(Protocol):
    name: str
    base_url: str  # "https://alpha.example", no trailing slash

    def search_url(self, query: str) -> str:
        """The page to fetch for a search; starts with base_url, query is URL-encoded."""
        ...

    def parse(self, html: str) -> list[Offer]:
        """Every product on a search results page; [] when there are none."""
        ...
