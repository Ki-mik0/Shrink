import re
from html import unescape
from urllib.parse import quote, urljoin

from app.stores.base import Offer

_CARD = re.compile(r'<article class="card"([^>]*)>(.*?)</article>', re.S)


def _price(text: str) -> int:
    match = re.search(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d{1,2}))?", unescape(text))
    if match is None:
        raise ValueError(text)
    return int(match.group(1).replace(".", "")) * 100 + int((match.group(2) or "0").ljust(2, "0"))


class Beta:
    name = "beta"
    base_url = "https://beta.example"

    def search_url(self, query: str) -> str:
        return f"{self.base_url}/search?q={quote(query)}"

    def parse(self, html: str) -> list[Offer]:
        offers = []
        for attrs, body in _CARD.findall(html):
            name = re.search(r'<h3 class="name">(.*?)</h3>', body, re.S)
            cost = re.search(r'<p class="cost">(.*?)</p>', body, re.S)
            link = re.search(r'<a class="more" href="([^"]*)"', body)
            avail = re.search(r'<p class="avail([^"]*)"', body)
            ean = re.search(r'data-ean="(\d+)"', attrs)
            if not (name and cost and link):
                continue
            try:
                price = _price(cost.group(1))
            except ValueError:
                continue
            offers.append(
                Offer(
                    "beta",
                    unescape(name.group(1)).strip(),
                    price,
                    urljoin(self.base_url, link.group(1)),
                    not (avail and "out" in avail.group(1).split()),
                    ean.group(1) if ean else None,
                )
            )
        return offers
