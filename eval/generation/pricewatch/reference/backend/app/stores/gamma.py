import json
import re
from decimal import Decimal
from urllib.parse import quote

from app.stores.base import Offer


class Gamma:
    name = "gamma"
    base_url = "https://gamma.example"

    def search_url(self, query: str) -> str:
        return f"{self.base_url}/search?q={quote(query)}"

    def parse(self, html: str) -> list[Offer]:
        match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
        if match is None:
            return []
        data = json.loads(match.group(1), parse_float=Decimal)
        return [
            Offer(
                "gamma",
                item["name"],
                int(Decimal(str(item["price"])) * 100),
                item["url"],
                bool(item["available"]),
                item.get("ean") or None,
            )
            for item in data["items"]
        ]
