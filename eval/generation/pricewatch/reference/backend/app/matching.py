from app.stores.base import Offer


def normalize_title(title: str) -> str:
    return "".join(c for c in title.lower() if c.isalnum())


def group_offers(offers: list[Offer]) -> dict[str, list[Offer]]:
    groups: dict[str, list[Offer]] = {}
    by_title: dict[str, str] = {}
    for offer in offers:
        if offer.gtin:
            groups.setdefault(f"gtin:{offer.gtin}", []).append(offer)
            by_title.setdefault(normalize_title(offer.title), f"gtin:{offer.gtin}")
    for offer in offers:
        if offer.gtin:
            continue
        name = normalize_title(offer.title)
        groups.setdefault(by_title.get(name, f"name:{name}"), []).append(offer)
    return groups
