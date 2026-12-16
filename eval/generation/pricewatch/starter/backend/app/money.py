"""Prices are integers: cents of euro. Never floats."""

import re

_NUMBER = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?")


def parse_price(text: str) -> int:
    """'€1,299.00' -> 129900, '12.5' -> 1250. Expects ',' for thousands and '.' for decimals.

    Raises ValueError when the text holds no price.
    """
    match = _NUMBER.search(text)
    if match is None:
        raise ValueError(f"not a price: {text!r}")
    whole = int(match.group(1).replace(",", ""))
    cents = int((match.group(2) or "0").ljust(2, "0"))
    return whole * 100 + cents


def format_price(cents: int) -> str:
    return f"€{cents // 100:,}.{cents % 100:02d}"
