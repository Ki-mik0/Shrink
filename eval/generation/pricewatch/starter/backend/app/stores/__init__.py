"""The registry of stores. To add a store: write app/stores/<name>.py with a class that
fits `Store`, then import it here and add an instance to `_ALL`."""

from app.stores.alpha import Alpha
from app.stores.base import Offer, Store

_ALL: list[Store] = [Alpha()]

STORES: dict[str, Store] = {store.name: store for store in _ALL}

__all__ = ["STORES", "Offer", "Store"]
