from app.stores.alpha import Alpha
from app.stores.base import Offer, Store
from app.stores.beta import Beta
from app.stores.gamma import Gamma

_ALL: list[Store] = [Alpha(), Beta(), Gamma()]

STORES: dict[str, Store] = {store.name: store for store in _ALL}

__all__ = ["STORES", "Offer", "Store"]
