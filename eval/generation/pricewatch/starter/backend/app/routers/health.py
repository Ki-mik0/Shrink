from fastapi import APIRouter

from app import __version__
from app.stores import STORES

router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@router.get("/stores")
def stores() -> dict:
    return {"stores": sorted(STORES)}
