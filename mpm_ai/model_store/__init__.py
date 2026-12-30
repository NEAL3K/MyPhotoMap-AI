"""Local model cache and installer. Importing this package does no I/O."""

from pathlib import Path

from .manifest import StoreError, catalog
from .store import Store

__all__ = ["Store", "StoreError", "create_store"]


def create_store(root: Path) -> Store:
    return Store(root, catalog())
