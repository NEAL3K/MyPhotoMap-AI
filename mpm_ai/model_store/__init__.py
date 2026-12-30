"""Local model cache and installer. Importing this package does no I/O."""

from pathlib import Path

from .location import open_home
from .manifest import StoreError, catalog
from .store import Store

__all__ = ["Store", "StoreError", "create_store", "open_home"]


def create_store(root: Path) -> Store:
    return Store(root, catalog())
