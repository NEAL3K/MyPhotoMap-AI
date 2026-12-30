"""Uninstalling. Deletes only what the store wrote itself, and never follows a link to it."""

import hashlib
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .filesystem import check, directory, exclusive, read_marker, remove
from .location import FOLDER, JOURNAL, LOCATION, _alone, _patiently, _same, _settle, current, journals
from .manifest import File, StoreError, catalog
from .store import Installation, io_code

SETTINGS = ("token.dpapi", "device", LOCATION, JOURNAL, "service.lock")


@dataclass(frozen=True)
class Survey:
    path: Path
    bytes: int
    problem: str | None  # why nothing in the folder can be deleted


def survey(home: Path) -> Survey:
    """What there is to delete. Changes nothing."""
    root, chosen = current(home)
    try:
        if not root.is_absolute() or not directory(root):
            return Survey(root, 0, "location_missing" if chosen else None)
        return Survey(root, sum(_size(Installation(root, m)) for m in catalog()), None)
    except StoreError as exc:
        return Survey(root, 0, str(exc))
    except OSError as exc:
        return Survey(root, 0, io_code(exc))


def _find(path: Path) -> int | None:
    """The size of a plain file that no link leads to."""
    try:
        info = check(path) if directory(path.parent) else None
    except StoreError:
        return None
    return info.st_size if info else None


def _size(item: Installation) -> int:
    total = 0
    for file in item.manifest.files:
        if _find(item.live / "files" / file.path) == file.size:
            total += file.size
        size = _find(item.stage / "files" / file.path)
        total += size if size is not None and size <= file.size else 0
    return total


def _ours(path: Path, file: File, *, partial: bool, trusted: bool) -> bool:
    size = _find(path)
    if size is None or partial:
        return size is not None and size <= file.size
    if size != file.size or trusted:
        return size == file.size
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == file.sha256


def _prune(folder: Path) -> None:
    # Only when empty. Removing a link itself would succeed too, so look first.
    with suppress(StoreError, OSError):
        if directory(folder):
            folder.rmdir()


def _remove(path: Path) -> None:
    if _find(path) is not None:
        _patiently(lambda: remove(path), 8)


def _erase_part(item: Installation, container: Path, *, trusted: bool = False) -> None:
    folder = container / "files"
    folders = {folder}
    for file in item.manifest.files:
        path = folder / file.path
        folders |= {p for p in path.parents if p.is_relative_to(folder)}
        if _ours(path, file, partial=container == item.stage, trusted=trusted):
            _remove(path)
    with suppress(StoreError):
        if directory(container) and read_marker(container / "receipt") is not None:
            _remove(container / "receipt")
    for path in sorted(folders, key=lambda p: len(p.parts), reverse=True):
        _prune(path)
    _prune(container)


def _erase_model(item: Installation) -> None:
    try:
        if not directory(item.base):
            return
        check(item.lock)
    except StoreError:
        return  # A link in place of our own folder or file. Leave all of it.
    with exclusive(item.lock):
        _erase_part(item, item.live, trusted=item.ready())
        _erase_part(item, item.stage)
        _remove(item.error)
        _remove(item.running)
    _remove(item.lock)
    _prune(item.base)


def erase(home: Path) -> list[Path]:
    """Delete the models. Returns the folders that keep files the manifests do not account for,
    and those of an interrupted move whose drive is not there."""
    if not home.exists():
        return []
    with _alone(home):
        _settle(home)
        root, chosen = current(home)
        # A move that is not settled yet may have models of ours in both of its folders.
        unsettled = [Path(journal[side]) for journal in journals(home) for side in ("source", "target")]
        roots = list(dict.fromkeys([root, *unsettled]))
        if chosen and not (root.is_absolute() and directory(root)):
            raise StoreError("location_missing")
        away = [folder for folder in unsettled if not folder.is_relative_to(home) and not directory(folder)]
        for folder in roots:
            if directory(folder):
                for manifest in catalog():
                    _erase_model(Installation(folder, manifest))
                _prune(folder)
                if folder.parent.name.lower() == FOLDER.lower() and not _same(folder.parent, home):
                    _prune(folder.parent)
        # The folder may be gone now. The setting must not make it look like a missing drive.
        _remove(home / LOCATION)
        _remove(home / JOURNAL)
        return [folder for folder in roots if directory(folder) or folder in away]


def forget(home: Path) -> None:
    """Delete the service's own settings. MyPhotoMap reads the new token after the next installation."""
    for name in SETTINGS:
        _remove(home / name)
    _prune(home)
