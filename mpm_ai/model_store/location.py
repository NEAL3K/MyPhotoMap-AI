"""Where the models live, and moving them there. The choice sits next to the other service settings."""

import json
import os
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from pathlib import Path
from typing import Any

from .filesystem import check, directory, exclusive, remove
from .manifest import Manifest, StoreError, catalog
from .store import Installation, Progress, Store

LOCATION = "location"
JOURNAL = "location.move"
FOLDER = "MyPhotoMap-AI"
RESERVE = 32 * 1024 * 1024
Pair = tuple[Installation, Installation]


class Unknown(StoreError):
    """Only the local command shows the name. It never reaches the HTTP API."""

    def __init__(self, code: str, path: Path):
        super().__init__(code)
        self.name = path.name


def current(home: Path) -> tuple[Path, bool]:
    """The models folder, and whether the user chose it. A chosen one is never replaced when it is gone."""
    try:
        return Path((home / LOCATION).read_text("utf-8").strip()), True
    except FileNotFoundError:
        return home / "models", False


def open_home(home: Path) -> Store:
    settle(home)
    root, chosen = current(home)
    return Store(root, catalog(), chosen=chosen)


def _patiently(operation: Callable[[], object], attempts: int = 40) -> None:
    # Antivirus, the window reading the setting or a service that is just ending may hold a file for a moment.
    for _ in range(attempts):
        try:
            operation()
            return
        except PermissionError:
            time.sleep(0.25)
    operation()


def _write(path: Path, text: str) -> None:
    # The replacement is the commit point of a move. It must never leave half a file.
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        _patiently(lambda: os.replace(tmp.name, path))
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _same(a: Path, b: Path) -> bool:
    # A substituted drive or a short name can hide that two paths are one folder.
    return a.resolve() == b.resolve()


@contextmanager
def _alone(home: Path) -> Iterator[None]:
    """Hold the service's own lock, so that no service can start or run on a folder in motion."""
    home.mkdir(parents=True, exist_ok=True)
    lock = exclusive(home / "service.lock")
    try:
        lock.__enter__()
    except StoreError as exc:
        raise StoreError("service_running" if str(exc) == "busy" else str(exc)) from None
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def destination(home: Path, folder: Path) -> Path:
    """Our own folder inside the chosen one. Choosing our folder itself does not nest another."""
    if _same(folder, home):
        return home / "models"
    if folder.name.lower() == "models" and folder.parent.name.lower() == FOLDER.lower():
        return folder
    return folder / "models" if folder.name.lower() == FOLDER.lower() else folder / FOLDER / "models"


def _suitable(folder: Path, target: Path, avoid: Iterable[Path]) -> None:
    if not target.is_absolute() or ".." in target.parts:
        raise StoreError("unsafe_path")
    if sys.platform == "win32":
        import ctypes

        if target.drive.startswith("\\") or ctypes.windll.kernel32.GetDriveTypeW(target.anchor) != 3:
            raise StoreError("not_fixed_drive")
        longest = max((len(f.path) for m in catalog() for f in m.files), default=0)
        if len(str(target)) + 1 + 64 + len("/installed/files/") + longest >= 260:
            raise StoreError("path_too_long")
    if any(target.resolve().is_relative_to(path.resolve()) for path in avoid):
        raise StoreError("program_folder")
    if not directory(folder):
        raise StoreError("location_missing")
    directory(target)  # refuses links


def _inspect(root: Path, manifests: Iterable[Manifest]) -> None:
    """Refuse links and anything unexpected among our own files. Other entries next to them are left alone."""
    if not directory(root):
        return
    known = {m.key: m for m in manifests}
    for entry in root.iterdir():
        if entry.name in known:
            _inspect_model(entry, known[entry.name])
        elif getattr(entry.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise Unknown("unsafe_path", entry)


def _inspect_model(base: Path, manifest: Manifest) -> None:
    files, folders = {"lock", "running", "error"}, set()
    for part in ("installed", "partial"):
        folders |= {part, f"{part}/files"}
        files.add(f"{part}/receipt")
        for file in manifest.files:
            path = Path(part, "files", file.path)
            files.add(path.as_posix())
            folders |= {p.as_posix() for p in path.parents if p.parts}
    pending = [base]
    while pending:
        folder = pending.pop()
        try:
            check(folder, directory=True)
        except StoreError:
            raise Unknown("unsafe_path", folder) from None
        for entry in folder.iterdir():
            name = entry.relative_to(base).as_posix()
            if name in folders:
                pending.append(entry)
            elif name not in files:
                raise Unknown("unknown_file", entry)
            else:
                try:
                    check(entry)
                except StoreError:
                    raise Unknown("unsafe_path", entry) from None


def _one_drive(a: Path, b: Path) -> bool:
    return a.stat().st_dev == b.stat().st_dev


def _rmdir(folder: Path) -> None:
    with suppress(OSError):
        folder.rmdir()  # only when empty


def _discard(item: Installation) -> None:
    """Remove one model with everything the store wrote for it."""
    if directory(item.base):
        item.clean(remove_installed=True)
        remove(item.lock)
        _rmdir(item.base)


def _pairs(source: Path, target: Path, *, chosen: bool = True) -> list[Pair]:
    return [(Installation(source, m), Installation(target, m, chosen=chosen)) for m in catalog()]


def journals(home: Path) -> list[dict[str, Any]]:
    """The last move, if it is not settled yet, and earlier ones that wait for their drive."""
    try:
        journal = json.loads((home / JOURNAL).read_text("utf-8"))
    except FileNotFoundError:
        return []
    found = [journal]
    while journal := journal.get("earlier"):
        found.append(journal)
    return found


def _close(home: Path, journal: dict[str, Any]) -> None:
    if earlier := journal.get("earlier"):
        _write(home / JOURNAL, json.dumps(earlier))
    else:
        remove(home / JOURNAL)


def _used(home: Path, journal: dict[str, Any]) -> bool:
    return _same(current(home)[0], Path(journal["target"]))


def _reachable(journal: dict[str, Any]) -> bool:
    """Whether the drive is there that this move has written to. Without it nothing can be taken back."""
    target = Path(journal["target"])
    if not next(p for p in (target, *target.parents) if str(p) not in journal["created"]).is_dir():
        return False
    # Another disk may have the same letter. A renamed model is always in one of the two folders.
    return not journal["rename"] or all(
        src.live.is_dir() or dst.live.is_dir()
        for src, dst in _pairs(Path(journal["source"]), target)
        if dst.manifest.key in journal["models"]
    )


def _undo(journal: dict[str, Any]) -> None:
    """The old folder stays in use. Take back or remove only what this move has put in the new one."""
    for src, dst in _pairs(Path(journal["source"]), Path(journal["target"])):
        if dst.manifest.key not in journal["models"]:
            continue
        if not journal["rename"]:
            _patiently(partial(_discard, dst), 8)
        elif directory(dst.live) and not directory(src.live):
            directory(src.base, create=True, private=False)
            _patiently(partial(dst.live.rename, src.live))
    for folder in reversed(journal["created"]):
        _rmdir(Path(folder))


def _finish(home: Path, source: Path, target: Path) -> bool:
    """The new folder is in use. Clear the old one, keeping any model that is only usable there."""
    if _same(source, target) or not directory(source):
        return True
    if not directory(target):
        return False
    _inspect(source, catalog())
    for src, dst in _pairs(source, target):
        if dst.ready() or not src.ready():
            _patiently(partial(_discard, src), 8)
    _rmdir(source)
    if source.parent.name.lower() == FOLDER.lower() and not _same(source.parent, home):
        _rmdir(source.parent)
    return True


def _settle(home: Path) -> None:
    journal = next(iter(journals(home)), None)
    if journal is None:
        return
    if _used(home, journal):
        # The new folder works already. Clearing the old one can wait for the next time.
        with suppress(StoreError, OSError):
            if _finish(home, Path(journal["source"]), Path(journal["target"])):
                _close(home, journal)
    elif _reachable(journal):
        _undo(journal)
        _close(home, journal)


def settle(home: Path) -> None:
    """Complete or take back a move that was cut off, for example by a power failure."""
    # Busy means that the move is still running. Anything else is tried again next time.
    with suppress(StoreError, OSError):
        # Do not take the lock from a starting service while there is nothing to do but wait for a drive.
        if (found := journals(home)) and (_used(home, found[0]) or _reachable(found[0])):
            with _alone(home):
                _settle(home)


def _commit(home: Path, target: Path) -> None:
    if _same(target, home / "models"):
        _patiently(partial((home / LOCATION).unlink, missing_ok=True))
    else:
        _write(home / LOCATION, str(target))


def choose(home: Path, folder: Path, *, avoid: Iterable[Path] = ()) -> tuple[Path, Path, bool]:
    """The old folder, the new one, and whether the old one is there. Refuses unsuitable or unknown contents."""
    source, _ = current(home)
    target = destination(home, folder)
    _suitable(folder, target, avoid)
    # Nothing can be moved from a folder that is gone. Its models stay usable if it returns.
    available = source.is_absolute() and directory(source)
    if available and not _same(source, target):
        old, new = source.resolve(), target.resolve()
        if new.is_relative_to(old) or old.is_relative_to(new):
            raise StoreError("inside_models")
        _inspect(source, catalog())
    _inspect(target, catalog())
    return source, target, available


def relocate(
    home: Path,
    folder: Path,
    *,
    avoid: Iterable[Path] = (),
    progress: Progress | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> bool:
    """Use another folder, with the models that are already installed. True if other files stay in the old one."""
    with _alone(home):
        _settle(home)
        source, target, available = choose(home, folder, avoid=avoid)
        if _same(source, target) and (available or not current(home)[1]):
            return False
        _move(home, source, target, available, progress, cancelled)
        _settle(home)
        # Our own old files, removed next time.
        waiting = any(_same(Path(j["target"]), target) for j in journals(home))
        return available and not waiting and directory(source) and any(source.iterdir())


def _move(
    home: Path,
    source: Path,
    target: Path,
    available: bool,
    progress: Progress | None,
    cancelled: Callable[[], bool],
) -> None:
    pairs = _pairs(source, target, chosen=not _same(target, home / "models"))
    created = [p for p in (target.parent, target) if not p.exists()]
    anchor = next(p for p in (target, *target.parents) if p.exists())
    rename = available and _one_drive(source, anchor)
    checking = [dst for _, dst in pairs if directory(dst.live)]
    for src, _ in pairs:
        if available and directory(src.live) and not src.ready():
            # Files restored from a backup are complete but lost their receipt. Damaged ones are not worth moving.
            with suppress(StoreError):
                src.approve(src.verify(cancelled))
    found = [(src, dst) for src, dst in pairs if available and src.ready()]
    size = sum(dst.manifest.size for dst in checking) + (0 if rename else sum(src.manifest.size for src, _ in found))
    done = 0

    def report(count: int, total: int) -> None:
        if cancelled():
            raise StoreError("cancelled")
        if progress and size:
            progress(min(done + count, size), size)

    with ExitStack() as locks:
        if available:
            for src, _ in pairs:
                if directory(src.base):
                    locks.enter_context(exclusive(src.lock))
        # A folder that is already ours may come from another Windows installation. Trust the files' hashes only.
        receipts: dict[Path, str] = {}
        report(0, size)
        for dst in checking:
            with suppress(StoreError):
                receipts[dst.live] = dst.verify(cancelled)
            if cancelled():
                raise StoreError("cancelled")
            done += dst.manifest.size
        moving = [(src, dst) for src, dst in found if dst.live not in receipts]
        needed = 0 if rename else sum(src.manifest.size for src, _ in moving)
        done = size - needed
        if needed and shutil.disk_usage(anchor).free < needed + RESERVE:
            raise StoreError("disk_full")
        created += [dst.base for _, dst in moving if not dst.base.exists()] if rename else []
        # Keep a move that waits for its drive. One that is in use already only leaves old copies behind.
        earlier = [j for j in journals(home) if not _same(Path(j["target"]), source)]
        journal: dict[str, Any] = {
            "earlier": earlier[0] if earlier else None,
            "source": str(source),
            "target": str(target),
            "models": [],
            "rename": rename,
            "created": [str(p) for p in created],
        }
        _write(home / JOURNAL, json.dumps(journal))
        try:
            _writable(target)
            for src, dst in moving:
                journal["models"].append(dst.manifest.key)
                _write(home / JOURNAL, json.dumps(journal))
                if rename:
                    report(0, size)
                    directory(dst.base, create=True, private=False)
                    dst.clear_installed()
                    _patiently(partial(src.live.rename, dst.live))
                    if not dst.ready():
                        dst.approve(dst.verify(cancelled))
                else:
                    dst.cancelled = cancelled
                    dst.install(accepted=True, source=src.live / "files", progress=report)
                    done += dst.manifest.size
            report(0, size)
            for dst in checking:
                if dst.live in receipts:
                    dst.approve(receipts[dst.live])
            _commit(home, target)
        except BaseException:
            if _reachable(journal):
                _undo(journal)
                _close(home, journal)
            raise
    with suppress(StoreError, OSError):
        for dst in checking:
            if dst.live not in receipts and dst not in [d for _, d in moving]:
                remove(dst.live / "receipt")  # damaged, so offer it for download again


def _writable(target: Path) -> None:
    try:
        directory(target, create=True, private=False)
        with tempfile.TemporaryFile(dir=target):
            pass
    except PermissionError:
        raise StoreError("not_writable") from None
