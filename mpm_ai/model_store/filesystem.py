"""Private, per-user cache. Reject aliases even on Windows with junctions and hard links."""

import errno
import os
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from .manifest import StoreError


def check(path: Path, *, directory: bool = False) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise StoreError("unsafe_path")
    if directory:
        if not stat.S_ISDIR(info.st_mode):
            raise StoreError("unsafe_path")
    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise StoreError("unsafe_path")
    return info


def directory(path: Path, *, create: bool = False, private: bool = True) -> bool:
    # Check every component before entering it. Includes the configured root and
    # import source, not just the last component of a nested manifest path.
    if ".." in path.parts:
        raise StoreError("unsafe_path")
    for parent in (*reversed(path.parents), path):
        if check(parent, directory=True) is None:
            if not create:
                return False
            # On Windows 0o700 shuts out every other account, including the same person's
            # after Windows has been installed again. A chosen folder inherits its permissions.
            parent.mkdir(mode=0o700 if private else 0o777, exist_ok=True)
            if check(parent, directory=True) is None:
                raise StoreError("unsafe_path")
    return True


def read_marker(path: Path) -> str | None:
    if info := check(path):
        if info.st_size > 64:
            raise StoreError("unsafe_path")
        return path.read_bytes().decode("ascii", errors="replace")
    return None


def write_marker(path: Path, value: str) -> None:
    check(path)
    path.write_bytes(value.encode("ascii"))


def remove(path: Path) -> None:
    if check(path):
        path.unlink(missing_ok=True)


def _lock(stream: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    check(path)
    # The file remains in place. Closing the handle (including on process death)
    # releases the OS lock without a race to unlink or reclaim a stale lockfile.
    with path.open("a+b") as stream:
        try:
            _lock(stream)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise StoreError("busy") from None
            raise
        yield


def locked(path: Path) -> bool:
    if check(path) is None:
        return False
    try:
        with exclusive(path):
            return False
    except StoreError as exc:
        if str(exc) != "busy":
            raise
        return True
