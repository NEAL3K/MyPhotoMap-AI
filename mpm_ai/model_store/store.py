"""Versioned, resumable model installations shared by CLI, HTTP and inference."""

import errno
import hashlib
import os
import re
import shutil
from collections.abc import Callable
from contextlib import suppress
from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from . import network
from .filesystem import (
    check,
    directory,
    exclusive,
    locked,
    read_marker,
    remove,
    write_marker,
)
from .manifest import File, Manifest, StoreError

if TYPE_CHECKING:
    from mpm_ai.contracts import ModelSpec  # The uninstaller runs this package without the image library.

Progress = Callable[[int, int], None]
CHUNK = 1024 * 1024
# Never reflect arbitrary bytes from a writable cache through the API.
ERRORS = {
    "disk_full",
    "download_failed",
    "invalid_range",
    "size_mismatch",
    "checksum_mismatch",
    "unsafe_path",
    "unsafe_redirect",
    "io_error",
    "source_missing",
    "location_missing",
}


def io_code(exc: OSError) -> str:
    return "disk_full" if exc.errno == errno.ENOSPC or getattr(exc, "winerror", 0) == 112 else "io_error"


def _space(path: Path, needed: int) -> None:
    if shutil.disk_usage(path).free < needed:
        raise StoreError("disk_full")


def _display_sources(manifest: Manifest) -> list[dict[str, str]]:
    """Expose only known repository homes, never a partial list or a download URL."""
    if manifest.task != "ocr" or not re.fullmatch(r"PP-OCRv[0-9]+_[a-z]+", manifest.model_name):
        return []
    variant = manifest.model_name.split("_")[1]
    sources: dict[str, str] = {}
    for file in manifest.files:
        repo, _, asset = (file.url or "").partition("/resolve/")
        if not re.fullmatch(r"[0-9a-f]{40}/.+", asset):
            return []
        if file.path == "line_cls.onnx" and repo == "https://huggingface.co/SWHL/RapidOCR":
            sources["orientation"] = repo
        elif match := re.fullmatch(rf"{variant}_(det|rec)\.(onnx|yml)", file.path):
            stage = match[1]
            if repo != f"https://huggingface.co/PaddlePaddle/{manifest.model_name}_{stage}_onnx":
                return []
            sources["detection" if stage == "det" else "recognition"] = repo
        else:
            return []
    # Both PaddlePaddle stages and the separately published orientation classifier.
    roles = ("detection", "recognition", "orientation")
    return [{"role": role, "source": sources[role]} for role in roles] if len(sources) == len(roles) else []


class Installation:
    def __init__(self, root: Path, manifest: Manifest, *, chosen: bool = False):
        self.root = root
        # The user chose this folder. It exists, or its drive is gone. Never create it again.
        self.chosen = chosen
        self.cancelled: Callable[[], bool] = lambda: False
        self.manifest = manifest
        self.base = root / manifest.key
        self.live = self.base / "installed"
        self.stage = self.base / "partial"
        self.lock = self.base / "lock"
        self.running = self.base / "running"
        self.error = self.base / "error"
        self._corrupt_receipt: str | None = None

    def _available(self) -> None:
        if self.chosen and not (self.root.is_absolute() and directory(self.root)):
            raise StoreError("location_missing")

    def _directory(self, path: Path) -> None:
        directory(path, create=True, private=not self.chosen)

    def _check_cancel(self) -> None:
        if self.cancelled() or not check(self.running):
            raise StoreError("cancelled")

    def _stamp(self, container: Path, *, verify: bool, installing: bool = False) -> str:
        """Inventory exact names and record a cheap change detector, never a trust anchor."""
        folder = container / "files"
        if not directory(folder):
            raise StoreError("model_missing")
        entries: dict[Path, set[str]] = {}
        digest = hashlib.sha256()
        for file in self.manifest.files:
            path = folder / file.path
            if not directory(path.parent):
                raise StoreError("model_missing")
            child = path
            while child != folder:
                entries.setdefault(child.parent, set()).add(child.name)
                child = child.parent
            info = check(path)
            if not info or info.st_size != file.size:
                raise StoreError("size_mismatch")
            if verify:
                sha = hashlib.sha256()
                with path.open("rb") as handle:
                    while block := handle.read(CHUNK):
                        if installing:
                            self._check_cancel()
                        elif self.cancelled():
                            raise StoreError("cancelled")
                        sha.update(block)
                if sha.hexdigest() != file.sha256:
                    if container == self.stage:
                        remove(path)
                    raise StoreError("checksum_mismatch")
            digest.update(f"{file.path}:{info.st_size}:{info.st_mtime_ns}:{info.st_ino}\n".encode())
        for parent, names in entries.items():
            if {p.name for p in parent.iterdir()} != names:
                raise StoreError("unsafe_path")
        return digest.hexdigest()

    def _installed(self, *, verify: bool = False) -> bool:
        if not directory(self.live):
            return False
        receipt = read_marker(self.live / "receipt")
        if not receipt or not verify and receipt == self._corrupt_receipt:
            return False
        try:
            matches = receipt == self._stamp(self.live, verify=verify)
        except StoreError as exc:
            if str(exc) == "checksum_mismatch":
                self._corrupt_receipt = receipt
            elif str(exc) not in {"model_missing", "size_mismatch"}:
                raise
            return False
        if verify and matches:
            self._corrupt_receipt = None
        return matches

    def verify(self, cancelled: Callable[[], bool]) -> str:
        """Hash the installed files whatever their receipt says, and return the receipt they deserve."""
        self.cancelled = cancelled
        return self._stamp(self.live, verify=True)

    def approve(self, receipt: str) -> None:
        if read_marker(self.live / "receipt") != receipt:
            write_marker(self.live / "receipt", receipt)

    def clear_installed(self) -> None:
        self._clear(self.live)

    def ready(self) -> bool:
        try:
            return self._installed()
        except (OSError, StoreError):
            return False

    def resolve(self) -> Path:
        try:
            if self._installed(verify=True):
                return self.live / "files"
        except (OSError, StoreError):
            pass
        raise FileNotFoundError("model_missing")

    def _partial_bytes(self) -> int:
        total = 0
        for file in self.manifest.files:
            path = self.stage / "files" / file.path
            if directory(path.parent) and (info := check(path)):
                total += min(info.st_size, file.size)
        return total

    def status(self) -> dict[str, Any]:
        m = self.manifest
        size, state, error = 0, "missing", None
        try:
            self._available()
            if self._installed():
                size, state = m.size, "ready"
            elif directory(self.base):
                size = self._partial_bytes()
                if locked(self.lock):
                    state = "downloading"
                elif (code := read_marker(self.error)) in ERRORS:
                    state, error = "failed", code
                elif directory(self.live):
                    state, error = "failed", "checksum_mismatch"
                elif directory(self.stage):
                    state = "paused"
        except StoreError as exc:
            state, error = "failed", str(exc)
        except OSError as exc:
            state, error = "failed", io_code(exc)
        result: dict[str, Any] = {
            "task": m.task,
            "modelName": m.model_name,
            "revision": m.revision,
            "source": m.source,
            "license": m.license,
            "requiresAcceptance": m.requires_acceptance,
            "downloadable": m.downloadable,
            "bytes": m.size,
            "downloadedBytes": size,
            "ready": state == "ready",
            "status": state,
            "error": error,
        }
        if sources := _display_sources(m):
            result["sources"] = sources
        return result

    def cancel(self) -> None:
        if directory(self.base) and locked(self.lock):
            remove(self.running)

    def _clear(self, container: Path) -> None:
        if not directory(container):
            return
        folder = container / "files"
        parents = {folder}
        paths = [folder / file.path for file in self.manifest.files]
        # Validate before deleting. Only remove declared files and empty parents.
        for path in paths:
            if directory(path.parent):
                check(path)
                parent = path.parent
                while parent != folder:
                    parents.add(parent)
                    parent = parent.parent
        remove(container / "receipt")
        for path in paths:
            if directory(path.parent):
                remove(path)
        for parent in sorted(parents, key=lambda p: len(p.parts), reverse=True):
            if directory(parent):
                parent.rmdir()
        container.rmdir()

    def clean(self, *, remove_installed: bool = False) -> None:
        if directory(self.base):
            with exclusive(self.lock):
                self._clear(self.stage)
                if remove_installed:
                    self._clear(self.live)
                remove(self.error)
                remove(self.running)

    def _copy(
        self,
        stream: BinaryIO | HTTPResponse,
        path: Path,
        file: File,
        offset: int,
        done: int,
        progress: Progress | None,
    ) -> None:
        _space(path.parent, file.size - offset)
        read = stream.read1 if isinstance(stream, HTTPResponse) else stream.read
        with path.open("ab" if offset else "wb") as output:
            while offset < file.size:
                self._check_cancel()
                block = read(min(CHUNK, file.size - offset))
                if not block:
                    raise StoreError("size_mismatch")
                output.write(block)
                output.flush()  # status can be read by another process mid-transfer
                offset += len(block)
                if progress:
                    progress(done + offset, self.manifest.size)
            if stream.read(1):
                # An overlong response is invalid even if its prefix was correct.
                output.truncate(0)
                raise StoreError("size_mismatch")
            os.fsync(output.fileno())

    def _transfer(self, file: File, source: Path | None, done: int, progress: Progress | None) -> None:
        path = self.stage / "files" / file.path
        self._directory(path.parent)
        info = check(path)
        if source is not None:
            src = source / file.path
            if not directory(src.parent) or not (src_info := check(src)):
                raise StoreError("source_missing")
            if src_info.st_size != file.size:
                raise StoreError("size_mismatch")
            if info and path.samefile(src):
                raise StoreError("unsafe_path")
            with src.open("rb") as stream:
                self._copy(stream, path, file, 0, done, progress)
            return
        offset = info.st_size if info else 0
        if offset == file.size:
            return  # verified with the rest of the staged tree before publication
        if offset > file.size:
            remove(path)
            offset = 0
        try:
            with network.download(file, self.manifest.redirect_hosts, offset) as (
                response,
                start,
            ):
                self._copy(response, path, file, start, done, progress)
        except StoreError as exc:
            if str(exc) == "invalid_range" and offset:
                # A retry must be able to use a fresh GET on a non-resumable host.
                remove(path)
            raise

    def _install(self, source: Path | None, progress: Progress | None) -> None:
        installed = self._installed(verify=True)
        if installed and source is None:
            return
        m = self.manifest
        self._directory(self.stage)
        _space(self.base, m.size - self._partial_bytes() if source is None else m.size)
        done = 0
        for file in m.files:
            self._check_cancel()
            self._transfer(file, source, done, progress)
            done += file.size
        stamp = self._stamp(self.stage, verify=True, installing=True)
        self._check_cancel()
        if installed:
            # Explicit imports must still validate the supplied bytes. An identical
            # copy must not replace files possibly held by a running adapter.
            self._clear(self.stage)
            return
        write_marker(self.stage / "receipt", stamp)
        # Other versions have distinct directories. Publish the whole verified
        # set with one same-volume rename.
        self._clear(self.live)
        self.stage.rename(self.live)
        self._corrupt_receipt = None

    def install(
        self,
        *,
        accepted: bool = False,
        source: Path | None = None,
        progress: Progress | None = None,
        started: Callable[[], None] | None = None,
    ) -> None:
        if self.manifest.requires_acceptance and accepted is not True:
            raise StoreError("license_required")
        if source is None and not self.manifest.downloadable:
            raise StoreError("offline_only")
        self._available()
        self._directory(self.base)
        with exclusive(self.lock):
            remove(self.error)
            write_marker(self.running, "")
            try:
                if started:
                    started()
                self._install(source, progress)
            except (OSError, StoreError) as exc:
                code = str(exc) if isinstance(exc, StoreError) else io_code(exc)
                if code in ERRORS:
                    with suppress(OSError, StoreError):
                        write_marker(self.error, code)
                raise StoreError(code) from None
            finally:
                remove(self.running)


class Store:
    def __init__(self, root: Path, manifests: tuple[Manifest, ...], *, chosen: bool = False):
        self.models = {(m.task, m.model_name): Installation(root, m, chosen=chosen) for m in manifests}

    def find(self, task: str, name: str, revision: str | None = None) -> Installation:
        item = self.models.get((task, name))
        if item is None or revision is not None and revision != item.manifest.revision:
            raise StoreError("unknown_model")
        return item

    def ready(self, spec: "ModelSpec") -> bool:
        try:
            return self.find(spec.task, spec.model_name, spec.revision).ready()
        except StoreError:
            return False

    def resolve(self, spec: "ModelSpec") -> Path:
        try:
            return self.find(spec.task, spec.model_name, spec.revision).resolve()
        except StoreError:
            raise FileNotFoundError("model_missing") from None
