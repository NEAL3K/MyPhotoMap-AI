"""Only the installed application's manifests are trusted. Never load one from the cache."""

import hashlib
import json

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CATALOG = Path(__file__).parent.parent / "adapters" / "manifests"


class StoreError(Exception):
    """The message is a public error code, never an upstream error or local path."""


def _require(ok: bool) -> None:
    if not ok:
        raise StoreError("invalid_manifest")


def _text(value: Any) -> str:
    _require(isinstance(value, str) and bool(value.strip()) and value.isprintable())
    return value


def _host(value: str) -> str:
    # DNS names only. No wildcard, userinfo, IP literals, custom ports or local names.
    labels = value.split(".")
    _require(len(labels) >= 2 and labels[-1].isascii() and labels[-1].isalpha())
    for label in labels:
        _require(
            bool(re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label))
        )
    _require(labels[-1].lower() not in {"localhost", "local", "internal"})
    return value.lower()


def host(url: str, *, redirect: bool = False) -> str:
    _require(_text(url).isascii() and not any(ch in url for ch in " \\#"))
    parts = urlsplit(url)
    _require(parts.scheme == "https" and (redirect or "?" not in url))
    return _host(parts.netloc)


@dataclass(frozen=True)
class File:
    path: str
    size: int
    sha256: str
    url: str | None = None


@dataclass(frozen=True)
class Manifest:
    task: str
    model_name: str
    revision: str
    source: str
    license: str
    requires_acceptance: bool
    files: tuple[File, ...]
    redirect_hosts: frozenset[str]
    key: str

    @property
    def downloadable(self) -> bool:
        return all(file.url for file in self.files)

    @property
    def size(self) -> int:
        return sum(file.size for file in self.files)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    _require(len(result) == len(pairs))
    return result


def parse(raw: str) -> Manifest:
    """Validate all fields before filesystem or network access."""
    try:
        data = json.loads(raw, object_pairs_hook=_unique)
        _require(isinstance(data, dict))
        _require(data["task"] in ("clip", "ocr", "facial-recognition"))
        _require(type(data["requiresAcceptance"]) is bool)
        host(data["source"])
        redirects = data.get("redirectHosts", [])
        _require(isinstance(redirects, list))
        _require(isinstance(data["files"], list) and bool(data["files"]))
        files = []
        # Windows paths are case-insensitive. Reject file/directory collisions as well.
        names: set[str] = set()
        parents: dict[str, str] = {}
        for item in data["files"]:
            file = File(**item)
            parts = _text(file.path).split("/")
            for part in parts:
                _require(bool(re.fullmatch(r"[\w.-]+", part, re.ASCII)))
                _require(not part.endswith("."))
                _require(
                    not re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?", part)
                )
            name = file.path.lower()
            _require(name not in names and name not in parents)
            names.add(name)
            for i in range(1, len(parts)):
                parent = "/".join(parts[:i])
                _require(parent.lower() not in names)
                _require(parents.setdefault(parent.lower(), parent) == parent)
            _require(type(file.size) is int and 0 < file.size < 2**53)
            _require(bool(re.fullmatch("[0-9a-f]{64}", _text(file.sha256))))
            if file.url is not None:
                host(file.url)
            files.append(file)

        # The immutable cache identity includes license and file pins. Changing CDN
        # routing or JSON formatting should not invalidate an existing installation.
        identity = {
            k: v for k, v in data.items() if k not in ("redirectHosts", "files")
        }
        identity["files"] = sorted((f.path, f.size, f.sha256) for f in files)
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return Manifest(
            data["task"],
            _text(data["modelName"]),
            _text(data["revision"]),
            data["source"],
            _text(data["license"]),
            data["requiresAcceptance"],
            tuple(files),
            frozenset(_host(_text(h)) for h in redirects),
            key,
        )
    except (ValueError, KeyError, TypeError) as exc:
        raise StoreError("invalid_manifest") from exc


def catalog() -> tuple[Manifest, ...]:
    entries = tuple(
        parse(path.read_text("utf-8")) for path in sorted(CATALOG.glob("*.json"))
    )
    _require(len({(m.task, m.model_name) for m in entries}) == len(entries))
    return entries
