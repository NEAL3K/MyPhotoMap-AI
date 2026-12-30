"""HTTPS downloads from administrator-installed pins. No proxies, cookies or auth."""

from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException, HTTPResponse, HTTPSConnection
from socket import gaierror
from ssl import SSLError
from urllib.parse import urljoin, urlsplit

from .manifest import File, StoreError, host


@contextmanager
def download(file: File, redirects: frozenset[str], offset: int) -> Iterator[tuple[HTTPResponse, int]]:
    if not file.url:
        raise StoreError("offline_only")
    url = file.url
    allowed = redirects | {host(url)}
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    for _ in range(6):
        try:
            domain = host(url, redirect=True)
            if domain not in allowed:
                raise StoreError("unsafe_redirect")
            parts = urlsplit(url)
        except (ValueError, StoreError):
            raise StoreError("unsafe_redirect") from None
        target = parts.path or "/"
        if parts.query:
            target += "?" + parts.query
        conn = HTTPSConnection(domain, timeout=20)
        try:
            conn.request("GET", target, headers=headers)
            with conn.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader("Location")
                    if not location:
                        raise StoreError("unsafe_redirect")
                    try:
                        url = urljoin(url, location)
                    except ValueError:
                        raise StoreError("unsafe_redirect") from None
                    continue
                if response.status == 200:
                    # A server ignoring Range must replace the partial, never append.
                    offset = 0
                elif response.status == 206:
                    expected = f"bytes {offset}-{file.size - 1}/{file.size}"
                    if not offset or response.getheader("Content-Range") != expected:
                        raise StoreError("invalid_range")
                elif response.status == 416:
                    raise StoreError("invalid_range")
                else:
                    raise StoreError("download_failed")
                length = response.getheader("Content-Length")
                if length is not None and length != str(file.size - offset):
                    raise StoreError("size_mismatch")
                if response.getheader("Content-Encoding", "identity") != "identity":
                    raise StoreError("download_failed")
                yield response, offset
                return
        except (HTTPException, gaierror, SSLError, TimeoutError, ConnectionError):
            raise StoreError("download_failed") from None
        finally:
            conn.close()
    raise StoreError("unsafe_redirect")
