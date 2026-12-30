"""Shared build/runtime policy. Only pinned wheels from the release lock may be installed."""

import hashlib
import json
import shutil
import ssl
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "wheels.lock.json").read_text("utf-8"))
PYTHON = {
    "url": "https://www.python.org/ftp/python/3.13.17/python-3.13.17-embed-amd64.zip",
    "size": 11441267,
    "sha256": "9e35319bffedab8b36ad44d8f377cb4f1733bcec257a0b6d04d94f01486ddb38",
}
ROSLYN = {
    "url": "https://api.nuget.org/v3-flatcontainer/microsoft.net.compilers.toolset/4.14.0/"
    "microsoft.net.compilers.toolset.4.14.0.nupkg",
    "size": 21771766,
    "sha256": "941a9cf3ea618d88d01a3dd6b1a45a06bcf07716a9f81ce4031caa3edd24a845",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile_name(device):
    items = {k: v for k, v in LOCK.items() if v["group"] == device}
    data = json.dumps(items, sort_keys=True).encode()
    return f"{device}-{hashlib.sha256(data).hexdigest()[:16]}"


def space(path, size):
    if shutil.disk_usage(path).free < size + 32 * 1024 * 1024:
        raise OSError(28, "Insufficient space")


def patiently(operation):
    # Antivirus or a program that is just ending may hold a file for a moment.
    for _ in range(40):
        try:
            return operation()
        except PermissionError:
            time.sleep(0.25)
    return operation()


def move_new(stage, target):
    return patiently(lambda: stage.rename(target))


def checked(path, item):
    if path.stat().st_size != item["size"] or digest(path) != item["sha256"]:
        raise ValueError("Checksum mismatch: " + path.name)
    return path


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def obtain(item, cache, offline=False, progress=None):
    url = item["url"]
    if item not in (PYTHON, ROSLYN) and not url.startswith("https://files.pythonhosted.org/packages/"):
        raise ValueError("Unexpected wheel source")
    path = cache / url.rsplit("/", 1)[1]
    if offline or path.exists():
        return checked(path, item)
    space(cache, item["size"])
    client = urllib.request.build_opener(NoRedirect, urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        part = Path(tmp) / "partial"
        with client.open(url, timeout=45) as source, part.open("xb") as out:
            if int(source.headers["Content-Length"]) != item["size"]:
                raise ValueError("Wrong download length")
            while block := source.read(1024 * 1024):
                if out.tell() + len(block) > item["size"]:
                    raise ValueError("Oversized download")
                out.write(block)
                if progress:
                    progress(out.tell())
        checked(part, item).replace(path)
    return path


def is_notice(path):
    if path.name.lower().startswith(("license", "licence", "copying", "thirdparty", "notice", "model_license")) or (
        path.stem.lower().endswith("_license")
    ):
        return path.suffix.lower() in {"", ".md", ".txt", ".apache", ".bsd", ".rst", ".eigen"}
    return False


def include(name):
    # Allow runtime code/native libraries and notices. No arbitrary package data.
    path = Path(name)
    lower = name.lower()
    if path.anchor or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Invalid wheel path")
    # The still-image service does not use OpenCV's optional FFmpeg video plugin.
    if path.match("opencv_videoio_ffmpeg*.dll"):
        return False
    if path.suffix.lower() in {".py", ".pyd", ".dll"}:
        return not set(lower.split("/")) & {"test", "tests", "datasets"}
    return is_notice(path) or (".dist-info/" in lower and path.name in {"METADATA", "WHEEL"})


def unpack(wheel, dest):
    with zipfile.ZipFile(wheel) as archive:
        entries = [x for x in archive.infolist() if not x.is_dir() and include(x.filename)]
        space(dest, sum(x.file_size for x in entries))
        for entry in entries:
            path = dest / entry.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, path.open("xb") as out:
                shutil.copyfileobj(source, out)
        return [entry.filename for entry in entries]


def plain(path):
    # Never follow a symlink, junction, mount point or other reparse point.
    if getattr(path.lstat(), "st_file_attributes", 0) & 0x400 or path.is_symlink():
        raise Stranger(path)
    return path


def contents(root):
    """Every file below. Refuses links."""
    plain(root)
    for directory, folders, files in root.walk(on_error=raise_error):
        for name in folders:
            plain(directory / name)
        for name in files:
            yield plain(directory / name)


def inventory(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in contents(root)}


def raise_error(error):
    raise error


def seal(root):
    data = json.dumps(inventory(root), sort_keys=True).encode("utf-8")
    (root / "contents.json").write_bytes(data)


class Stranger(ValueError):
    """A link, or a changed or unknown file. No folder that contains one is deleted."""

    def __init__(self, path):
        super().__init__("Unrecognized or modified files")
        self.path = path


def owned(root):
    """The files still there, all of them ours. Some may be gone after an interrupted removal."""
    actual = inventory(root)
    listed = json.loads((root / "contents.json").read_bytes()) if actual.pop("contents.json", None) else {}
    for name, sha in actual.items():
        if listed.get(name) != sha:
            raise Stranger(root / name)
    return list(actual)


def clear(root, files):
    """Delete the files before their list, so that an interrupted removal can go on."""
    for name in files:
        patiently((root / name).unlink)
    patiently(lambda: (root / "contents.json").unlink(missing_ok=True))
    for folder, _, _ in root.walk(top_down=False):
        patiently(folder.rmdir)


def verify(root):
    actual = inventory(root)
    del actual["contents.json"]
    if actual != json.loads((root / "contents.json").read_bytes()):
        raise ValueError("Unrecognized or modified files")
