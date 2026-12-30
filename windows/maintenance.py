"""Run from the extracted offline kit, or from the small copy of it that uninstalls.

Only an uninstall with --models removes anything in PHOTOMAP_AI_HOME or the models folder.
"""

import argparse
import json
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

from packages import (
    HERE,
    Stranger,
    clear,
    contents,
    include,
    move_new,
    owned,
    patiently,
    plain,
    seal,
    space,
    verify,
)

PAYLOAD = HERE.parent
MARKER = b"MyPhotoMap AI Windows x64 v1\n"
VERSIONS = ("current", "previous", ".rollback")
OWN = ("sources.json", "contents.json")


def probe(folder):
    with tempfile.TemporaryDirectory(dir=folder.parent) as home:
        env = dict(os.environ, PHOTOMAP_AI_HOME=home, PHOTOMAP_AI_DEVICE="cpu")
        env.pop("PHOTOMAP_AI_TOKEN", None)
        env.pop("PHOTOMAP_AI_URL", None)
        subprocess.run(
            [folder / "runtime/python.exe", "-B", "-m", "host", "probe"],
            cwd=folder,
            env=env,
            timeout=90,
            check=True,
        )


def checked_tree(path):
    if path.exists() or path.is_symlink() or path.is_junction():
        verify(path)
        return True
    return False


def activate(root, stage):
    current = root / "current"
    previous = root / "previous"
    # Preserve a working active copy until the new payload has passed its probe.
    if current.exists():
        if previous.exists():
            shutil.rmtree(previous)
        current.rename(previous)
    try:
        move_new(stage, current)
    except OSError:
        if previous.exists():
            previous.rename(current)
        raise


def settings():
    return Path(os.environ.get("PHOTOMAP_AI_HOME", Path(os.environ["LOCALAPPDATA"]) / "MyPhotoMap-AI"))


def place_uninstaller(root, payload, tmp):
    """The setup program with just enough of the runtime to uninstall, whatever version is active."""
    runtime = payload / "runtime"
    stage = tmp / "uninstall"
    shutil.copytree(
        runtime,
        stage / "files/runtime",
        ignore=lambda folder, names: {"lib", "cpu"} if Path(folder) == runtime else (),
    )
    shutil.copyfile(payload.parent / "Setup.exe", stage / "Uninstall.exe")
    seal(stage)
    target = root / "uninstall"
    if target.exists():
        owned(target)
        patiently(lambda: target.rename(tmp / "replaced"))
    move_new(stage, target)


def unfinished(path):
    """A component that host.py was unpacking when it was killed. It has no list of its files yet,
    so everything in it must be something that host.py writes there."""
    if not re.fullmatch(r"tmp[a-z0-9_]{8}", path.name) or not path.is_dir():
        return False
    try:
        names = [p.relative_to(path).as_posix().partition("/") for p in contents(path)]
        return all(top == "profile" and (name in OWN or include(name)) for top, _, name in names)
    except ValueError:  # a link or an odd name
        return False


def uninstall(root, home, models):
    """Returns the model folders that keep other files. Can be repeated after a failure."""
    managed = [root / name for name in VERSIONS if (root / name).exists()]
    incomplete = []
    components = root / "components"
    if components.exists():
        for p in plain(components).iterdir():
            if re.fullmatch(r"(cuda|directml)-[a-f0-9]{16}", p.name):
                managed.append(p)
            elif re.fullmatch(r"downloads-(cuda|directml)-[a-f0-9]{16}", p.name):
                list(contents(p))  # refuses links
                incomplete.append(p)
            elif unfinished(p):
                incomplete.append(p)
    uninstaller = root / "uninstall"
    # Check everything before the first deletion.
    trees = [(p, owned(p)) for p in managed]
    if uninstaller.exists():
        owned(uninstaller)
    kept = []
    if models:
        from mpm_ai.model_store import removal

        kept = removal.erase(home)
    for p in incomplete:
        patiently(lambda p=p: shutil.rmtree(p))
    for p, files in trees:
        clear(p, files)
    if components.exists() and not any(components.iterdir()):
        components.rmdir()
    if models:
        removal.forget(home)
    return kept


def maintain(root, action, payload=PAYLOAD, models=False):
    if not root.is_absolute() or root.name != "MyPhotoMap-AI":
        raise ValueError("Invalid target")
    home = settings()
    if root.resolve().is_relative_to(home.resolve()) or home.resolve().is_relative_to(root.resolve()):
        raise ValueError("Settings and install folders must be separate")
    owner = root / ".installation"
    if action == "install":
        root.mkdir(parents=True, exist_ok=True)
    if action == "uninstall" and not os.path.lexists(root):
        return []
    plain(root)
    if not os.path.lexists(owner):
        # An uninstall keeps the folder for the user's own files, and an older kit keeps the uninstaller.
        # Neither stands in the way of a new installation.
        vacant = not any(os.path.lexists(root / name) for name in VERSIONS)
        if action == "install" and vacant or action == "uninstall" and (root / "uninstall/contents.json").is_file():
            owner.write_bytes(MARKER)
        elif action == "uninstall" and vacant:
            return []  # Nothing of ours is left, as after an uninstall that could not remove the empty folder.
    with plain(owner).open("r+b") as handle:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        if handle.read() != MARKER:
            raise ValueError("Unknown install location")
        if action == "uninstall":
            kept = uninstall(root, home, models)
        else:
            _maintain(root, action, payload)
            return []
    patiently(owner.unlink)
    # Everything that Windows could start is gone, so the entry has to go as well. A folder that is open
    # somewhere may stay behind. The window names it, and the next installation uses it again.
    with suppress(OSError):
        uninstaller = root / "uninstall"
        if uninstaller.exists():
            clear(uninstaller, owned(uninstaller))
        if not any(root.iterdir()):
            patiently(root.rmdir)
    return kept


def _maintain(root, action, payload):
    current, previous = root / "current", root / "previous"
    swap = root / ".rollback"
    if checked_tree(swap):
        # Interrupted rollback before/after the activation rename.
        swap.rename(previous if current.exists() else current)
    has_previous = checked_tree(previous)
    if not checked_tree(current) and has_previous:
        previous.rename(current)
        has_previous = False
    if action == "install":
        verify(payload)
        space(root, sum(p.stat().st_size for p in payload.rglob("*") if p.is_file()))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = shutil.copytree(payload, Path(tmp) / "candidate")
            verify(stage)
            probe(stage)
            place_uninstaller(root, payload, Path(tmp))
            activate(root, stage)
        return
    if action == "rollback":
        if not has_previous:
            raise ValueError("No previous installation")
        probe(previous)
        if not (root / "uninstall").exists():  # Installed by a version without one.
            verify(payload)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                place_uninstaller(root, payload, Path(tmp))
        current.rename(swap)
        try:
            previous.rename(current)
        except OSError:
            swap.rename(current)
            raise
        swap.rename(previous)
        return
    raise ValueError("Unknown action")


def failure(error):
    """What stopped an uninstall, for the window. Local paths never leave this computer."""
    if isinstance(error, Stranger):
        return {"detail": "unknown_file", "path": str(error.path)}
    if isinstance(error, OSError):
        code = "in_use" if isinstance(error, PermissionError) else "io_error"
        return {"detail": code, "path": str(error.filename or "")}
    return {"detail": str(error) if type(error).__name__ == "StoreError" else "io_error"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["install", "rollback", "uninstall", "survey"])
    parser.add_argument("root", type=Path)
    parser.add_argument("--models", action="store_true", help="also delete the models and settings on uninstall")
    args = parser.parse_args()
    if args.action == "survey":
        from mpm_ai.model_store import removal

        found = removal.survey(settings())
        print(json.dumps({"path": str(found.path), "bytes": found.bytes, "problem": found.problem}))
        sys.exit()
    try:
        try:
            kept = maintain(args.root, args.action, models=args.models)
            if args.action == "uninstall":
                print(json.dumps({"kept": [str(p) for p in kept]}))
        except Exception as error:
            if args.action == "uninstall":
                print(json.dumps(failure(error)))
            raise
    except OSError as error:
        sys.exit(28 if error.errno == 28 else 2)
    except subprocess.SubprocessError:
        sys.exit(3)
    except (ValueError, KeyError):
        sys.exit(4)
    except Exception:  # the model store's own error
        sys.exit(2)
