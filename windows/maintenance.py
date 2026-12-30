"""Run from the extracted offline kit. Never remove anything in PHOTOMAP_AI_HOME."""

import argparse
import msvcrt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from packages import HERE, inventory, move_new, plain, space, verify

PAYLOAD = HERE.parent
MARKER = b"MyPhotoMap AI Windows x64 v1\n"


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


def maintain(root, action, payload=PAYLOAD):
    if not root.is_absolute() or root.name != "MyPhotoMap-AI":
        raise ValueError("Invalid target")
    home = Path(os.environ.get("PHOTOMAP_AI_HOME", Path(os.environ["LOCALAPPDATA"]) / "MyPhotoMap-AI"))
    if root.resolve().is_relative_to(home.resolve()) or home.resolve().is_relative_to(root.resolve()):
        raise ValueError("Settings and install folders must be separate")
    owner = root / ".installation"
    if action == "install" and not root.exists():
        root.mkdir(parents=True)
        with owner.open("xb") as f:
            f.write(MARKER)
    plain(root)
    with plain(owner).open("r+b") as handle:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        if handle.read() != MARKER:
            raise ValueError("Unknown install location")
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
                activate(root, stage)
            return
        if action == "rollback":
            if not has_previous:
                raise ValueError("No previous installation")
            probe(previous)
            current.rename(swap)
            try:
                previous.rename(current)
            except OSError:
                swap.rename(current)
                raise
            swap.rename(previous)
            return
        if action != "uninstall":
            raise ValueError("Unknown action")
        managed = [p for p in (current, previous) if p.exists()]
        components = root / "components"
        if components.exists():
            for p in plain(components).iterdir():
                if re.fullmatch(r"(cuda|directml)-[a-f0-9]{16}", p.name):
                    verify(p)
                    managed.append(p)
                elif re.fullmatch(r"downloads-(cuda|directml)-[a-f0-9]{16}", p.name):
                    inventory(p)  # refuses links
                    managed.append(p)
        for p in managed:
            shutil.rmtree(p)
        if components.exists() and not any(components.iterdir()):
            components.rmdir()
    owner.unlink()
    if not any(root.iterdir()):
        root.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["install", "rollback", "uninstall"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        maintain(args.root, args.action)
    except OSError as error:
        sys.exit(28 if error.errno == 28 else 2)
    except subprocess.SubprocessError:
        sys.exit(3)
    except (ValueError, KeyError):
        sys.exit(4)
