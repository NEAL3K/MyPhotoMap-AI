"""Machine-readable model installer. See CONTRACT.md for the JSON Lines API."""

import argparse
import json
import os
from pathlib import Path
from threading import Event, Thread

from . import StoreError, create_store, open_home
from .location import Unknown, choose, current, relocate
from .store import io_code


def _home() -> Path:
    if home := os.getenv("PHOTOMAP_AI_HOME"):
        return Path(home)
    if local := os.getenv("LOCALAPPDATA"):
        return Path(local) / "MyPhotoMap-AI"
    raise StoreError("root_required")


def _closed() -> Event:
    """Set when stdin closes, so that a window that goes away also cancels its move."""
    event = Event()

    def watch() -> None:
        try:
            os.read(0, 1)
        except OSError:
            pass
        event.set()

    Thread(target=watch, daemon=True).start()
    return event


def _emit(value: object) -> None:
    print(json.dumps(value, separators=(",", ":")), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mpm_ai.model_store")
    parser.add_argument("--root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    for name in ("status", "download", "import", "verify", "cancel", "clean"):
        command = commands.add_parser(name)
        command.add_argument("task")
        command.add_argument("modelName")
        if name == "import":
            command.add_argument("source", type=Path)
        if name in ("download", "import"):
            command.add_argument("--accept-license", action="store_true")
        if name == "clean":
            command.add_argument(
                "--remove",
                action="store_true",
                help="also remove the installed revision",
            )
    move = commands.add_parser("relocate", help="move the models into MyPhotoMap-AI/models inside FOLDER")
    move.add_argument("folder", type=Path)
    move.add_argument("--avoid", type=Path, action="append", default=[], help="folder that must not be used")
    move.add_argument("--check", action="store_true", help="only check whether FOLDER can be used")
    move.add_argument("--supervised", action="store_true", help="cancel when stdin closes")
    args = parser.parse_args(argv)
    if args.command == "relocate" and args.root:
        parser.error("relocate changes the default location")
    try:
        last = 0

        def progress(done: int, total: int) -> None:
            nonlocal last
            # A pipe to the installer should not receive a line per TLS record.
            if done == total or done - last >= 1024 * 1024:
                _emit({"downloadedBytes": done, "bytes": total})
                last = done

        if args.command == "relocate" and args.check:
            _emit({"path": str(choose(_home(), args.folder, avoid=args.avoid)[1])})
            return 0
        if args.command == "relocate":
            cancelled = _closed().is_set if args.supervised else lambda: False
            leftover = relocate(_home(), args.folder, avoid=args.avoid, progress=progress, cancelled=cancelled)
            _emit({"path": str(current(_home())[0]), "leftover": leftover})
            return 0
        store = create_store(args.root) if args.root else open_home(_home())
        if args.command == "list":
            _emit({"models": [m.status() for m in store.models.values()]})
            return 0
        item = store.find(args.task, args.modelName)
        if args.command in ("download", "import"):
            item.install(
                source=getattr(args, "source", None),
                accepted=args.accept_license,
                progress=progress,
            )
        elif args.command == "verify":
            try:
                item.resolve()
            except FileNotFoundError:
                raise StoreError("verification_failed") from None
        elif args.command == "clean":
            item.clean(remove_installed=args.remove)
        elif args.command == "cancel":
            item.cancel()
        _emit(item.status())
        return 0
    except KeyboardInterrupt:
        _emit({"detail": "cancelled"})
        return 130
    except (StoreError, OSError) as exc:
        detail = {"detail": str(exc) if isinstance(exc, StoreError) else io_code(exc)}
        if isinstance(exc, Unknown):
            detail["name"] = exc.name
        _emit(detail)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
