"""Machine-readable model installer. See CONTRACT.md for the JSON Lines API."""

import argparse
import json
import os
from pathlib import Path

from . import StoreError, create_store
from .store import io_code


def _default_root() -> Path:
    if home := os.getenv("PHOTOMAP_AI_HOME"):
        return Path(home) / "models"
    if local := os.getenv("LOCALAPPDATA"):
        return Path(local) / "MyPhotoMap-AI" / "models"
    raise StoreError("root_required")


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
    args = parser.parse_args(argv)
    try:
        store = create_store(args.root or _default_root())
        if args.command == "list":
            _emit({"models": [m.status() for m in store.models.values()]})
            return 0
        item = store.find(args.task, args.modelName)
        if args.command in ("download", "import"):
            last = 0

            def progress(done: int, total: int) -> None:
                nonlocal last
                # A pipe to the installer should not receive a line per TLS record.
                if done == total or done - last >= 1024 * 1024:
                    _emit({"downloadedBytes": done, "bytes": total})
                    last = done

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
        _emit({"detail": str(exc) if isinstance(exc, StoreError) else io_code(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
