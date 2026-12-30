import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import freeze_support
from pathlib import Path


@contextmanager
def instance_lock(home: Path) -> Iterator[None]:
    home.mkdir(parents=True, exist_ok=True)
    with (home / "service.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Cannot acquire service lock. Check for another instance.") from None
        yield  # Closing the handle also releases the OS lock on abnormal exit.


def main() -> None:
    import uvicorn

    from .config import Settings
    from .main import create_app

    try:
        settings = Settings.from_env()
    except ValueError:
        raise SystemExit("Invalid MyPhotoMap AI settings. Check token, URL, home, device and limits.") from None
    os.environ.pop("PHOTOMAP_AI_TOKEN", None)
    # Creating the store also completes or takes back a move that was cut off. That needs the lock as well.
    app = create_app(settings)
    with instance_lock(settings.home):
        uvicorn.run(
            app,
            host="127.0.0.1",
            port=settings.port,
            workers=1,
            proxy_headers=False,
            access_log=False,
            log_level="critical",
            server_header=False,
            ws="none",
            limit_concurrency=32,
            timeout_keep_alive=5,
            timeout_graceful_shutdown=5,
        )


if __name__ == "__main__":
    freeze_support()
    main()
