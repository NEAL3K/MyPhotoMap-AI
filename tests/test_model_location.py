"""Where models go when the folder changes, what gets deleted, and how a failed move is taken back."""

import hashlib
import json
import os
import sys
from pathlib import Path
from threading import Timer
from typing import Any
from unittest.mock import Mock

import pytest

from mpm_ai.__main__ import instance_lock
from mpm_ai.model_store import StoreError, location, manifest, network, open_home
from mpm_ai.model_store.__main__ import main
from mpm_ai.model_store.location import relocate, settle
from mpm_ai.model_store.store import Installation

PARTS = {"det/model.onnx": b"detect" * 9, "rec.onnx": b"read" * 7}


def entry(name: str) -> dict[str, Any]:
    return {
        "task": "ocr",
        "modelName": name,
        "revision": "r1",
        "source": "https://example.org/card",
        "license": "Test only",
        "requiresAcceptance": False,
        "files": [
            {
                "path": path,
                "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "url": f"https://example.org/{path}",
            }
            for path, data in PARTS.items()
        ],
    }


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "catalog"
    folder.mkdir()
    for name in ("one", "two"):
        (folder / f"{name}.json").write_text(json.dumps(entry(name)), "utf-8")
    monkeypatch.setattr(manifest, "CATALOG", folder)
    monkeypatch.setattr(network, "HTTPSConnection", Mock(side_effect=AssertionError("unexpected network")))
    result = tmp_path / "home"
    result.mkdir()
    (result / "token.dpapi").write_bytes(b"token")
    monkeypatch.setenv("PHOTOMAP_AI_HOME", str(result))
    return result


@pytest.fixture
def chosen(tmp_path: Path) -> Path:
    folder = tmp_path / "另一个盘"
    folder.mkdir()
    return folder


@pytest.fixture(params=[False, True], ids=["other drive", "same drive"])
def same_drive(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(location, "_one_drive", lambda a, b: request.param)
    return bool(request.param)


def install(home: Path, tmp_path: Path, name: str = "one") -> Installation:
    source = tmp_path / "files"
    for path, data in PARTS.items():
        (source / path).parent.mkdir(parents=True, exist_ok=True)
        (source / path).write_bytes(data)
    item = open_home(home).find("ocr", name)
    item.install(source=source)
    return item


def ready(home: Path) -> list[str]:
    return [name for (_, name), item in open_home(home).models.items() if item.ready()]


def listing(folder: Path) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*")}


def test_move_there_and_back(home: Path, chosen: Path, tmp_path: Path, same_drive: bool) -> None:
    install(home, tmp_path)
    install(home, tmp_path, "two")
    (home / "models" / open_home(home).find("ocr", "one").manifest.key / "partial").mkdir()
    (chosen / "photo.jpg").write_bytes(b"mine")
    seen: list[tuple[int, int]] = []
    assert not relocate(home, chosen, progress=lambda done, total: seen.append((done, total)))
    target = chosen / "MyPhotoMap-AI" / "models"
    assert location.current(home) == (target, True)
    assert ready(home) == ["one", "two"] and all(done <= total for done, total in seen)
    assert open_home(home).find("ocr", "one").resolve().is_relative_to(target)
    assert listing(home) == {"token.dpapi", "service.lock", "location"}

    (target.parent / "notes.txt").write_bytes(b"mine")
    assert not relocate(home, home)
    assert location.current(home) == (home / "models", False) and ready(home) == ["one", "two"]
    assert listing(chosen) == {"photo.jpg", "MyPhotoMap-AI", "MyPhotoMap-AI/notes.txt"}


def test_other_files_beside_the_models_stay(home: Path, chosen: Path, tmp_path: Path, same_drive: bool) -> None:
    install(home, tmp_path)
    relocate(home, chosen)
    other = chosen / "MyPhotoMap-AI" / "models" / "mine.txt"
    other.write_bytes(b"mine")
    assert relocate(home, home) and ready(home) == ["one"]
    assert listing(chosen) == {"MyPhotoMap-AI", "MyPhotoMap-AI/models", "MyPhotoMap-AI/models/mine.txt"}


@pytest.mark.parametrize("stage", ["cancel", "damaged", "full"])
def test_failed_copy_leaves_the_old_folder(
    home: Path, chosen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    monkeypatch.setattr(location, "_one_drive", lambda a, b: False)
    install(home, tmp_path)
    item = install(home, tmp_path, "two")
    (chosen / "photo.jpg").write_bytes(b"mine")
    copied: list[int] = []
    if stage == "damaged":
        path = item.live / "files" / "rec.onnx"
        info = path.stat()
        path.write_bytes(b"READ" * 7)  # same size and time, so only the hash can tell
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    if stage == "full":
        monkeypatch.setattr(location.shutil, "disk_usage", lambda _: Mock(free=10))  # type: ignore[attr-defined]
    before = {p: p.read_bytes() for p in (home / "models").rglob("*") if p.is_file()}
    with pytest.raises(StoreError, match={"cancel": "cancelled", "damaged": "checksum", "full": "disk_full"}[stage]):
        relocate(
            home,
            chosen,
            progress=lambda done, total: copied.append(done),
            cancelled=lambda: stage == "cancel" and bool(copied) and copied[-1] > 60,
        )
    assert listing(chosen) == {"photo.jpg"}
    assert location.current(home) == (home / "models", False) and ready(home) == ["one", "two"]
    assert before == {p: p.read_bytes() for p in (home / "models").rglob("*") if p.is_file()}
    assert not (home / location.JOURNAL).exists()


@pytest.mark.parametrize("committed", [False, True])
def test_power_failure(
    home: Path, chosen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_drive: bool, committed: bool
) -> None:
    install(home, tmp_path)
    install(home, tmp_path, "two")
    with monkeypatch.context() as crash:
        # Leave everything on disk as it is at that moment. Nothing gets the chance to clean up.
        if committed:
            crash.setattr(location, "_finish", Mock(side_effect=OSError("power")))
        else:
            crash.setattr(location, "_undo", lambda journal: None)
            crash.setattr(location, "remove", lambda path: None)
            crash.setattr(location, "_commit", Mock(side_effect=OSError("power")))
        if committed:
            relocate(home, chosen)
        else:
            with pytest.raises(OSError, match="power"):
                relocate(home, chosen)
        assert (home / location.JOURNAL).exists()
    settle(home)
    assert ready(home) == ["one", "two"] and not (home / location.JOURNAL).exists()
    if committed:
        assert location.current(home)[1] and not (home / "models").exists()
    else:
        assert location.current(home) == (home / "models", False) and listing(chosen) == set()


def test_move_is_taken_back_when_the_drive_returns(
    home: Path, chosen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_drive: bool
) -> None:
    install(home, tmp_path)
    install(home, tmp_path, "two")
    unplugged, other = tmp_path / "unplugged", tmp_path / "other"
    other.mkdir()

    def unplug(*_: Any) -> None:
        chosen.rename(unplugged)
        raise OSError("unplugged")

    with monkeypatch.context() as crash:
        crash.setattr(location, "_commit", unplug)
        with pytest.raises(OSError, match="unplugged"):
            relocate(home, chosen)
    settle(home)
    assert (home / location.JOURNAL).exists() and location.current(home) == (home / "models", False)
    # Using another folder meanwhile must not forget the first one, whether that move works or not.
    with pytest.raises(StoreError, match="cancelled"):
        relocate(home, other, cancelled=lambda: True)
    assert not relocate(home, other)
    assert ready(home) == ([] if same_drive else ["one", "two"])
    assert (home / location.JOURNAL).exists()
    unplugged.rename(chosen)
    settle(home)
    assert not (home / location.JOURNAL).exists() and listing(chosen) == set()
    relocate(home, home)
    assert ready(home) == ["one", "two"] and listing(other) == set()


def test_existing_folder_is_used_by_hash(home: Path, chosen: Path, tmp_path: Path) -> None:
    install(home, tmp_path)
    install(home, tmp_path, "two")
    relocate(home, chosen)
    target = chosen / "MyPhotoMap-AI" / "models"
    # Windows was installed again: no settings, and receipts that no longer match. One model got damaged.
    (home / "location").unlink()
    one, two = (open_home(home).find("ocr", n).manifest.key for n in ("one", "two"))
    (target / one / "installed" / "receipt").write_text("0" * 64, "ascii")
    (target / two / "installed" / "files" / "rec.onnx").write_bytes(b"READ" * 7)
    assert ready(home) == []
    relocate(home, chosen / "MyPhotoMap-AI")  # our folder itself does not nest another
    assert location.current(home) == (target, True) and ready(home) == ["one"]
    assert open_home(home).find("ocr", "two").status()["status"] == "failed"


def test_missing_folder_is_reported(
    home: Path, chosen: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    relocate(home, chosen)
    assert location.current(home)[1] and not list((chosen / "MyPhotoMap-AI" / "models").iterdir())
    install(home, tmp_path)
    (chosen / "MyPhotoMap-AI").rename(chosen / "unplugged")
    item = open_home(home).find("ocr", "one")
    assert (item.status()["status"], item.status()["error"]) == ("failed", "location_missing")
    assert main(["download", "ocr", "one"]) == 1
    assert json.loads(capsys.readouterr().out) == {"detail": "location_missing"}
    assert not (home / "models").exists() and listing(chosen) & {"MyPhotoMap-AI"} == set()
    # Choosing another folder works without the old one. The old models are not touched.
    relocate(home, home)
    assert ready(home) == []
    (chosen / "unplugged").rename(chosen / "MyPhotoMap-AI")
    relocate(home, chosen)
    assert ready(home) == ["one"]


def test_refused_folders(home: Path, chosen: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    item = install(home, tmp_path)
    program = tmp_path / "Programs" / "MyPhotoMap-AI"
    program.mkdir(parents=True)
    inside = home / "models" / "sub"
    inside.mkdir()
    for folder, code in (
        (program, "program_folder"),
        (inside, "inside_models"),
        (tmp_path / "gone", "location_missing"),
    ):
        with pytest.raises(StoreError, match=code):
            relocate(home, folder, avoid=[program])
    inside.rmdir()
    if sys.platform == "win32":
        with pytest.raises(StoreError, match="not_fixed_drive"):
            relocate(home, Path(r"\\server\share"))
        import _winapi

        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep").write_bytes(b"mine")
        for link in (chosen / "link", home / "models" / "link"):
            _winapi.CreateJunction(str(outside), str(link))
            with pytest.raises(StoreError, match="unsafe_path"):
                relocate(home, chosen / "link" if link.parent == chosen else chosen)
            link.rmdir()
        assert listing(outside) == {"keep"}
    stray = item.live / "files" / "stray.txt"
    stray.write_bytes(b"mine")
    with pytest.raises(StoreError, match="unknown_file") as error:
        relocate(home, chosen)
    assert isinstance(error.value, location.Unknown) and error.value.name == "stray.txt"
    stray.unlink()
    with instance_lock(home), pytest.raises(StoreError, match="service_running"):
        relocate(home, chosen)
    assert listing(chosen) == set() and ready(home) == ["one"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing rules")
def test_a_file_in_use_delays_the_move(home: Path, chosen: Path, tmp_path: Path, same_drive: bool) -> None:
    item = install(home, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    relocate(home, other)
    model = next((other / "MyPhotoMap-AI" / "models").rglob("rec.onnx"))
    # The window may be reading the setting, and a service that is ending may still have a model open.
    held = [(home / "location").open("rb"), model.open("rb")]
    for file in held:
        Timer(0.6, file.close).start()
    assert not relocate(home, chosen)
    assert ready(home) == [item.manifest.model_name] and not list(other.iterdir())
    assert listing(home) == {"token.dpapi", "service.lock", "location"}
