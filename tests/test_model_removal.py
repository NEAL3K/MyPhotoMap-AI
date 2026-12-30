"""What uninstalling deletes with the models, and what it must leave alone."""

import sys
from pathlib import Path
from typing import Any

import pytest
from test_model_location import chosen, home, install, listing, ready  # noqa: F401

from mpm_ai.model_store import StoreError, open_home
from mpm_ai.model_store.location import relocate
from mpm_ai.model_store.removal import erase, forget, survey


def contents(folder: Path) -> dict[Path, tuple[int, bytes]]:
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.rglob("*") if p.is_file()}


@pytest.fixture
def models(home: Path, chosen: Path, tmp_path: Path) -> Path:  # noqa: F811
    install(home, tmp_path)
    install(home, tmp_path, "two")
    relocate(home, chosen)
    (home / "device").write_text("cpu")
    return chosen / "MyPhotoMap-AI" / "models"


def test_only_our_own_files_are_deleted(home: Path, models: Path, tmp_path: Path) -> None:  # noqa: F811
    one, two = (open_home(home).find("ocr", name) for name in ("one", "two"))
    (one.live / "files" / "notes.txt").write_bytes(b"mine")
    changed = two.live / "files" / "rec.onnx"
    changed.write_bytes(b"READ" * 7)
    (models / "photos").mkdir()
    (models / "photos" / "photo.jpg").write_bytes(b"mine")
    keep = {one.live / "files" / "notes.txt", changed, models / "photos" / "photo.jpg"}
    if sys.platform == "win32":
        import _winapi

        outside = tmp_path / "outside"
        (outside / "det").mkdir(parents=True)
        (outside / "det" / "model.onnx").write_bytes(b"detect" * 9)  # even a file that matches
        for link in (models / "link", two.stage / "files"):
            link.parent.mkdir(exist_ok=True)
            _winapi.CreateJunction(str(outside), str(link))
        keep |= {outside / "det" / "model.onnx"}
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in keep}

    assert erase(home) == [models]
    forget(home)
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in keep}
    assert not (one.live / "files" / "rec.onnx").exists() and not (two.live / "files" / "det").exists()
    assert not home.exists()


def test_parent_folder_with_other_files_stays(home: Path, models: Path) -> None:  # noqa: F811
    project = models.parent
    (project / ".git").mkdir()
    (project / ".git" / "HEAD").write_bytes(b"ref")
    (project / "README.md").write_bytes(b"mine")
    before = contents(project / ".git") | {project / "README.md": contents(project)[project / "README.md"]}
    assert survey(home).bytes == 2 * (54 + 28)
    assert erase(home) == []
    forget(home)
    assert contents(project) == before and listing(project) == {".git", ".git/HEAD", "README.md"}
    assert not home.exists()


def test_missing_folder_deletes_nothing(home: Path, models: Path, chosen: Path) -> None:  # noqa: F811
    models.parent.rename(chosen / "unplugged")
    before = contents(chosen), contents(home)
    found = survey(home)
    assert (found.path, found.bytes, found.problem) == (models, 0, "location_missing")
    with pytest.raises(StoreError, match="location_missing"):
        erase(home)
    assert (contents(chosen), contents(home)) == before


def test_folder_of_an_interrupted_move_is_named(
    home: Path,  # noqa: F811
    chosen: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install(home, tmp_path)

    def unplug(*_: Any) -> None:
        chosen.rename(tmp_path / "unplugged")
        raise OSError("unplugged")

    monkeypatch.setattr("mpm_ai.model_store.location._commit", unplug)
    with pytest.raises(OSError, match="unplugged"):
        relocate(home, chosen)
    before = contents(tmp_path / "unplugged")
    assert before and erase(home) == [chosen / "MyPhotoMap-AI" / "models"]
    assert contents(tmp_path / "unplugged") == before and not (home / "models").exists()


def test_looking_changes_nothing(home: Path, models: Path, tmp_path: Path) -> None:  # noqa: F811
    # The window looks before the user decides. Cancelling must leave everything as it was.
    before, names = contents(tmp_path), listing(tmp_path)
    assert survey(home).path == models
    assert contents(tmp_path) == before and listing(tmp_path) == names and ready(home) == ["one", "two"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing rules")
def test_interrupted_removal_goes_on(home: Path, models: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr("mpm_ai.model_store.location.time.sleep", lambda _: None)
    held = open_home(home).find("ocr", "two").live / "files" / "rec.onnx"
    with held.open("rb"), pytest.raises(PermissionError) as error:
        erase(home)
    assert error.value.filename == str(held)
    left = survey(home)
    assert (left.path, left.bytes, left.problem) == (models, 28, None)
    assert erase(home) == [] and not models.parent.exists()
