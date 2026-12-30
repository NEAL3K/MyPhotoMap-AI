"""Run with python -m unittest discover -s windows -v on x64 Windows."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import build
import host
import maintenance
import packages


class WindowsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "Programs/MyPhotoMap-AI"
        self.payload = self.base / "kit"
        self.payload.mkdir()
        (self.payload / "file").write_text("v1")
        for name in ("python.exe", "lib/large.py"):
            (self.payload / "runtime" / name).parent.mkdir(parents=True, exist_ok=True)
            (self.payload / "runtime" / name).write_text(name)
        (self.base / "Setup.exe").write_text("setup")
        packages.seal(self.payload)
        env = patch.dict(os.environ, LOCALAPPDATA=tmp.name, PHOTOMAP_AI_HOME=str(self.base / "settings"))
        env.start()
        self.addCleanup(env.stop)

    def test_profiles_and_plugin_pins(self):
        self.assertIn("onnxruntime==1.32.0", build.requirements())
        plugin = self.base / "search.txt"
        plugin.write_text("tokenizers==1.0.1\nonnx==1.24.0\n")
        self.assertEqual(list(build.pins(plugin)), ["tokenizers", "onnx"])
        plugin.write_text("--extra-index-url https://example.invalid/\n")
        with self.assertRaises(ValueError):
            list(build.pins(plugin))
        for device in ("cuda", "directml"):
            ort = [x for x in host.wheels(device) if x.startswith("onnxruntime")]
            self.assertEqual(ort, [build.ORT[device]])

    def test_no_bundled_models(self):
        wheel = self.base / "sample.whl"
        with zipfile.ZipFile(wheel, "w") as z:
            for name in (
                "rapidocr/models/det.onnx",
                "rapidocr/models/rec.onnx.data",
                "onnxruntime/datasets/test.onnx",
                "onnx/backend/test/test.pb",
                "cv2/data/haarcascade.xml",
                "cv2/opencv_videoio_ffmpeg4130_64.dll",
                "blob.npz",
                "model.safetensors",
                "something.weights",
                "sample/.hidden",
                "other.zip",
                "thing.pth",
                "pkg/__init__.py",
                "pkg/LICENSE",
                "pkg/ThirdPartyNotices.txt",
                "pkg/dragon4_LICENSE.txt",
            ):
                z.writestr(name, b"fixture")
        dest = self.base / "dest"
        dest.mkdir()
        packages.unpack(wheel, dest)
        self.assertEqual(
            set(packages.inventory(dest)),
            {"pkg/__init__.py", "pkg/LICENSE", "pkg/ThirdPartyNotices.txt", "pkg/dragon4_LICENSE.txt"},
        )
        for path in ("../file.dll", "C:/x.py", "a\\x.dll", "/x.dll"):
            with self.assertRaises(ValueError):
                packages.include(path)

    def test_notice_inventory_is_per_wheel(self):
        dest = self.base / "lib"
        dist = "sample-1.dist-info"
        wheel = self.base / "sample.whl"
        with zipfile.ZipFile(wheel, "w") as z:
            z.writestr(f"{dist}/METADATA", b"License-File: LICENSE\nLicense-File: nested/COPYING\n")
            z.writestr(f"{dist}/LICENSE", b"legacy location")
            z.writestr(f"{dist}/licenses/nested/COPYING", b"nested license")
            z.writestr("sample.libs/msvcp140-example.dll", b"fixture")
            z.writestr("sample/extension.pyd", b"fixture")
        dest.mkdir()
        entries = packages.unpack(wheel, dest)
        report = build.wheel_materials("sample", dest, entries)
        self.assertEqual(report["native"], ["sample.libs/msvcp140-example.dll", "sample/extension.pyd"])
        self.assertEqual(report["notices"], [f"{dist}/LICENSE", f"{dist}/licenses/nested/COPYING"])
        entries.remove(f"{dist}/licenses/nested/COPYING")
        with self.assertRaisesRegex(ValueError, "nested/COPYING"):
            build.wheel_materials("sample", dest, entries)

    def test_ort_requires_both_notices_even_without_license_headers(self):
        dest = self.base / "cpu"
        entries = ["onnxruntime-1.dist-info/METADATA", "onnxruntime/LICENSE"]
        for name in entries:
            (dest / name).parent.mkdir(parents=True)
            (dest / name).write_bytes(b"fixture")
        with self.assertRaisesRegex(ValueError, "ONNX Runtime notices"):
            build.wheel_materials("onnxruntime", dest, entries)
        entries.append("onnxruntime/ThirdPartyNotices.txt")
        (dest / entries[-1]).write_bytes(b"fixture")
        self.assertEqual(build.wheel_materials("onnxruntime", dest, entries)["notices"], entries[1:])

    @patch("maintenance.probe")
    def test_low_space_probe_and_activation_failure(self, probe):
        maintenance.maintain(self.root, "install", self.payload)
        (self.payload / "contents.json").unlink()
        (self.payload / "file").write_text("v2")
        packages.seal(self.payload)
        with patch("packages.shutil.disk_usage", return_value=Mock(free=1)):
            with self.assertRaises(OSError) as error:
                maintenance.maintain(self.root, "install", self.payload)
            self.assertEqual(error.exception.errno, 28)
        probe.side_effect = subprocess.CalledProcessError(1, "probe")
        with self.assertRaises(subprocess.SubprocessError):
            maintenance.maintain(self.root, "install", self.payload)
        with self.assertRaises(FileNotFoundError):
            maintenance.activate(self.root, self.base / "missing")
        self.assertEqual((self.root / "current/file").read_text(), "v1")
        probe.side_effect = None
        maintenance.maintain(self.root, "install", self.payload)
        self.assertEqual((self.root / "current/file").read_text(), "v2")
        maintenance.maintain(self.root, "rollback")
        self.assertEqual((self.root / "current/file").read_text(), "v1")

    def test_new_tree_moves_once_it_is_released(self):
        stage = Mock()
        stage.rename.side_effect = [PermissionError(), PermissionError(), "moved"]
        with patch("packages.time.sleep"):
            self.assertEqual(packages.move_new(stage, "target"), "moved")
        self.assertEqual(stage.rename.call_count, 3)

    def test_temporary_copy_is_removed_once_it_is_released(self):
        source = (packages.HERE / "Uninstall.cs").read_text("utf-8")
        (literal,) = re.findall(r'const string Cleanup = (".*");', source)
        copy = self.base / "copy"
        copy.mkdir()
        shell = Path(os.environ["SYSTEMROOT"]) / "System32/cmd.exe"
        with (copy / "Uninstall.exe").open("wb"):
            # The escapes of this C# string are the same in JSON.
            process = subprocess.Popen(f"{shell} {json.loads(literal)}", env=dict(os.environ, MPM_COPY=str(copy)))
            with self.assertRaises(subprocess.TimeoutExpired):
                process.wait(2)
        process.wait(20)
        self.assertFalse(copy.exists())

    def test_refuse_unowned_tree(self):
        protected = self.root / "current/unrelated"
        protected.parent.mkdir(parents=True)
        protected.write_text("keep")
        for action in ("install", "uninstall"):
            with self.assertRaises(FileNotFoundError):
                maintenance.maintain(self.root, action, self.payload)
        self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [protected])

    @patch("maintenance.probe")
    def test_uninstall_keeps_the_models_unless_asked(self, probe):
        home, chosen = self.base / "settings", self.base / "drive/MyPhotoMap-AI/models"
        for path in (home / "location", home / "token.dpapi", chosen / "model/weights.onnx"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(chosen))
        before = {p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}
        maintenance.maintain(self.root, "install", self.payload)
        self.assertEqual(maintenance.maintain(self.root, "uninstall"), [])
        self.assertEqual({p: p.read_bytes() for p in self.base.rglob("*") if p.is_file()}, before)
        self.assertFalse(self.root.exists())

        maintenance.maintain(self.root, "install", self.payload)
        self.assertEqual(maintenance.maintain(self.root, "uninstall", models=True), [chosen])
        self.assertTrue((chosen / "model/weights.onnx").exists())  # not in any manifest
        self.assertFalse(home.exists() or self.root.exists())

    @patch("maintenance.probe")
    def test_reinstall_beside_files_that_uninstall_left(self, probe):
        maintenance.maintain(self.root, "install", self.payload)
        components = self.root / "components"
        # What a power failure or a kill leaves of a component that was being unpacked.
        unfinished = components / "tmpk3_9xa2b/profile"
        for name in ("onnxruntime/capi/provider.dll", "example-1.dist-info/METADATA", "sources.json"):
            (unfinished / name).parent.mkdir(parents=True, exist_ok=True)
            (unfinished / name).write_text("ours")
        names = ("tmpabcdefgh/profile/photo.jpg", "tmpabcdefgi/script.py", "tmp12345678")
        mine = [self.root / "notes.txt", *(components / name for name in names)]
        for path in mine:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("mine")
        for _ in range(2):
            maintenance.maintain(self.root, "uninstall")
            self.assertEqual({p for p in self.root.rglob("*") if p.is_file()}, set(mine))
            self.assertFalse(unfinished.parent.exists())
            maintenance.maintain(self.root, "install", self.payload)
            self.assertEqual((self.root / "current/file").read_text(), "v1")
        self.assertEqual({p.read_text() for p in mine}, {"mine"})

    @patch("maintenance.probe")
    def test_a_folder_in_use_does_not_undo_a_finished_uninstall(self, probe):
        for name in (".", "uninstall"):
            maintenance.maintain(self.root, "install", self.payload)
            # A terminal or Explorer window that is open in the folder.
            command = [sys.executable, "-c", "input()"]
            with subprocess.Popen(command, cwd=self.root / name, stdin=subprocess.PIPE) as holder:
                with patch("packages.time.sleep"):
                    self.assertEqual(maintenance.maintain(self.root, "uninstall"), [])
                    self.assertEqual([p for p in self.root.rglob("*") if p.is_file()], [])
                    self.assertEqual(maintenance.maintain(self.root, "uninstall"), [])
                holder.communicate(b"\n")
            maintenance.maintain(self.root, "install", self.payload)
            self.assertTrue((self.root / "uninstall/Uninstall.exe").exists())
        maintenance.maintain(self.root, "uninstall")
        self.assertFalse(self.root.exists())
        self.assertEqual(maintenance.maintain(self.root, "uninstall"), [])

    @patch("maintenance.probe")
    def test_uninstall_checks_first_and_goes_on_after_a_failure(self, probe):
        maintenance.maintain(self.root, "install", self.payload)
        maintenance.maintain(self.root, "install", self.payload)
        self.assertFalse((self.root / "uninstall/files/runtime/lib").exists())
        extra = self.root / "previous/mine.txt"
        extra.write_text("mine")
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.name != ".installation"}
        with self.assertRaises(packages.Stranger) as error:
            maintenance.maintain(self.root, "uninstall")
        self.assertEqual(error.exception.path, extra)
        after = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.name != ".installation"}
        self.assertEqual(after, before)
        extra.unlink()
        with patch("packages.time.sleep"), (self.root / "current/runtime/lib/large.py").open("rb"):
            with self.assertRaises(PermissionError):
                maintenance.maintain(self.root, "uninstall")
        self.assertTrue((self.root / "uninstall/Uninstall.exe").exists())
        maintenance.maintain(self.root, "uninstall")
        self.assertFalse(self.root.exists())

    @patch("packages.urllib.request.build_opener")
    def test_offline_interruption_and_retry(self, client):
        item = {
            "url": "https://files.pythonhosted.org/packages/test.whl",
            "sha256": hashlib.sha256(b"ok").hexdigest(),
            "size": 2,
        }
        with self.assertRaises(FileNotFoundError):
            packages.obtain(item, self.base, offline=True)
        client.assert_not_called()
        for data in (b"o", b"no", b"ok"):
            stream = io.BytesIO(data)
            stream.headers = {"Content-Length": "2"}
            client.return_value.open.return_value = stream
            if data == b"ok":
                self.assertEqual(packages.obtain(item, self.base).read_bytes(), b"ok")
            else:
                with self.assertRaises(ValueError):
                    packages.obtain(item, self.base)
                self.assertFalse((self.base / "test.whl").exists())

    def test_gpu_consent_isolation_and_failure(self):
        folder = self.base / "components"
        with patch.object(host, "COMPONENTS", folder), patch("host.obtain") as fetch:
            for device in ("directml", "cuda"):
                with self.assertRaises(ValueError):
                    host.component(device, False, self.base)
                fetch.assert_not_called()
            self.assertFalse(folder.exists())
            # Synthetic component only. Never accept any real vendor terms in tests.
            fake = {"example": {"size": 10, "group": "cuda"}}
            wheel = self.base / "example.whl"
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr("example/__init__.py", b"")
            with patch.dict(packages.LOCK, fake, clear=True):
                fetch.side_effect = ConnectionResetError
                with self.assertRaises(ConnectionResetError):
                    host.component("cuda", True)
                self.assertEqual(list(folder.iterdir()), [])
                fetch.side_effect = None
                fetch.return_value = wheel
                host.component("cuda", True, self.base)
                packages.verify(folder / packages.profile_name("cuda"))
                self.assertTrue(wheel.exists())

    def test_component_download_resumes_by_wheel(self):
        folder = self.base / "components"
        items = {}
        for name in ("first", "second"):
            wheel = self.base / f"{name}.whl"
            with zipfile.ZipFile(wheel, "w") as z:
                z.writestr(f"{name}/__init__.py", b"")
            url = f"https://files.pythonhosted.org/packages/{name}.whl"
            items[name] = {"url": url, "size": wheel.stat().st_size, "sha256": packages.digest(wheel), "group": "cuda"}
        requests = []

        def fetch(url, timeout):
            name = url.rsplit("/", 1)[1]
            requests.append(name)
            if requests == ["first.whl", "second.whl"]:
                raise KeyboardInterrupt
            stream = io.BytesIO((self.base / name).read_bytes())
            stream.headers = {"Content-Length": str(len(stream.getvalue()))}
            return stream

        with patch.object(host, "COMPONENTS", folder), patch.dict(packages.LOCK, items, clear=True):
            with patch("packages.urllib.request.build_opener") as client:
                client.return_value.open.side_effect = fetch
                with self.assertRaises(KeyboardInterrupt):
                    host.component("cuda", True)
                self.assertEqual([p.name for p in host.downloads("cuda").iterdir()], ["first.whl"])
                host.component("cuda", True)
            self.assertEqual(requests, ["first.whl", "second.whl", "second.whl"])
            packages.verify(folder / packages.profile_name("cuda"))
            self.assertFalse(host.downloads("cuda").exists())

    def test_unpacked_size_matches_the_lock(self):
        self.assertIn(packages.profile_name("cuda"), host.UNPACKED)

    def test_driver_failure_is_explicit(self):
        (self.payload / "nvidia").mkdir()
        (self.payload / "nvidia/fake.dll").touch()
        with patch.object(sys, "path", list(sys.path)), patch("host.ctypes.WinDLL") as dll:
            dll.return_value.cuDriverGetVersion.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "Driver unavailable"):
                host.configure("cuda", self.payload)
