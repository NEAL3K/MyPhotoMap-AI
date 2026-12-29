"""Run with python -m unittest discover -s windows -v on x64 Windows."""

import ctypes
import hashlib
import io
import os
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

    def test_refuse_unowned_tree(self):
        self.root.mkdir(parents=True)
        protected = self.root / "unrelated"
        protected.write_text("keep")
        with self.assertRaises(FileNotFoundError):
            maintenance.maintain(self.root, "uninstall")
        self.assertEqual(protected.read_text(), "keep")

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

    def test_driver_failure_is_explicit(self):
        (self.payload / "nvidia").mkdir()
        (self.payload / "nvidia/fake.dll").touch()
        with patch.object(sys, "path", list(sys.path)), patch("host.ctypes.WinDLL") as dll:
            dll.return_value.cuDriverGetVersion.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "Driver unavailable"):
                host.configure("cuda", self.payload)

    def test_parent_exit_releases_worker(self):
        code = (
            "import host,subprocess,sys,time; host.contain_workers(); "
            "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)']); "
            "print(p.pid, flush=True); time.sleep(30)"
        )
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        with subprocess.Popen([sys.executable, "-B", "-c", code], cwd=packages.HERE, stdout=subprocess.PIPE) as parent:
            try:
                pid = int(parent.stdout.readline())
                handle = ctypes.c_void_p(kernel.OpenProcess(0x100000, False, pid))
                self.assertTrue(handle)
                try:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 0), 258)
                    parent.terminate()
                    self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0)
                finally:
                    kernel.CloseHandle(handle)
            finally:
                if parent.poll() is None:
                    parent.kill()
