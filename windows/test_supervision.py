"""Exercise the Windows tray -> host -> spawned worker lifetime without model dependencies."""

import ctypes
import multiprocessing
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import host


def worker(pipe):
    pipe.send((os.getpid(), pipe.recv()))
    pipe.recv()  # Stay alive until shutdown or job termination.


def service():
    host.contain_workers()
    host.supervise()
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=worker, args=(child,), daemon=True)
    process.start()
    child.close()
    try:
        parent.send("probe")
        pid, reply = parent.recv()
        if (pid, reply) != (process.pid, "probe"):
            raise RuntimeError("Worker exchange failed")
        Path("pending").write_text(f"{os.getpid()} {pid}")
        Path("pending").rename("ready")
        while True:
            time.sleep(0.05)
    except KeyboardInterrupt:
        parent.send(None)
        process.join(3)
        if process.exitcode == 0:
            Path("stopped").touch()


def launch(role, directory):
    # Bypass the venv redirector so terminate() targets the actual process.
    return subprocess.Popen(
        [sys._base_executable, "-B", __file__, role],
        stdin=subprocess.PIPE,
        cwd=directory,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


class SupervisionTests(unittest.TestCase):
    def check_shutdown(self, mode):
        kernel = ctypes.WinDLL("kernel32")
        kernel.OpenProcess.restype = ctypes.c_void_p
        with tempfile.TemporaryDirectory() as tmp, launch("tray" if mode == "tray" else "service", tmp) as owner:
            ready = Path(tmp, "ready")
            handles = []
            try:
                deadline = time.monotonic() + 10
                while not ready.exists():
                    self.assertIsNone(owner.poll())
                    self.assertLess(time.monotonic(), deadline, "spawn stalled with the tray pipe open")
                    time.sleep(0.05)
                for pid in map(int, ready.read_text().split()):
                    handle = ctypes.c_void_p(kernel.OpenProcess(0x100001, False, pid))  # SYNCHRONIZE | TERMINATE
                    self.assertTrue(handle)
                    handles.append(handle)
                    self.assertEqual(kernel.WaitForSingleObject(handle, 100), 258)  # WAIT_TIMEOUT
                if mode == "close":
                    owner.stdin.close()
                    self.assertEqual(owner.wait(5), 0)
                else:
                    owner.terminate()
                    owner.wait(5)
                for handle in handles:
                    self.assertEqual(kernel.WaitForSingleObject(handle, 5000), 0)
                self.assertEqual(Path(tmp, "stopped").exists(), mode != "service")
            finally:
                if owner.poll() is None:
                    owner.kill()
                for handle in handles:
                    if kernel.WaitForSingleObject(handle, 0) == 258:
                        kernel.TerminateProcess(handle, 1)
                        kernel.WaitForSingleObject(handle, 5000)
                    kernel.CloseHandle(handle)

    def test_pipe_close_stops_host(self):
        self.check_shutdown("close")

    def test_tray_lost_stops_host(self):
        self.check_shutdown("tray")

    def test_host_lost_releases_worker(self):
        self.check_shutdown("service")


if __name__ == "__main__":
    if sys.argv[1] == "tray":
        with launch("service", Path.cwd()) as child:
            child.wait()
    else:
        service()
