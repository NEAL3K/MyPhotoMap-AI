"""Build a per-user x64 ZIP with the official embedded CPython and pinned wheel files."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path

from packages import HERE, LOCK, PYTHON, ROSLYN, digest, is_notice, obtain, profile_name, seal, unpack

REPO = HERE.parent
REQ = REPO / "requirements"
ORT = {"cpu": "onnxruntime", "cuda": "onnxruntime-gpu", "directml": "onnxruntime-directml"}


def pins(path):
    for line in path.read_text("utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line or line == "-r base.txt":
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)(?:\[cuda,cudnn\])?==([A-Za-z0-9.]+)", line)
        if not match:
            raise ValueError("Require reviewed, pinned wheels: " + line)
        name = match[1].replace("_", "-").lower()
        if name not in LOCK or LOCK[name]["version"] != match[2]:
            raise ValueError("Review wheel and update wheels.lock.json: " + line)
        yield name


def requirements():
    for profile, expected in ORT.items():
        actual = set(pins(REQ / (profile + ".txt")))
        extras = {k for k, v in LOCK.items() if v["group"] == "cuda"} if profile == "cuda" else set()
        if actual != {expected} | extras:
            raise ValueError("Unexpected ORT profile")
    selected = {"onnxruntime"}
    for file in REQ.glob("*.txt"):
        if file.stem in {*ORT, "test"}:
            continue
        for name in pins(file):
            if name.startswith("onnxruntime") or LOCK[name]["group"] != "base":
                raise ValueError("Plugins cannot choose a runtime")
            selected.add(name)
    return sorted(f"{name}=={LOCK[name]['version']}" for name in selected)


def wheel_materials(name, dest, entries):
    # Only index files actually extracted from this wheel. A notice from another
    # package sharing lib/ must not satisfy this package's License-File declaration.
    (metadata,) = [p for p in entries if p.endswith(".dist-info/METADATA")]
    headers = BytesHeaderParser().parsebytes((dest / metadata).read_bytes())
    info = metadata.rsplit("/", 1)[0]
    native = sorted(p for p in entries if p.lower().endswith((".dll", ".pyd")))
    notices = sorted(p for p in entries if is_notice(Path(p)))
    if not notices or any(not (dest / p).stat().st_size for p in notices):
        raise ValueError(f"Missing or empty notices for {name}")
    for declared in headers.get_all("License-File", []):
        if not {f"{info}/licenses/{declared}", f"{info}/{declared}"}.intersection(notices):
            raise ValueError(f"Missing {name} license file: {declared}")
    if name == "onnxruntime" and not {"onnxruntime/LICENSE", "onnxruntime/ThirdPartyNotices.txt"}.issubset(notices):
        raise ValueError("Missing ONNX Runtime notices")
    return {
        "directory": dest.name,
        "metadata": metadata,
        "projects": headers.get_all("Project-URL", []),
        "homepage": headers.get("Home-page"),
        "notices": notices,
        "native": native,
    }


def install_wheels(tmp, runtime, fetch):
    targets = requirements()
    # Pip sees only reviewed wheels in a new directory, with no index or source builds.
    wheelhouse = tmp / "wheels"
    wheelhouse.mkdir()
    for item in LOCK.values():
        if item["group"] == "base":
            wheel = fetch(item)
            shutil.copyfile(wheel, wheelhouse / wheel.name)
    report = tmp / "report.json"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--only-binary=:all:",
            "--no-index",
            "--find-links",
            wheelhouse,
            "--report",
            report,
            *targets,
        ],
        check=True,
    )
    sources = {"python": PYTHON}
    materials = {
        "python": {
            "directory": ".",
            "homepage": "https://www.python.org/downloads/release/python-31317/",
            "notices": ["LICENSE.txt", "licenses/cpython-3.13.17.rst", "licenses/xz-5.2.5.COPYING"],
            "native": sorted(p.name for p in runtime.iterdir() if p.suffix.lower() in {".exe", ".dll", ".pyd"}),
        }
    }
    for notice in materials["python"]["notices"]:
        if notice.startswith("licenses/"):
            (runtime / notice).parent.mkdir(exist_ok=True)
            shutil.copyfile(HERE / notice, runtime / notice)
        if not (runtime / notice).stat().st_size:
            raise ValueError("Empty CPython notice: " + notice)
    for entry in json.loads(report.read_bytes())["install"]:
        name = entry["metadata"]["name"].lower().replace("_", "-")
        item = LOCK[name]
        if item["group"] != "base" or entry["download_info"]["archive_info"]["hashes"]["sha256"] != item["sha256"]:
            raise ValueError("Resolver returned an unapproved dependency")
        sources[name] = item
        dest = runtime / ("cpu" if name == "onnxruntime" else "lib")
        entries = unpack(wheelhouse / item["url"].rsplit("/", 1)[1], dest)
        materials[name] = wheel_materials(name, dest, entries)
    (runtime / "sources.json").write_text(json.dumps(sources, sort_keys=True, indent=2), "utf-8")
    (runtime / "third-party.json").write_text(json.dumps(materials, sort_keys=True, indent=2), "utf-8")


def service_files(runtime):
    # Only service source, bundled notices and adapter manifests. No user/cache directories.
    tracked = subprocess.check_output(["git", "ls-files", "-z", "mpm_ai", "licenses"], cwd=REPO).decode().split("\0")
    for name in [*tracked, "LICENSE", "NOTICE.md", "PROTOCOL-v1.md"]:
        if not name:
            continue
        path = Path(name)
        if not (
            path.suffix in {".py", ".md", ".LICENSE"}
            or path.name == "LICENSE"
            or (path.parent == Path("mpm_ai/adapters/manifests") and path.suffix == ".json")
        ):
            raise ValueError("Review service file: " + name)
        target = runtime / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / path, target)
    for name in ("packages.py", "host.py", "maintenance.py", "wheels.lock.json", "COMPONENTS.md"):
        shutil.copyfile(HERE / name, runtime / name)
    # The kit places COMPONENTS.md beside the protocol and notices.
    guide = (REPO / "docs/windows.md").read_bytes()
    (runtime / "docs").mkdir()
    (runtime / "docs/windows.md").write_bytes(guide.replace(b"](../windows/COMPONENTS.md)", b"](../COMPONENTS.md)"))
    # Keep the C# sources and build inputs outside the interpreter's search path.
    source = runtime.parent / "build-source"
    (source / "windows").mkdir(parents=True)
    (source / "requirements").mkdir()
    for name in ("Setup.cs", "Tray.cs", "Models.cs", "Uninstall.cs", "Windows.cs", "icon.ico", "build.py"):
        shutil.copyfile(HERE / name, source / "windows" / name)
    tracked_pins = subprocess.check_output(["git", "ls-files", "-z", "requirements/*.txt"], cwd=REPO).decode()
    for pin in tracked_pins.split("\0"):
        if pin and Path(pin).parent == Path("requirements") and Path(pin).stem != "test":
            shutil.copyfile(REPO / pin, source / pin)


def compile_ui(tmp, kit, compiler):
    with zipfile.ZipFile(compiler) as archive:
        for name in archive.namelist():
            if name.startswith("tasks/net472/"):
                archive.extract(name, tmp)
    framework = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319"
    references = [
        "mscorlib",
        "System",
        "System.Core",
        "System.Drawing",
        "System.Windows.Forms",
        "System.Web.Extensions",
    ]
    for output, *sources in (
        (kit / "Setup.exe", "Setup.cs", "Uninstall.cs"),
        (kit / "files/MyPhotoMap AI.exe", "Tray.cs", "Models.cs"),
    ):
        subprocess.run(
            [
                tmp / "tasks/net472/csc.exe",
                "/noconfig",
                "/nostdlib+",
                "/deterministic+",
                "/nologo",
                "/optimize+",
                "/platform:x64",
                "/target:winexe",
                "/codepage:65001",
                "/win32icon:" + str(HERE / "icon.ico"),
                "/out:" + str(output),
                *["/reference:" + str(framework / (ref + ".dll")) for ref in references],
                HERE / "Windows.cs",
                *[HERE / source for source in sources],
            ],
            check=True,
        )


def build(cache, offline, out):
    if sys.version_info[:2] != (3, 13) or sys.platform != "win32" or sys.maxsize <= 2**32:
        raise SystemExit("Build on Windows x64 with CPython 3.13")
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    def fetch(item):
        return obtain(item, cache, offline)

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    with tempfile.TemporaryDirectory(dir=out) as work:
        tmp = Path(work)
        kit = tmp / "MyPhotoMap-AI"
        payload = kit / "files"
        runtime = payload / "runtime"
        (runtime / "lib").mkdir(parents=True)
        (runtime / "cpu").mkdir()
        compile_ui(tmp, kit, fetch(ROSLYN))
        with zipfile.ZipFile(fetch(PYTHON)) as archive:
            archive.extractall(runtime)
        (runtime / "python313._pth").write_text("python313.zip\n.\nlib\ncpu\n", "ascii")
        install_wheels(tmp, runtime, fetch)
        service_files(runtime)
        profiles = {key: profile_name(key) for key in ("cuda", "directml")}
        (runtime / "profiles.json").write_text(json.dumps(profiles), "ascii")
        (payload / "revision.txt").write_text(commit + "\n", "ascii")
        seal(payload)
        target = out / f"MyPhotoMap-AI-{commit[:10]}-windows-x64.zip"
        with zipfile.ZipFile(tmp / "kit.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(p for p in kit.rglob("*") if p.is_file()):
                info = zipfile.ZipInfo(path.relative_to(tmp).as_posix())
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, path.read_bytes())
        (tmp / "kit.zip").replace(target)
        target.with_suffix(".zip.sha256").write_text(f"{digest(target)}  {target.name}\n", "ascii")
        print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cache", type=Path, default=REPO / ".local/cache")
    parser.add_argument("--out", type=Path, default=REPO / "dist")
    args = parser.parse_args()
    build(args.cache.resolve(), args.offline, args.out.resolve())
