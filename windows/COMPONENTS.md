# Windows x64 component boundary · 2026-12-30

Internal candidate only. Attach matching complete corresponding source (including build
and installation scripts), required notices and installation information before any
distribution. Review network source availability under AGPL §13. The private repository
is not a public source offer. See LICENSE, NOTICE.md, licenses/ and PROTOCOL-v1.md.

## Installed materials

Paths below are relative to `files/runtime/` unless they start with `../` or
name the install root. Join `third-party.json` and
`sources.json` by package name to trace each selected archive to its URL, size
and SHA-256. Within each entry, resolve notice, metadata and native binary paths
under `directory`. The project links come from wheel metadata. Use
`../contents.json` for installed file hashes, relative to `files/`. It covers
the payload, excludes the outer Setup.exe and provides no publisher signature.

* [CPython 3.13.17 Windows embedded x64](https://www.python.org/downloads/release/python-31317/)
  uses a modified python313._pth to add the local module and CPU directories.
  Keep LICENSE.txt including the Windows binary terms. Additional upstream notices
  are copied unchanged as `licenses/cpython-3.13.17.rst` from
  [Doc/license.rst](https://github.com/python/cpython/blob/64e080d38154391ff2d2caa1161c298bb7cd8f30/Doc/license.rst)
  and `licenses/xz-5.2.5.COPYING` from
  [XZ Utils](https://github.com/python/cpython-source-deps/blob/c6bc0c612605622aaef101a33a751f9de2ecc193/COPYING).
  See [CPython's build inputs](https://github.com/python/cpython/blob/64e080d38154391ff2d2caa1161c298bb7cd8f30/PCbuild/get_externals.bat).
  The notices also cover components outside this subset.
* CPython supplies vcruntime140.dll and vcruntime140_1.dll. NumPy and, when
  present, ml_dtypes and ONNX each supply a renamed msvcp140 DLL. Check the
  [Microsoft terms](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files/)
  for each exact file, including upstream provenance, redistribution authority
  and downstream terms. Do not copy system DLLs. The probe requires an available x64 VC++ runtime.
* The build-only [Roslyn compiler](https://www.nuget.org/packages/Microsoft.Net.Compilers.Toolset/4.14.0)
  targets Windows .NET Framework 4.8. packages.py pins the compiler and CPython archives.
  `../build-source/windows/build.py` records compiler arguments. Setup.exe and
  MyPhotoMap AI.exe use the adjacent Setup.cs with Uninstall.cs and Tray.cs with Models.cs
  respectively, both with Windows.cs and icon.ico. The kit retains service code, packaging helpers and build inputs for
  review. That excerpt cannot rebuild the kit by itself: build.py also needs
  windows/packages.py and the Git checkout of the recorded revision. Before delivery verify the full source tree at `../revision.txt`, changes,
  interface definitions, build and installation steps, source access and signing.
* When selected, OpenCV headless retains cv2/LICENSE.txt and cv2/LICENSE-3RD-PARTY.txt.
  This still-image kit omits the [optional video plugin](https://github.com/opencv/opencv/blob/4.13.0/3rdparty/ffmpeg/readme.txt)
  opencv_videoio_ffmpeg*.dll. For older kits containing it or any future inclusion,
  check [the exact plugin build](https://github.com/opencv/opencv_3rdparty/tree/d82ad9a54a7b42a1648a9cae8fed5c2f20ea396c/ffmpeg),
  matching sources, LGPL notices, replacement and installer hash checks before delivery.
  Audit transitive native code and source obligations separately for all selected wheels.

## Inference providers

* [ONNX Runtime](https://github.com/microsoft/onnxruntime) CPU 1.32.0 lives in `cpu/`
  (`files/runtime/cpu/` in the kit).
  Preserve LICENSE and ThirdPartyNotices.txt per variant. The two optional providers
  are acquired locally only after explicit permission. Each is installed outside
  the payload, under `components/<device>-<lock digest>` in the install root
  (next to `current/` and `previous/`), with its own sources.json and notices. Prior
  versions remain usable across rollback. Never publish those folders.
* [DirectML EP](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)
  1.24.4 contains a separate DirectML.dll. See the [build reference](https://github.com/microsoft/onnxruntime/blob/v1.24.4/cmake/external/dml.cmake)
  and [Microsoft terms](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4/License).
  The DLL has a different size from the NuGet x64 DLL. Confirm the exact binary's
  provenance, notices and permission before use. No redistribution clearance inferred.
* [CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
  1.32.0 uses CUDA 13 and cuDNN 9, with the NVIDIA driver supplied by the machine.
  Review the exact wheels' licenses, [CUDA terms](https://docs.nvidia.com/cuda/eula/index.html)
  and [cuDNN terms](https://docs.nvidia.com/cudnn/reference/eula/). Check redistribution,
  proprietary and AGPL compatibility independently before any external delivery.

The service and its bundled model CLI own PHOTOMAP_AI_HOME, credentials, model
validation and model license checks. To start the service and show its status, the tray
only passes the selected device and calls the local /ping endpoint, without credentials,
proxies or redirects. For model and optional component management it also runs the
bundled CLIs as local child processes without the token variable: model list, download,
pause, and import of the selected manifest identity from a chosen folder, and component
installation after explicit confirmation. No component or model is acquired on launch.
After an install, the tray program offers a set of models and, with an NVIDIA card, the
CUDA component. It only downloads what the user agrees to. Interrupted component archives
stay in `components/downloads-<device>-<lock digest>` until the component is installed.
The last device that worked is remembered in the `device` file of the data folder, a chosen
models folder in `location`. The component stays in the install root. Setup adds a
Start menu shortcut and a per-user entry in Windows settings. That entry starts
`uninstall/Uninstall.exe` in the install root, a copy of Setup.exe with the Python runtime and
the model store but no inference packages. It continues from a temporary copy that deletes
itself. The uninstall window deletes the models and the data folder's settings unless the user
unticks that. Only files that match a manifest are deleted, folders only when empty. The optional
startup shortcut is off by default and removed on rollback and uninstall.
The Chinese user guide is docs/windows.md in the source repository.
