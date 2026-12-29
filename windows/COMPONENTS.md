# Windows x64 component boundary · 2026-12-30

Internal candidate only. Attach matching complete corresponding source (including build
and installation scripts), required notices and installation information before any
distribution. Review network source availability under AGPL §13. The private repository
is not a public source offer. See LICENSE, NOTICE.md, licenses/ and PROTOCOL-v1.md.

* [CPython 3.13.17 Windows embedded x64](https://www.python.org/downloads/release/python-31317/)
  is isolated by python313._pth. Keep LICENSE.txt including Microsoft terms. Check
  [Visual C++ deployment rights](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files/)
  separately. Do not copy system DLLs. The probe requires an available x64 VC++ runtime.
* The build-only [Roslyn compiler](https://www.nuget.org/packages/Microsoft.Net.Compilers.Toolset/4.14.0)
  targets Windows .NET Framework 4.8. packages.py pins the compiler and CPython archives.
  sources.json identifies selected base wheels and wheels.lock.json pins the approved
  catalog with origin, size and SHA-256. Retain wheel metadata and notices alongside
  libraries. Runtime subset excludes examples, models, test data and developer tools.
* [ONNX Runtime](https://github.com/microsoft/onnxruntime) CPU 1.32.0 lives in runtime/cpu.
  Preserve LICENSE and ThirdPartyNotices.txt per variant. The two optional providers
  are acquired locally only after explicit permission. Each is installed under
  components/<device>-<lock digest>, with its own sources.json and notices. Prior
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

The service owns PHOTOMAP_AI_HOME, credentials, CLI model validation and model licenses.
The tray only passes the requested device and uses the local /ping endpoint, without
credentials, proxies or redirects. The model import command takes the selected manifest
identity and directory. No component or model is acquired on launch.
