# Upstream notices and changes

MyPhotoMap AI is a modified version of parts of Immich ML and immich_model,
under the GNU Affero General Public License version 3. The two original license
files are retained as LICENSE and licenses/ml-models.LICENSE. All original
copyright and authorship remain with the respective authors and contributors.

* [Immich ML v4.0.1](https://github.com/immich-app/immich/tree/276e3c4d6ad2090ae82fbd530a3cef6912ecae1a/machine-learning)
  by Hau Tran and Immich contributors. Imported machine-learning/immich_ml/
  main.py, pipeline.py, schemas.py and models/transforms.py into mpm_ai/.
* [immich_model](https://github.com/immich-app/ml-models/tree/0de5234e6cc35ebc24edf6251e151df784559cb9/immich_model)
  by the Immich model contributors. Imported immich_model/constants.py into mpm_ai/.
  This revision is the one pinned in that Immich ML release.
* Unmodified import commit 8bc3cac. Changes by MyPhotoMap AI contributors,
  2026-12-30. Retained the task/slot definitions and FastAPI protocol, narrowed
  request options and decoders, replaced the pipeline and model cache with
  allowlisted local adapters, managed processes, authentication and resource
  limits. Removed unused exporters, provider targets and model dependencies.

The source tree contains no pretrained weights or runtime binaries. The Windows
x64 package published on the GitHub Releases page includes embedded CPython,
ONNX Runtime CPU, selected dependency files and compiled setup and tray programs.
It excludes model weights and the optional DirectML and CUDA runtime packages,
which users download themselves under their publishers' terms. Third-party files
carry their own terms. In the package, see LICENSE.txt, COMPONENTS.md,
sources.json and third-party.json alongside this notice for the runtime
licenses and origins.

The complete corresponding source is this public repository. Each package
records its source commit in files/revision.txt. For release v0.2.0 that is the
commit tagged v0.2.0:
https://github.com/NEAL3K/MyPhotoMap-AI/tree/v0.2.0
