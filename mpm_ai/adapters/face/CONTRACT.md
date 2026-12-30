# buffalo_l · protocol 1

This adapter implements the geometry and wire conventions of
[Immich ML v4.0.1](https://github.com/immich-app/immich/tree/v4.0.1/machine-learning/immich_ml/models/facial_recognition)
under the repository AGPL-3.0 license. It uses the original two standalone
InsightFace ONNX graphs, with host RGB normalization and a direct 2D least-squares
similarity transform. It does not require the InsightFace Python package.

## Provenance and authorization

[InsightFace terms](https://github.com/deepinsight/insightface#license) restrict
pretrained models to non-commercial research unless separately licensed. Verify
permission for the intended use of buffalo_l before downloading or importing.
File possession, hash equality, and the code license do not grant that permission.
No weights are bundled, and nothing is fetched before the user agrees to the terms.
The model store enforces acceptance and checks the
[manifest](../manifests/buffalo_l.json) before loading.

| Installed file | Exact byte reference in the pinned Immich mirror |
| --- | --- |
| det_10g.onnx | [detection/model.onnx](https://huggingface.co/immich-app/buffalo_l/blob/d09715916a0778919a770c343533641e250b8699/detection/model.onnx) |
| w600k_r50.onnx | [recognition/model.onnx](https://huggingface.co/immich-app/buffalo_l/blob/d09715916a0778919a770c343533641e250b8699/recognition/model.onnx) |

## Compatibility

Use both protocol slots with modelName `buffalo_l`. The caller supplies an upright
sRGB image. Detection uses top-left 640-square letterboxing, RGB (x−127.5)/128,
minScore 0.7 by default, and NMS IoU 0.4. Five landmarks align a 112-square
RGB crop for (x−127.5)/127.5. Return a JSON string of 512 raw floats per face,
plus score and rounded pixel corners clipped to the supplied width and height.
The caller maps those coordinates back to the upright original. An empty list
means detection succeeded without a visible face. Failures raise.

- [MT Photos AI Windows](https://github.com/dev-fox-101/mt-photos-ai/blob/844995a5cc037ffa92ff2ab6831338dfb55fd72e/onnx/server.py#L222-L283)
  uses OpenCV BGR + InsightFace, configurable detection threshold (default 0.65),
  integer-truncated x/y/width/height and an L2-normalized numeric array. Check
  errors even with an empty result. It does not attest weight and preprocessing revisions.
- Native Immich ML v4.0.1 can use fused graphs with different hashes, uint8
  input and graph normalization. Its corner coordinates can exceed the image.
  It lacks this service's authenticated capabilities and pinned identity.
- Keep separate index identities. Verify orientation, input resize/encoding,
  weights, preprocessing, threshold and normalization before reuse. Compare
  normalized copies for cosine. Keep previous results and manual assignments
  recoverable through reanalysis. Match faces per image and leave ambiguous
  matches for review. Never identify a person by detection order.
