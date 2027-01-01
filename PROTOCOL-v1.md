# MyPhotoMap AI · protocol 1

GET /ping → 200 text/plain `pong`. GET /v1/capabilities, POST /predict and POST /v1/release require
`Authorization: Bearer <PHOTOMAP_AI_TOKEN>`. The backend alone holds the token.
Use an explicit loopback PHOTOMAP_AI_URL, no proxies or redirects.
Example capabilities (illustrative identities only, never built in)

```json
{"protocolVersion":1,"serviceVersion":"0.2.0","gpuResidency":false,"features":["clip","ocr","facial-recognition"],"models":[
  {"task":"clip","modelName":"sample","revision":"r1","preprocessing":"rgb-v1","dimension":768,"normalization":"l2","device":"cpu","ready":true},
  {"task":"ocr","modelName":"sample-ocr","revision":"r2","preprocessing":"upright-v1","dimension":null,"normalization":"none","device":"cpu","ready":false},
  {"task":"facial-recognition","modelName":"buffalo_l","revision":"r3","preprocessing":"align-v1","dimension":512,"normalization":"none","device":"cpu","ready":false}
]}
```

Only registered tasks appear. Check ready per (task, modelName). It indicates local
availability for the selected device, not residency. Compare all identity fields before
reusing results. Additional status fields may appear. No implicit model or device swaps.
device is the configured target (cpu, directml, cuda). loaded is true after a successful
prediction while still resident. actualDevice is null until an ONNX session has been
verified, and returns to null at unload. The X-PhotoMap-AI-Device response header on
successful /predict reports the verified primary provider for that request only. If
any task lacks verification the header is absent. Individual operators can still run on
CPU. A client requiring a specific device must check this header before using the result.

### Model residency

Treat missing `gpuResidency` as false. At startup the service checks the CUDA
provider and first visible CUDA device without loading models. Optional
`gpuMemoryGb` reports total memory in GiB if known, not free memory.

When supported, send `X-PhotoMap-AI-Residency: shared` on CUDA image requests.
Include only unfinished tasks. Inference stays serial. Each task retains its
most recent model (three total). Skipping a task neither runs it nor resets
its idle timer. Release after completion, cancellation or before switching to
memory-saving mode. Without opt-in, GPU inference loads one model at a time.
Single search (text or image) and OCR requests can reuse a matching resident
model without evicting peers. A miss follows ordinary loading rules.

Check HTTP status first. Only successful shared image requests report
`X-PhotoMap-AI-Residency: shared` or `fallback`. On memory exhaustion, worker
exit or device unavailability the service unloads all models, retries the
failed task once on the same model and device and finishes in single-model
mode. Only successful downgrades carry `fallback` and
`X-PhotoMap-AI-Fallback-Reason` (`oom`, `worker-exit`, `device-unavailable`
or `other` for an unspecified cause). Only `oom` indicates memory exhaustion.
Keep successful results and use ordinary mode for the rest of the run.
If any task ultimately fails, the whole request fails. Errors return no
partial results and neither residency nor fallback-reason headers.

Authenticated `POST /v1/release` needs no body. It waits for inference, unloads
all resident models across the service and returns `{"released":true}` even
when already empty. Later requests can reload models. Each model also expires
independently after its idle timeout.

### Prediction

POST /predict multipart/form-data, field entries contains one JSON object. Include exactly one
field text (nonempty UTF-8) or image (file, upright sRGB JPEG/PNG without metadata).
Text-only URL-encoded forms are also accepted. Each field is limited to 16 KiB,
the complete multipart request to 16 MiB, and previews to 16,777,216 pixels with
an 8,192 pixel maximum edge. Four concurrent requests including queued work are
accepted by default. The request timeout includes upload, queuing, load and inference.
Copy one entries line, substituting modelName from capabilities.

```jsonl
{"clip":{"textual":{"modelName":"sample"}}}
{"clip":{"visual":{"modelName":"sample"}}}
{"ocr":{"detection":{"modelName":"sample-ocr"},"recognition":{"modelName":"sample-ocr"}}}
{"facial-recognition":{"detection":{"modelName":"buffalo_l","options":{"minScore":0.7}},"recognition":{"modelName":"buffalo_l"}}}
```

Image tasks can share one entries object. Recognition requires same-name detection.
Success returns an object keyed by task, plus imageWidth and imageHeight for image.
clip is a JSON array **string**. Face results are lists of objects with boundingBox
(x1,y1,x2,y2 in pixels), score, embedding (JSON array string). OCR returns text,
textScore, boxScore arrays and box as 8 normalized coordinates per line flattened.
Empty successes for the two image recognition tasks

```json
{"imageWidth":640,"imageHeight":480,"ocr":{"box":[],"text":[],"boxScore":[],"textScore":[]},"facial-recognition":[]}
```

Non-2xx responses have a stable code in `{"detail":"model_missing"}`. Reject errors even with
empty output. Unknown model 422, missing 503, unauthorized 401, bad image 400, oversized 413,
busy 429, unavailable device 503, timeout 504, invalid model result 502. No /check or
/represent on this service. Original Immich ML v4.0.1 lacks these extensions and auth.
Require a separately selected legacy profile with known identity. Never downgrade after
auth failure or infer support for Gemma or OCR v6 from ping.

### Compatibility evidence

The [v4.0.1 model list](https://github.com/immich-app/immich/blob/276e3c4d6ad2090ae82fbd530a3cef6912ecae1a/machine-learning/immich_ml/models/constants.py)
and [Windows experiment, section 9](https://github.com/NEAL3K/MyPhotoMap/blob/main/docs/ai-model-benchmarks.md)
cover ViT-B-16-SigLIP2__webli (visual and textual, 768), PP-OCRv5_mobile (paired
slots) and buffalo_l (paired slots, 512). Those tests used a Windows-adapted server.
They establish the wire format only. They do not establish binary compatibility,
model equivalence or a safe way to forward this service's credentials. EmbeddingGemma 2
required a custom adapter, and PP-OCRv6 is outside that upstream catalog. This subset
excludes detection-only outputs and mixed-model pipelines within one task.

## Python integration contract

Python 3.13, run `python -m mpm_ai`. Service reads PHOTOMAP_AI_TOKEN (32–256
ASCII letters, digits, _ or -), PHOTOMAP_AI_URL (default http://127.0.0.1:5321),
PHOTOMAP_AI_HOME (default %LOCALAPPDATA%/MyPhotoMap-AI), PHOTOMAP_AI_DEVICE
(cpu default, directml, cuda), PHOTOMAP_AI_IDLE_SECONDS (default 60).
Keep tokens outside arguments. If the variable is absent on Windows, the service creates
PHOTOMAP_AI_HOME/token.dpapi on first use. Read it from the backend only via current-user
CryptUnprotectData (no entropy, raw blob, 43 ASCII plaintext characters, no newline).
Explicit environment tokens take precedence and are never written to disk.
PHOTOMAP_AI_TIMEOUT_SECONDS defaults to 120.
Dependency profiles under requirements/{cpu,directml,cuda}.txt, install one per environment.
Append separate requirements files for adapter-specific dependencies.

- Import types from `mpm_ai.contracts`. Add only your own module or package under
  `mpm_ai/adapters/` named `search`, `ocr`, or `face`. Export `adapters() -> Iterable[Adapter]`.
  One Adapter per distinct model name including precision. No heavy imports or downloads
  on discovery. Factory load(verified_directory, runtime) returns a synchronous Model.
  Use runtime.session(path_or_bytes, options=...) and runtime.device. close() releases resources.
  predict(payload, options) receives a PIL RGB image or str and a dict keyed by supplied
  slot name with options in wire casing, e.g. `{"textual":{}}`. Return the task value
  only using JSON primitives per wire format. Raise on any failure.
- File manager provides `mpm_ai.model_store.open_home(home: Path) -> ModelStore`
  where home is PHOTOMAP_AI_HOME. It uses the models folder the user chose, otherwise
  home/models. `create_store(root)` opens a given models folder. ready(spec) is cheap and local, resolve(spec)
  returns the verified immutable model directory or raises FileNotFoundError. No network
  during inference. Agree on filenames and revision per spec with the adapter owners.
- Core exposes `mpm_ai.main.create_app(settings, *, adapters=None, store=None)` and
  `mpm_ai.config.Settings.from_env()`. Tests may inject adapters and a store. Use
  module-level factories for injected adapters so Windows spawn can serialize them.
  Production workers rediscover registered adapters and match the full ModelSpec.
- Optional `mpm_ai.model_store.management.router(store)` returns a FastAPI APIRouter.
  Core adds the authenticated /v1/models prefix. Capabilities recheck local readiness
  on every request. Manifest files belong in mpm_ai/adapters/manifests/*.json.
