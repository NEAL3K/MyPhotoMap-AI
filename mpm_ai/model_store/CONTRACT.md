# Model store contract

Ship one UTF-8 JSON file per first-party ModelSpec under
`mpm_ai/adapters/manifests/<unique-name>.json`. Include these files in the package.
The task, modelName and revision must match the adapter exactly. Change revision
when weights or companion files change. Each (task, modelName) has one revision
per service release. The following example uses test data only.

```json
{
  "task": "ocr",
  "modelName": "fixture",
  "revision": "r1",
  "source": "https://example.org/models/fixture",
  "license": "Example terms",
  "requiresAcceptance": true,
  "redirectHosts": ["cdn.example.org"],
  "files": [
    {
      "path": "det/model.onnx",
      "size": 3,
      "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
      "url": "https://example.org/models/fixture/r1/det/model.onnx"
    }
  ]
}
```

- Use a public HTTPS model card for source and the applicable terms for license.
  Preserve provenance, upstream pins and restrictions in the adapter. Set
  requiresAcceptance explicitly. Do not automate gated access or redistribute weights.
- Give each raw file a positive byte size and lowercase SHA-256. Use the exact
  relative path the adapter will open, with ASCII letters, digits, dots, hyphens,
  underscores and forward slashes. Include sidecars, vocabularies and config.
  Imports copy only these paths from an already extracted user directory.
- Omit url on any file to make the entire model import-only. Use pinned HTTPS
  URLs without query strings, custom ports or credentials. Optional redirectHosts
  lists exact additional DNS names for HTTPS redirects, including CDN hosts.
  Same-host redirects are automatic. No manifest or URL is accepted over HTTP
  management endpoints or from the import directory.
- Inference only needs `create_store(root).ready(spec)` and `resolve(spec)`.
  The returned verified directory belongs to the store. Adapters must use a
  separate location for any derived files.

## Management API

The service mounts `management.router(store)` behind its loopback and bearer
checks. GET `/v1/models` returns `{"models":[...]}`. Items contain task,
modelName, revision, source, license, requiresAcceptance, downloadable, bytes
(total), downloadedBytes, status, error and ready. This readiness reports local
files only. Use capabilities for device support. A receipt and file metadata
support cheap checks. Resolution hashes the complete set on each load.

POST `/v1/models/download` or `/v1/models/cancel` with application/json, up to
16 KiB. Use the exact identity returned by the list.

```json
{"task":"ocr","modelName":"fixture","revision":"r1","accepted":false}
```

The optional boolean accepted defaults to false. Only send true after explicit
confirmation for this revision. Both operations return 202 and the current item.
GET reports missing, downloading, paused, failed or ready. Poll until the
transfer stops. Cancellation is cooperative between reads, including during
verification. A blocking network read has a 20-second socket timeout.
Retry download to resume paused or failed transfers. A server ignoring Range
causes a full replacement of that partial file. A rejected or inconsistent
range fails the attempt and allows a fresh GET on retry.

Errors use `{"detail":"code"}`. Unknown identities return 422 unknown_model,
missing confirmation or import-only models return 409 license_required or
offline_only, and concurrent writers return 429 busy. Transfer failures set
error on the item, e.g. disk_full, download_failed, unsafe_redirect,
invalid_range, size_mismatch, checksum_mismatch, unsafe_path or io_error.
No local path, signed redirect or upstream response body is returned.

## Installer process

```text
python -m mpm_ai.model_store [--root MODELS] list
python -m mpm_ai.model_store [--root MODELS] status|verify|cancel TASK NAME
python -m mpm_ai.model_store [--root MODELS] download TASK NAME [--accept-license]
python -m mpm_ai.model_store [--root MODELS] import TASK NAME SOURCE_DIRECTORY [--accept-license]
python -m mpm_ai.model_store [--root MODELS] clean TASK NAME [--remove]
python -m mpm_ai.model_store relocate FOLDER [--avoid PATH] [--check | --supervised]
```

HOME is `PHOTOMAP_AI_HOME` or `%LOCALAPPDATA%/MyPhotoMap-AI`. Default MODELS is the
folder named in `HOME/location`, otherwise `HOME/models`. The service uses the same
rule. A named folder that is gone fails with location_missing, it is never created or
replaced by the default. Use a private, current-user directory.
Never run this tool elevated against a cache writable by other users. Imports
require regular files and directories without junctions, symlinks or hard links.
The CLI uses the installed catalog only. Pass --accept-license only on explicit
confirmation. stdout is JSON Lines. Download/import can emit progress objects
with downloadedBytes and bytes, followed by one item on success. List returns
the GET response. Other commands return the item or a detail error. Exit codes
are 0 for success, 1 for operation errors, 2 for argument errors and 130 for
keyboard interruption.

Clean removes incomplete data for the selected revision. --remove also removes
its installed files, so stop inference before explicit removal. Neither operation
removes other revisions or arbitrary unlisted files. An upgrade uses a separate
directory, leaving the old service's verified files available on rollback.

Relocate moves the installed models to `FOLDER/MyPhotoMap-AI/models` on a fixed local
drive and records it in `HOME/location`. It holds `HOME/service.lock`, so stop the
service first. One drive uses renames. Another drive gets copies that are checked against
the manifests before the setting changes, and only then are the old files removed.
Installed models that FOLDER already contains are used after hashing. Incomplete
downloads are not moved. A failure, or closed stdin with --supervised, keeps the old
folder and removes what this move wrote. `HOME/location.move` lets the next command or
service start do the same after a power failure. While the drive of that move is missing,
the file stays and another relocate keeps it as `earlier`, so the move is taken back once the
drive returns. Links and unknown files inside a model's
folder stop the move, with the entry's name in the error object. Other entries stay
where they are and set leftover in the result.

Uninstall with models (`removal.py`, called by `windows/maintenance.py`, no CLI command)
deletes only files whose path, size and hash match an installed manifest, partial downloads
by path and size, and the store's own markers. Damaged files, revisions that are no longer in
the catalog, links and other files stay. Folders are removed only when empty. It then
deletes `token.dpapi`, `device`, `location` and `service.lock` from HOME. When the named
models folder is gone, nothing in it or in HOME is deleted. Folders of an unfinished move that
are gone are returned with the folders that keep other files.
