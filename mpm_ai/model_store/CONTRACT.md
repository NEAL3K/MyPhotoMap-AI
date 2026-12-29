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
