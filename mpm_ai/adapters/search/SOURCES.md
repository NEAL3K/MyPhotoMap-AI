# Search adapter identities and model terms

Protocol 1 uses task `clip`, one RGB image or one description per call, and a JSON
array string of L2-normalized floats. Compare the full ModelSpec identity before
reusing vectors. Each `../manifests/search-*.json` lists the exact inputs, sizes
and SHA-256 digests. Configuration values below are fixed in code. The service
never evaluates repository code or reads a remote tokenizer. No weights ship here.

| modelName | Provider export | Input contract |
|---|---|---|
| `embeddinggemma-2-70-fp16` | [ONNX community](https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/tree/daa72c51243991dfcaf9f9137d2c573d8f7790c0), paired `_fp16` graphs | `gemma2-rgb70-searchquery-v1`, 768 |
| `embeddinggemma-2-70-q8` | Same revision, paired `_quantized` graphs | `gemma2-rgb70-searchquery-v1`, 768 |
| `siglip2-b16-224` | [Immich v2 B/16](https://huggingface.co/immich-app/ViT-B-16-SigLIP2__webli/tree/81999505043a05dbc3ff4c6ba9932d93a15216a4) | `siglip2-rgb224-canonical64-v1`, 768 |
| `siglip2-b16-224-fp16` | [ONNX community](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/tree/dedd1e35000301332db9d8d769b3c0f9d5af72ad), paired `_fp16` graphs | `siglip2-rgb224-canonical64-v1`, 768 |
| `chinese-clip-b16-rgb` | [Xenova FP32](https://huggingface.co/Xenova/chinese-clip-vit-base-patch16/tree/f26904860903e70e050b8f48255e5f48401816e9), combined graph | `cnclip-rgb224-512-v1`, 512 |

The Gemma conversion card and [Google reference](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e)
state Apache-2.0. The export revision identifies the weights. The referenced
Google commit is for comparison only. Downloads are on demand. Text uses the
exact prefix `task: search result | query: ` including the final space, then
unmodified text, at most 8192 tokens including special tokens. Only the main
graph runs for text. Vision uses bicubic RGB, 16×16 patches in raster order,
3×3 pooling, up to 70 soft tokens and padding to 630 patches. Main graph
feature inputs are float32 for both exports.

On DirectML only, MyPhotoMap AI generates a local in-memory graph on first
visual use. For these fixed nonempty shapes, none of the 128 Reshape targets
has a literal zero. Replacing allowzero=1 with 0 leaves the shapes unchanged.
The generated graph must match the corresponding SHA-256 in `gemma.py`.
External weights are mapped read-only. No source graph is overwritten and no
modified graph is distributed. Verified for single requests on RTX 5070 Ti,
ORT DirectML 1.24.4, CUDA and CPU 1.32.0. A device names the selected provider.
Some nodes may run on CPU, notably SigLIP2 attention on DirectML. Other GPUs,
empty batches and other budgets have no equivalence claim here.

The ONNX community SigLIP2 card states Apache-2.0. Its FP16 pair takes the same
input as the Immich export and matches its vectors closely, but keeps a separate
identity and index. The `_int8` pair from that repository is not offered: it loses
too much accuracy, and its dynamic quantization lets batch neighbours change a vector.

`siglip2-b16-224` requires the user's own authorized local files and confirmation.
Chinese CLIP downloads from the pinned Xenova revision, also after confirmation. [timm SigLIP2](https://huggingface.co/timm/ViT-B-16-SigLIP2/tree/eee10eff6dd8cabae2d7f379d4e8cfcd352030aa)
states Apache-2.0. The Immich export lacks a separate license declaration.
[OFA-Sys source](https://github.com/OFA-Sys/Chinese-CLIP/blob/31863c707501bf1605d36842f43deb78793dbc5d/MIT-LICENSE.txt)
is MIT. Terms for the [Chinese CLIP weights](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/36e679e65c2a2fead755ae21162091293ad37834)
and Xenova export remain unclear. Both adapters resize RGB directly to 224×224
with bicubic interpolation. SigLIP2 folds whitespace, removes ASCII punctuation,
lowercases, then pads or truncates to 64 positions with EOS retained. Chinese
CLIP uses its own tokenizer with CLS and SEP within 512 positions and channel-wise
CLIP normalization. Never reuse legacy red/blue-swapped inputs or assume the MT
split graphs, tokenizer, or 52-token limit have the same identity.

## Original Immich ML

[Immich ML v4.0.1](https://github.com/immich-app/immich/tree/276e3c4d6ad2090ae82fbd530a3cef6912ecae1a/machine-learning)
supports the original `ViT-B-16-SigLIP2__webli` visual and textual requests.
Use a separate legacy profile with known artifacts. Neither Gemma variant nor
the Xenova combined Chinese CLIP graph is an original Immich capability.
Do not send these local aliases to a legacy service or infer identity from ping.
