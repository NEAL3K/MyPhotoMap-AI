# OCR assets and identity

Each `PP-OCR*.json` in the adjacent `manifests` directory pins the original
files by publisher URL, revision, size and SHA-256. The file names also work
for offline import. No weights, converted dictionaries or samples ship here.

* PaddlePaddle publishes the detection and recognition ONNX graphs and
  `inference.yml` sidecars under Apache-2.0. Use the same variant for both stages.
  [v6 medium detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx)
  and [recognition](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx),
  [v6 small detection](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx)
  and [recognition](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx),
  [v5 server detection](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_det_onnx)
  and [recognition](https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_onnx).
* The shared 0°/180° classifier comes from the
  [Hugging Face repository linked by RapidOCR](https://github.com/RapidAI/RapidOCRDocs/blob/d96dbde586e1b4196ddaff8d5dae1fa98f4a54ce/docs/blog/posts/about_model/download_onnx.md).
  The pinned [SWHL/RapidOCR model card](https://huggingface.co/SWHL/RapidOCR/blob/1cfba2e90fc938db55889873735088de210cc173/README.md)
  specifies Apache-2.0. Its `PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx`
  has the same SHA-256 as `ch_ppocr_mobile_v2.0_cls_mobile.onnx` in the
  [RapidOCR v3.10.0 catalogue](https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/rapidocr/default_models.yaml).
  Its bytes match the classifier from
  rapidocr_onnxruntime 1.3.25 used in the photo evaluation. Baidu and the
  applicable PaddleOCR rights holders retain rights in the upstream model.
  RapidOCR converted or repackaged the classifier for ONNX. See the
  [RapidOCR model notice, sections 6 and 7](https://github.com/RapidAI/RapidOCR/blob/v3.10.0/python/MODEL_LICENSES.md).

These public files have no separate acceptance gate. Download only on user
request via the model store. Keep publisher attribution and the
[Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0) with the sources.
Change the model revision when replacing any file, including the classifier.
Change the preprocessing identity for changes in colour, scaling, line ordering,
orientation, decoding or default thresholds.

The OCR dependency profile pins [OpenCV headless](https://github.com/opencv/opencv-python)
(OpenCV Apache-2.0, packaging MIT, additional third-party wheel notices),
[pyclipper](https://github.com/greginvm/pyclipper) (MIT, Clipper Boost-1.0)
and [PyYAML](https://pyyaml.org/) (MIT). Retain their bundled notices when
distributing the runtime. No RapidOCR Python package is needed.

The baseline follows the [public photo evaluation](https://github.com/NEAL3K/MyPhotoMap/blob/main/docs/ai-model-benchmarks.md#65-实拍照片四款-pp-ocr).
The input is upright RGB. The adapter converts it to BGR and scales the long
edge to `detection.maxResolution` (32–4096, default 960). `detection.minScore` overrides
the publisher's box threshold (v6 0.45, v5 0.60). `recognition.minScore` defaults
to 0.50. Cache consumers must distinguish request overrides. The output follows
protocol 1, with each quadrilateral normalized to the original request image.
Reading order assumes predominantly horizontal text after rotation.
