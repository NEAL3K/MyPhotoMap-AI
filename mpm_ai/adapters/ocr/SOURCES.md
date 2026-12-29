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
* The shared 0°/180° classifier is
  [RapidAI/RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR)
  `ch_ppocr_mobile_v2.0_cls_mobile.onnx` (Apache-2.0). The
  [RapidOCR catalogue](https://github.com/RapidAI/RapidOCR/blob/7273a2a8f96ec140036b21888f7256e4d035078f/python/rapidocr/default_models.yaml)
  lists the v3.10.0 file and digest. Its bytes match the classifier from
  rapidocr_onnxruntime 1.3.25 used in the photo evaluation.

These public files have no separate acceptance gate. Download only on user
request via the model store. Keep publisher attribution and the
[Apache-2.0 terms](https://www.apache.org/licenses/LICENSE-2.0) with the sources.
Change the model revision when replacing any file, including the classifier.
Change the preprocessing identity for changes in colour, scaling, line ordering,
orientation, decoding or default thresholds.

The baseline follows the [public photo evaluation](https://github.com/NEAL3K/MyPhotoMap/blob/main/docs/ai-model-benchmarks.md#65-实拍照片四款-pp-ocr).
The input is upright RGB. The adapter converts it to BGR and scales the long
edge to `detection.maxResolution` (default 960). `detection.minScore` overrides
the publisher's box threshold (v6 0.45, v5 0.60). `recognition.minScore` defaults
to 0.50. Cache consumers must distinguish request overrides. The output follows
protocol 1, with each quadrilateral normalized to the original request image.
Reading order assumes predominantly horizontal text after rotation.
