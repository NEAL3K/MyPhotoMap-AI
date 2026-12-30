"""Set MPM_TEST_OCR_WEIGHTS to an offline import directory for native CPU tests."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from mpm_ai.adapters.ocr import adapters
from mpm_ai.contracts import Adapter, Device

MANIFESTS = Path(__file__).resolve().parents[1] / "mpm_ai" / "adapters" / "manifests"
BUNDLES = list(adapters())


@pytest.mark.parametrize("adapter", BUNDLES, ids=lambda a: a.spec.model_name)
def test_manifest(adapter: Adapter) -> None:
    spec = adapter.spec
    data = json.loads((MANIFESTS / f"{spec.model_name}.json").read_bytes())
    assert (data["task"], data["modelName"], data["revision"]) == (spec.task, spec.model_name, spec.revision)
    variant = spec.model_name.split("_")[-1]
    assert {item["path"] for item in data["files"]} == {
        "line_cls.onnx",
        *(f"{variant}_{part}.{ext}" for part in ("det", "rec") for ext in ("onnx", "yml")),
    }
    for item in data["files"]:
        assert item["size"] > 0 and re.fullmatch("[0-9a-f]{64}", item["sha256"])
        if item["path"] == "line_cls.onnx":
            assert item["url"] == (
                "https://huggingface.co/SWHL/RapidOCR/resolve/1cfba2e90fc938db55889873735088de210cc173/"
                "PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx"
            )
            assert item["size"] == 585532
            assert item["sha256"] == "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c"
            assert data["redirectHosts"] == ["us.aws.cdn.hf.co"]
        else:
            stage, ext = item["path"].split("_")[-1].split(".")
            prefix = f"https://huggingface.co/PaddlePaddle/{spec.model_name}_{stage}_onnx/resolve/"
            assert re.fullmatch(re.escape(prefix) + r"[a-f0-9]{40}/inference\." + ext, item["url"])


class CPU:
    device: Device = "cpu"

    def session(self, model: Path | bytes, *, options: Any = None) -> Any:
        import onnxruntime as ort

        assert isinstance(model, Path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])


@pytest.mark.parametrize("adapter", BUNDLES, ids=lambda a: a.spec.model_name)
def test_local_graphs(adapter: Adapter) -> None:
    root = os.getenv("MPM_TEST_OCR_WEIGHTS")
    if not root:
        pytest.skip("No offline OCR directory selected")
    directory = Path(root)
    data = json.loads((MANIFESTS / f"{adapter.spec.model_name}.json").read_bytes())
    if not (directory / data["files"][0]["path"]).exists():
        pytest.skip("Bundle not present")
    for entry in data["files"]:
        path = directory / entry["path"]
        assert path.stat().st_size == entry["size"]
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]

    model = adapter.load(directory, CPU())
    try:
        image = Image.new("RGB", (960, 480), "white")
        assert model.predict(image, {}) == {"text": [], "textScore": [], "box": [], "boxScore": []}
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=60)
        draw.text((150, 90), "PINE LAKE", fill="black", font=font)
        draw.text((150, 300), "GATE B12", fill="black", font=font)
        result = model.predict(image.transpose(Image.Transpose.ROTATE_270), {"detection": {}, "recognition": {}})
        assert [s.replace(" ", "") for s in result["text"]] == ["PINELAKE", "GATEB12"]
        assert len(result["box"]) == 16 and all(0 <= v <= 1 for v in result["box"])
        assert min(result["box"][:8:2]) > 0.5 > max(result["box"][8::2])
        json.dumps(result, allow_nan=False)
    finally:
        model.close()
