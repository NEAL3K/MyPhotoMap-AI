import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mpm_ai.adapters.face import SPEC, adapters
from mpm_ai.adapters.face.inference import _TEMPLATE, _align
from mpm_ai.errors import Failure

OPTIONS = {"detection": {}, "recognition": {}}


def test_discovery_and_import_only_identity():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from mpm_ai.adapters.face import adapters; assert len(adapters()) == 1; "
            "assert not {'cv2', 'numpy', 'onnxruntime'}.intersection(sys.modules)",
        ],
        check=True,
    )
    path = Path(__file__).parents[1] / "mpm_ai/adapters/manifests/buffalo_l.json"
    manifest = json.loads(path.read_text("utf-8"))
    assert (SPEC.task, SPEC.model_name, SPEC.revision) == tuple(manifest[k] for k in ("task", "modelName", "revision"))
    assert manifest["requiresAcceptance"] is True
    assert "non-commercial research" in manifest["license"]
    assert all("url" not in item for item in manifest["files"])
    assert [item["path"] for item in manifest["files"]] == ["det_10g.onnx", "w600k_r50.onnx"]
    assert (SPEC.dimension, SPEC.normalization) == (512, "none")


def heads():
    return [np.zeros((n, c), np.float32) for c in (1, 4, 10) for n in (12800, 3200, 800)]


def face(outputs, level, x, y, score, anchor=0):
    # A 112-square crop centered on the specified anchor in detector pixels.
    stride = 8 << level
    index = 2 * ((y // stride) * (640 // stride) + x // stride) + anchor
    outputs[level][index] = score
    outputs[level + 3][index] = 56 / stride
    outputs[level + 6][index] = (_TEMPLATE.ravel() - 56) / stride


class Session:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, names, inputs):
        self.calls.append(inputs["input"])
        return self.outputs


class Runtime:
    device = "cpu"

    def __init__(self):
        self.det = Session(heads())
        self.rec = Session([np.full((1, 512), 2, np.float32)])

    def session(self, path, *, options=None):
        return {"det_10g.onnx": self.det, "w600k_r50.onnx": self.rec}[path.name]


@pytest.fixture
def model(tmp_path):
    runtime = Runtime()
    instance = adapters()[0].load(tmp_path, runtime)
    yield instance, runtime
    instance.close()


@pytest.mark.parametrize("size", [(640, 320), (320, 640), (320, 160), (1280, 640), (643, 321)])
def test_rgb_letterbox_and_pixel_space(model, size):
    instance, runtime = model
    face(runtime.det.outputs, 1, 128, 128, 0.8)
    image = Image.new("RGB", size, (255, 64, 0))
    (item,) = instance.predict(image, OPTIONS)
    h = image.height * 640 // max(size)
    scale = h / image.height
    lo, hi = round(72 / scale), round(184 / scale)
    assert item["boundingBox"] == {"x1": lo, "y1": lo, "x2": hi, "y2": hi}
    assert item["score"] == pytest.approx(0.8)
    assert json.loads(item["embedding"]) == [2] * 512
    json.dumps(item, allow_nan=False)
    (det,), (rec,) = runtime.det.calls, runtime.rec.calls
    assert det.shape == (1, 3, 640, 640)
    assert rec.shape == (1, 3, 112, 112)
    np.testing.assert_allclose(det[0, :, 0, 0], np.array([127.5, -63.5, -127.5]) / 128)
    np.testing.assert_allclose(det[0, :, -1, -1], -127.5 / 128)
    np.testing.assert_allclose(rec[0, :, 56, 56], [1, -63.5 / 127.5, -1])


def test_rotation_alignment_and_translation():
    crop = np.zeros((112, 112, 3), np.uint8)
    crop[15:55, 20:62] = [220, 100, 22]
    rotated = np.rot90(crop)
    points = np.column_stack((_TEMPLATE[:, 1], 111 - _TEMPLATE[:, 0]))
    image = np.pad(rotated, ((25, 5), (12, 8), (0, 0)))
    np.testing.assert_array_equal(_align(image, points + np.float32([12, 25])), crop)


def test_multiple_faces_threshold_nms_and_clipping(model):
    instance, runtime = model
    face(runtime.det.outputs, 0, 32, 32, 0.9, anchor=1)
    face(runtime.det.outputs, 1, 32, 32, 0.85)  # same face
    face(runtime.det.outputs, 2, 608, 288, 0.625)
    face(runtime.det.outputs, 0, 240, 480, 0.99)  # padding
    image = Image.new("RGB", (640, 320))
    assert len(instance.predict(image, OPTIONS)) == 1
    items = instance.predict(image, {"detection": {"minScore": 0.625}, "recognition": {}})
    assert [s["boundingBox"] for s in items] == [
        {"x1": 0, "y1": 0, "x2": 88, "y2": 88},
        {"x1": 552, "y1": 232, "x2": 640, "y2": 320},
    ]
    assert len(runtime.rec.calls) == 3


def test_empty_image_result_and_close(model):
    instance, runtime = model
    for size in ((512, 512), (1, 3000), (3000, 1)):
        assert instance.predict(Image.new("RGB", size), OPTIONS) == []
    assert not runtime.rec.calls
    instance.close()
    with pytest.raises(RuntimeError):
        instance.predict(Image.new("RGB", (100, 100)), OPTIONS)


@pytest.mark.parametrize("score", [None, "0.7", True, -0.01, 1.1, np.nan, np.inf])
def test_bad_threshold(model, score):
    instance, runtime = model
    with pytest.raises(ValueError):
        instance.predict(Image.new("RGB", (2, 2)), {"detection": {"minScore": score}, "recognition": {}})
    assert not runtime.det.calls


def test_invalid_input(model):
    instance, runtime = model
    for payload in ("text", Image.new("L", (2, 2)), Image.new("RGB", (0, 1))):
        with pytest.raises(ValueError):
            instance.predict(payload, OPTIONS)
    for options in ({"detection": {}}, {"detection": {}, "recognition": {"unknown": 1}}):
        with pytest.raises(ValueError):
            instance.predict(Image.new("RGB", (2, 2)), options)
    assert not runtime.det.calls


@pytest.mark.parametrize("bad", ["missing", "shape", "score", "landmarks", "zero", "nan", "dimension"])
def test_invalid_results_are_errors(model, bad):
    instance, runtime = model
    output = runtime.det.outputs
    face(output, 0, 0, 0, 0.8)
    if bad == "missing":
        output.pop()
    elif bad == "shape":
        output[1] = output[1][:-1]
    elif bad == "score":
        output[0][0] = np.nan
    elif bad == "landmarks":
        output[6][0] = 0
    elif bad == "zero":
        runtime.rec.outputs[0].fill(0)
    elif bad == "nan":
        runtime.rec.outputs[0][0, 0] = np.nan
    else:
        runtime.rec.outputs[0] = np.ones((1, 511), np.float32)
    with pytest.raises(Failure) as exc:
        instance.predict(Image.new("RGB", (640, 640)), OPTIONS)
    assert (exc.value.status, exc.value.code) == (502, "invalid_result")
