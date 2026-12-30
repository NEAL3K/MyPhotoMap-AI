"""OCR protocol and geometry checks. No network or model download."""

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from mpm_ai.adapters.ocr import adapters
from mpm_ai.contracts import Device, Model, Options

EMPTY: dict[str, list[Any]] = {"box": [], "boxScore": [], "text": [], "textScore": []}
IMAGE = Image.new("RGB", (128, 64), (255, 127, 0))
OPTIONS: Options = {"detection": {"maxResolution": 128}, "recognition": {}}


def test_discovery() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from mpm_ai.adapters.ocr import adapters
assert len(list(adapters())) == 3
assert not {'onnxruntime', 'cv2', 'pyclipper', 'yaml', 'numpy'}.intersection(sys.modules)
""",
        ],
        check=True,
    )


class Runtime:
    device: Device = "directml"

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.det = np.zeros((1, 1, 64, 128), dtype=np.float32)
        self.det[0, 0, 12:22, 20:62] = 0.75
        self.cls = np.array([[0.05, 0.95]], np.float32)
        self.rec = np.eye(4, dtype=np.float32)[[1, 1, 0, 1, 3, 2]][None]
        self.classes = 4
        self.busy = False
        self.delay = 0.0
        self.oom = False

    def session(self, model: Path | bytes, *, options: Any = None) -> Any:
        assert isinstance(model, Path)
        stage = model.stem.split("_")[-1]

        def run(names: None, inputs: dict[str, Any]) -> list[Any]:
            assert not self.busy
            self.busy = True
            if self.delay:
                time.sleep(self.delay)
            self.calls.append((stage, inputs["pixels"]))
            self.busy = False
            if self.oom and stage == "rec":
                raise MemoryError
            return [getattr(self, stage)]

        return SimpleNamespace(
            run=run,
            get_inputs=lambda: [SimpleNamespace(name="pixels")],
            get_outputs=lambda: [SimpleNamespace(shape=[None, None, self.classes])],
        )


@pytest.fixture
def runtime(tmp_path: Path) -> Runtime:
    pytest.importorskip("cv2")
    pytest.importorskip("pyclipper")
    pytest.importorskip("yaml")
    det = dict(name="DBPostProcess", thresh=0.2, box_thresh=0.45, max_candidates=3000, unclip_ratio=1.4)
    rec = dict(name="CTCLabelDecode", character_dict=["中", "A"])
    for stage, config in (("det", det), ("rec", rec)):
        data = {"Global": {"model_name": f"PP-OCRv6_medium_{stage}"}, "PostProcess": config}
        (tmp_path / f"medium_{stage}.yml").write_text(json.dumps(data), "utf-8")
    return Runtime()


@pytest.fixture
def model(runtime: Runtime, tmp_path: Path) -> Model:
    return next(iter(adapters())).load(tmp_path, runtime)


def test_colour_ctc_and_normalized_quad(runtime: Runtime, model: Model) -> None:
    output = model.predict(IMAGE, OPTIONS)
    assert json.loads(json.dumps(output, allow_nan=False)) == output
    assert output["text"] == ["中中 A"]
    assert output["boxScore"] == pytest.approx([0.75])
    assert output["textScore"] == [1.0]
    quad = np.array(output["box"]).reshape(4, 2)
    np.testing.assert_allclose(quad.mean(0), [40.5 / 128, 16.5 / 64], atol=0.01)
    assert [stage for stage, _ in runtime.calls] == ["det", "cls", "rec"]
    det, cls, rec = [tensor for _, tensor in runtime.calls]
    assert det.shape == (1, 3, 64, 128)
    assert det[0, :, 0, 0] == pytest.approx([-0.485 / 0.229, (127 / 255 - 0.456) / 0.224, 0.594 / 0.225])
    assert cls.shape == (1, 3, 48, 192)
    assert rec.shape == (1, 3, 48, 320)
    assert rec[0, :, 0, 0] == pytest.approx([-1, 127 / 127.5 - 1, 1], abs=1e-6)


def test_scores_and_empty_results(runtime: Runtime, model: Model) -> None:
    assert model.predict(IMAGE, {"detection": {"maxResolution": 128, "minScore": 0.76}}) == EMPTY
    assert len(runtime.calls) == 1
    runtime.rec = np.array([[[0.2, 0.5, 0.2, 0.1]]], dtype=np.float32)
    assert model.predict(IMAGE, OPTIONS)["text"] == ["中"]
    assert model.predict(IMAGE, {**OPTIONS, "recognition": {"minScore": 0.51}}) == EMPTY
    for label in [0, 3]:
        runtime.rec = np.eye(4, dtype=np.float32)[[label]][None]
        assert model.predict(IMAGE, OPTIONS) == EMPTY
    runtime.det.fill(0)
    runtime.calls.clear()
    assert model.predict(IMAGE, OPTIONS) == EMPTY
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("bad", [True, -1, 1.01, float("nan"), float("inf"), "0.5"])
def test_bad_options(model: Model, bad: Any) -> None:
    for stage in ("detection", "recognition"):
        with pytest.raises(ValueError, match="minScore"):
            model.predict(IMAGE, {stage: {"minScore": bad}})
    with pytest.raises(ValueError, match="maxResolution"):
        model.predict(IMAGE, {"detection": {"maxResolution": bad}})


def test_invalid_input_and_lifecycle(runtime: Runtime, model: Model) -> None:
    for payload in ("text", IMAGE.convert("L"), Image.new("RGB", (0, 1))):
        with pytest.raises(ValueError, match="RGB"):
            model.predict(payload, OPTIONS)
    assert not runtime.calls
    model.close()
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.predict(IMAGE, OPTIONS)


@pytest.mark.parametrize("stage", ["det", "cls", "rec"])
def test_malformed_results_are_errors(runtime: Runtime, model: Model, stage: str) -> None:
    getattr(runtime, stage).flat[0] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        model.predict(IMAGE, OPTIONS)
    setattr(runtime, stage, np.zeros((1, 1), np.float32))
    with pytest.raises(ValueError):
        model.predict(IMAGE, OPTIONS)


def test_dictionary_mismatch(runtime: Runtime, tmp_path: Path) -> None:
    runtime.classes += 1
    with pytest.raises(ValueError, match="dictionary"):
        next(iter(adapters())).load(tmp_path, runtime)
    (tmp_path / "medium_rec.yml").write_text('{"Global":{"model_name":"wrong"}}', "utf-8")
    with pytest.raises(ValueError, match="configuration"):
        next(iter(adapters())).load(tmp_path, runtime)


def test_oom_propagates_without_hidden_retry(runtime: Runtime, model: Model) -> None:
    runtime.oom = True
    with pytest.raises(MemoryError):
        model.predict(IMAGE, OPTIONS)
    assert [stage for stage, _ in runtime.calls] == ["det", "cls", "rec"]
    model.close()


def test_default_resolution_and_thin_image(runtime: Runtime, model: Model) -> None:
    runtime.det = np.ones((1, 1, 32, 960), np.float32)
    assert model.predict(Image.new("RGB", (2048, 1)), {}) == EMPTY
    assert runtime.calls[0][1].shape == (1, 3, 32, 960)


def test_serial_execution(runtime: Runtime, model: Model) -> None:
    runtime.delay = 0.005
    runtime.det[0, 0, 38:49, 45:100] = 0.9
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: model.predict(IMAGE, OPTIONS), range(2)))
    assert results[0] == results[1]
    # Both lines were upside down, so the lower box reads first.
    assert results[0]["boxScore"] == pytest.approx([0.9, 0.75])
    assert [stage for stage, _ in runtime.calls] == ["det", "cls", "rec", "cls", "rec"] * 2
    assert all(x.shape[0] == 1 for _, x in runtime.calls)


@pytest.mark.parametrize("turns", range(4))
def test_rotated_skewed_rows(runtime: Runtime, turns: int) -> None:
    from mpm_ai.adapters.ocr.geometry import Line, reading_order

    # The right half of row 1 sits above its left half in the input.
    points = np.array([[0, 0], [40, -10], [42, -2], [2, 8]], dtype=float)
    rotation = np.linalg.matrix_power(np.array([[0, 1], [-1, 0]]), turns)
    lines = []
    for text, shift in [("A", [80, -19]), ("2", [5, 20]), ("中", [0, 0])]:
        quad = np.roll((points + shift) @ rotation, turns, axis=0)
        lines.append(Line(quad, turns, 0.7, text, 0.9))
    assert [line.text for line in reading_order(lines)] == ["中", "A", "2"]


def test_width_limit(runtime: Runtime) -> None:
    from mpm_ai.adapters.ocr.model import _line_input

    strip = np.zeros((4, 4096, 3), np.uint8)
    assert _line_input(strip, classifier=False).shape == (48, 3200, 3)
    assert _line_input(strip, classifier=True).shape == (48, 192, 3)
