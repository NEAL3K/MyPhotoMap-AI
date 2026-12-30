import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from mpm_ai.adapters.search import adapters, gemma
from mpm_ai.adapters.search.model import SearchModel, _embedding
from mpm_ai.contracts import Device, Options
from mpm_ai.errors import Failure
from mpm_ai.runtime import OrtRuntime

MODELS = {a.spec.model_name: a for a in adapters()}
MANIFESTS = Path(__file__).parents[1] / "mpm_ai/adapters/manifests"
TEXT: Options = {"textual": {}}
IMAGE: Options = {"visual": {}}


def test_discovery_is_lightweight() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from mpm_ai.adapters.search import adapters; assert len(list(adapters())) == 5; "
            "assert not {'numpy','onnx','onnxruntime','tokenizers'}.intersection(sys.modules)",
        ],
        check=True,
    )


@pytest.mark.parametrize("name", MODELS)
def test_pinned_pair(name: str) -> None:
    spec = MODELS[name].spec
    data = json.loads((MANIFESTS / f"search-{name}.json").read_text("utf8"))
    assert (data["task"], data["modelName"], data["revision"]) == ("clip", name, spec.revision)
    assert data["source"].endswith("/tree/" + spec.revision)
    assert spec.normalization == "l2" and "rgb" in spec.preprocessing
    assert spec.dimension == (512 if name.startswith("chinese") else 768)
    assert set(spec.devices) == {"cpu", "cuda", "directml"}
    gemma_model = name.startswith("embeddinggemma")
    assert data["requiresAcceptance"] is (name in ("siglip2-b16-224", "chinese-clip-b16-rgb"))
    files = data["files"]
    for entry in files:
        assert entry["size"] > 0 and re.fullmatch("[a-f0-9]{64}", entry["sha256"])
        if name != "siglip2-b16-224":
            assert entry["url"] == data["source"].replace("/tree/", "/resolve/") + "/" + entry["path"]
        else:
            assert "url" not in entry
    if gemma_model:
        variant = "fp16" if name.endswith("fp16") else "quantized"
        assert {e["path"] for e in files} == {"tokenizer.json"} | {
            f"onnx/{encoder}_{variant}.onnx{suffix}"
            for encoder in ("model", "vision_encoder")
            for suffix in ("", "_data")
        }


class Capture:
    device: Device = "cpu"

    def __init__(self) -> None:
        self.sessions: list[str] = []
        self.feeds: list[dict[str, NDArray[Any]]] = []

    def session(self, model: Path | bytes, *, options: Any = None) -> "Capture":
        assert isinstance(model, Path)
        self.sessions.append(model.as_posix())
        return self

    def run(self, outputs: list[str], feed: dict[str, NDArray[Any]]) -> list[NDArray[Any]]:
        self.feeds.append(feed)
        if outputs == ["image_features"]:
            count = np.count_nonzero(feed["pixel_position_ids"][0, :, 0] >= 0) // 9
            return [np.ones((count, 512), dtype=np.float32)]
        dimension = 512 if outputs[0].endswith("_embeds") else 768
        return [np.ones((1, dimension), dtype=np.float32)]


@pytest.mark.parametrize("variant,filename", [("fp16", "fp16"), ("q8", "quantized")])
def test_lazy_paired_gemma(variant: str, filename: str, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Capture()
    model = MODELS["embeddinggemma-2-70-" + variant].load(Path("."), runtime)

    def encode(self: SearchModel, text: str) -> list[int]:
        assert text == "task: search result | query:  猫 "
        return [2, 99, 1]

    monkeypatch.setattr(SearchModel, "_encode", encode)
    assert not runtime.sessions
    wire = model.predict(" 猫 ", {"textual": {"language": "zh"}})
    assert np.linalg.norm(json.loads(wire)) == pytest.approx(1)
    assert runtime.sessions == [f"onnx/model_{filename}.onnx"]
    for key in ("image_features", "video_features", "audio_features"):
        assert runtime.feeds[0][key].shape == (0, 512)
    model.predict(Image.new("RGB", (32, 32)), IMAGE)
    assert runtime.sessions == [f"onnx/model_{filename}.onnx", f"onnx/vision_encoder_{filename}.onnx"]
    assert runtime.feeds[-1]["input_ids"].tolist() == [[2, 255999] + [258880] * 64 + [258882, 1]]
    assert runtime.feeds[-1]["image_features"].shape == (64, 512)
    model.close()
    model.close()
    with pytest.raises(RuntimeError, match="model_closed"):
        model.predict("x", TEXT)


@pytest.mark.parametrize("size,tokens", [((1, 1), 64), ((1, 1000), 70), ((1000, 1), 70), ((480, 336), 70)])
def test_gemma_patch_order_padding_and_rgb(size: tuple[int, int], tokens: int) -> None:
    image = Image.new("RGB", size, (255, 0, 32))
    feed, used = gemma.patches(image)
    pixels, pos = feed["pixel_values"][0], feed["pixel_position_ids"][0]
    assert used == tokens and pixels.shape == (630, 768) and pos.shape == (630, 2)
    assert np.allclose(pixels[: used * 9].reshape(-1, 3), [1, 0, 32 / 255])
    assert not pixels[used * 9 :].any() and (pos[used * 9 :] == -1).all()
    cols = int(pos[:, 0].max()) + 1
    assert pos[: used * 9].tolist() == [[i % cols, i // cols] for i in range(used * 9)]


@pytest.mark.parametrize("name", ["siglip2-b16-224", "siglip2-b16-224-fp16", "chinese-clip-b16-rgb"])
def test_rgb_and_token_limits(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = Capture()
    model = MODELS[name].load(Path("."), runtime)
    siglip, community = name.startswith("siglip"), name.endswith("fp16")

    def encode(self: SearchModel, text: str, filename: str = "tokenizer.json") -> list[int]:
        if siglip:
            assert (text, filename) == ("a cat", "tokenizer.json" if community else "textual/tokenizer.json")
            return [99] * 70 + [1]
        assert text == "  A   Cat! "
        return [101] + [42] * 512 + [102]

    monkeypatch.setattr(SearchModel, "_encode", encode)
    model.predict(Image.new("RGB", (3, 8), "red"), IMAGE)
    model.predict("  A   Cat! ", TEXT)
    image, text = runtime.feeds
    if community:
        assert image["pixel_values"].shape == (1, 3, 224, 224)
        assert image["pixel_values"][0, :, 0, 0].tolist() == [1, -1, -1]
        assert text["input_ids"].tolist() == [[99] * 63 + [1]]
    elif siglip:
        assert image["image"][0, 0, 0].tolist() == [255, 0, 0]
        assert text["text"].tolist() == [[99] * 63 + [1]]
    else:
        assert image["pixel_values"][0, :, 0, 0] == pytest.approx([1.9303, -1.7521, -1.4802], abs=0.001)
        assert text["input_ids"].tolist() == [[101] + [42] * 510 + [102]]
        assert len(runtime.sessions) == 1


def test_invalid_inputs_and_results() -> None:
    runtime = Capture()
    model = MODELS["embeddinggemma-2-70-q8"].load(Path("."), runtime)
    for payload in (Image.new("L", (8, 8)), Image.new("RGB", (0, 1)), "wrong slot"):
        with pytest.raises(Failure):
            model.predict(payload, IMAGE)
    with pytest.raises(Failure):
        model.predict(" \t", TEXT)
    assert not runtime.sessions
    for ids in ([2, 258880, 1], [2, 258881, 1], [2, 258884, 1], [2] + [30] * 8191 + [1]):
        with pytest.raises(Failure):
            gemma.inputs(ids)
    for value in (np.zeros((1, 768)), np.ones((1, 512)), np.ones(768), np.full((1, 768), np.nan)):
        with pytest.raises(Failure) as exc:
            _embedding(value, 768)
        assert exc.value.status == 502


@pytest.mark.parametrize("name", MODELS)
def test_real_search(name: str) -> None:
    """Opt-in local imports only. No download, credentials, or private photos."""
    root = os.environ.get("MPM_SEARCH_IMPORTS")
    if not root:
        pytest.skip("set MPM_SEARCH_IMPORTS to a directory of pinned <modelName>/ imports")
    directory = Path(root) / name
    manifest = json.loads((MANIFESTS / f"search-{name}.json").read_text("utf8"))
    for entry in manifest["files"]:
        path = directory / entry["path"]
        assert path.stat().st_size == entry["size"]
        with path.open("rb") as file:
            assert hashlib.file_digest(file, "sha256").hexdigest() == entry["sha256"]
    device = os.environ.get("MPM_SEARCH_DEVICE", "cpu")
    assert device in ("cpu", "cuda", "directml")
    model = MODELS[name].load(directory, OrtRuntime(cast(Device, device)))
    try:

        def predict(payload: str | Image.Image) -> NDArray[np.float32]:
            wire = model.predict(payload, TEXT if isinstance(payload, str) else IMAGE)
            vector = np.asarray(json.loads(wire), dtype=np.float32)
            assert vector.shape == (MODELS[name].spec.dimension,)
            assert np.linalg.norm(vector) == pytest.approx(1, abs=1e-5)
            return vector

        red, blue = predict("red"), predict("blue")
        red_image = predict(Image.new("RGB", (64, 64), "red"))
        blue_image = predict(Image.new("RGB", (64, 64), "blue"))
        assert red @ red_image > red @ blue_image
        assert blue @ blue_image > blue @ red_image
        assert predict("red") @ red > 0.9999
        if name.startswith("embeddinggemma"):
            with pytest.raises(Failure, match="invalid_input"):
                predict("<|image|>")
    finally:
        model.close()
