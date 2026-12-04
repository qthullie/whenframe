"""The two runtimes of the image tower give the same embeddings, on a tiny model built here."""

import importlib.util

import numpy as np
import pytest

from whenframe import encoder as enc

onnx = pytest.importorskip("onnx")


WEIGHTS = np.array([[1, 0, 2, 1], [0, 1, 1, -1], [1, 1, 0, 2]], dtype=np.float32)


def save_tower(path, batch, image="pixel_values", output="pooler_output"):
    """A 3-channel mean followed by a 3x4 matrix, saved as an ONNX image tower taking `batch` images."""
    from onnx import TensorProto, helper, numpy_helper

    graph = helper.make_graph(
        [helper.make_node("ReduceMean", [image, "axes"], ["mean"], keepdims=0),
         helper.make_node("MatMul", ["mean", "weights"], [output])],
        "tiny",
        [helper.make_tensor_value_info(image, TensorProto.FLOAT, [batch, 3, 8, 8])],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [batch, 4])],
        [numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes"),
         numpy_helper.from_array(WEIGHTS, "weights")],
    )  # fmt: skip
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    """A folder holding a tiny image tower and a tokenizer, as a model of the encoder's list."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    save_tower(tmp_path / "onnx" / "vision_model.onnx", "n")
    Tokenizer(WordLevel({"<pad>": 0, "[UNK]": 1}, unk_token="[UNK]")).save(str(tmp_path / "tokenizer.json"))
    monkeypatch.setitem(enc.MODELS, "tiny", enc.ModelSpec("test/tiny", 8, 10.0, 0.0))
    # the same tower in an export that takes one image at a time, under other names (as So400m's)
    save_tower(tmp_path / "visual" / "model.onnx", 1, image="image", output="embedding")
    one = enc.ModelSpec("test/tiny", 8, 10.0, 0.0, vision_file="visual/model.onnx", image_input="image",
                        image_output="embedding")  # fmt: skip
    monkeypatch.setitem(enc.MODELS, "tiny-one", one)
    return tmp_path


def frames(n=5):
    return np.random.default_rng(0).integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)


def test_onnxruntime(tiny):
    e = enc.Encoder("tiny", folder=tiny, backend="onnxruntime")
    x = frames()
    mean = (x.astype(np.float32) / 127.5 - 1.0).mean(axis=(1, 2))
    want = mean @ WEIGHTS
    want /= np.linalg.norm(want, axis=1, keepdims=True)
    assert e.dim == 4 and e.images.precision == "f32"
    np.testing.assert_allclose(e.encode_images(x), want, atol=1e-5)


@pytest.mark.parametrize("backend", ["onnxruntime", "openvino"])
def test_a_tower_taking_one_image_at_a_time(tiny, backend):
    if backend == "openvino" and importlib.util.find_spec("openvino") is None:
        pytest.skip("OpenVINO is not installed")
    want = enc.Encoder("tiny", folder=tiny, backend="onnxruntime").encode_images(frames(7))
    one = enc.Encoder("tiny-one", folder=tiny, backend=backend)
    got = one.encode_images(frames(7), batch=4)
    assert one.images.one_at_a_time and got.shape == (7, 4)
    assert (want * got).sum(axis=1).min() > 0.999  # in order, whatever the batch


def test_texts_are_cleaned_as_each_model_was_trained():
    assert enc.clean("A Dog, jumps_into the pool!", "lower") == "a dog, jumps_into the pool!"
    assert enc.clean("A Dog, jumps_into  the pool!", "canonical") == "a dog jumps into the pool"
    assert enc.clean("Tom &amp; Jerry", "canonical") == "tom jerry"
    assert enc.clean("A Dog", "none") == "A Dog"


@pytest.mark.skipif(importlib.util.find_spec("openvino") is None, reason="OpenVINO is not installed")
def test_openvino_matches_onnxruntime(tiny):
    a = enc.Encoder("tiny", folder=tiny, backend="onnxruntime").encode_images(frames())
    openvino = enc.Encoder("tiny", folder=tiny, backend="openvino")
    b = openvino.encode_images(frames())
    assert openvino.images.precision in ("f32", "bf16", "f16")
    assert (a * b).sum(axis=1).min() > 0.999  # bfloat16 on processors that have it
    from openvino.tools.ovc import telemetry_utils

    assert telemetry_utils.tm.__name__.endswith("telemetry_stub")  # OpenVINO's silent stand-in


def test_backend_names(monkeypatch):
    monkeypatch.delenv("WHENFRAME_BACKEND", raising=False)
    has_openvino = importlib.util.find_spec("openvino") is not None
    assert enc.backend_name() == ("openvino" if has_openvino else "onnxruntime")
    assert enc.backend_name("onnxruntime") == "onnxruntime"
    monkeypatch.setenv("WHENFRAME_BACKEND", "onnxruntime")
    assert enc.backend_name() == "onnxruntime"
    with pytest.raises(ValueError):
        enc.backend_name("tensorflow")


def test_a_download_is_kept_only_when_its_digest_matches(tmp_path):
    import hashlib

    src = tmp_path / "src.bin"
    src.write_bytes(b"whenframe")
    bad = tmp_path / "bad" / "f.bin"
    with pytest.raises(OSError, match="SHA-256"):
        enc.download(src.as_uri(), bad, "0" * 64)
    assert not bad.exists() and not bad.with_suffix(".bin.part").exists()
    good = tmp_path / "good" / "f.bin"
    enc.download(src.as_uri(), good, hashlib.sha256(b"whenframe").hexdigest())
    assert good.read_bytes() == b"whenframe"


def test_a_new_librarys_encoders_come_from_fixed_revisions_and_whenframes_releases():
    """The files of SigLIP 2 B/16 and PE core B/16 as measured: Hugging Face at fixed revisions, PE core B/16's image
    tower from the release models-1 and both text towers in 8 bits from models-2, which the workflow Models built to
    the bytes measured (models/pe-core-b16/check.json, results/round12_towers.json)."""
    import json
    from pathlib import Path

    root = Path(__file__).parents[1]
    towers = json.loads((root / "results" / "round12_towers.json").read_text())
    for model in ("siglip2-base", "pe-core-b16"):
        spec = enc.MODELS[model]
        sources = {name: (url, digest) for name, url, digest in spec.sources}
        bins = {f.removesuffix(".xml") + ".bin" for f in (spec.vision_file, spec.text_file) if f.endswith(".xml")}
        assert set(sources) == {spec.tokenizer_file, spec.text_file, spec.vision_file} | bins, model
        for url, digest in sources.values():
            assert len(digest) == 64 and "/resolve/main/" not in url
            assert url.startswith(("https://huggingface.co/", enc.RELEASE + "/", enc.RELEASE2 + "/"))
        for ext in ("xml", "bin"):
            pinned = towers[model]["release_sha256"][f"text_model_int8.{ext}"]
            assert ext == "xml" or pinned == towers[model]["sha256"][f"text_model_int8.{ext}"]  # the weights measured
            want = (f"{enc.RELEASE2}/{model}-text-int8.{ext}", pinned)
            assert sources[f"onnx/text_model_int8.{ext}"] == want
    measured = json.loads((root / "models" / "pe-core-b16" / "check.json").read_text())
    pe = {name: (url, digest) for name, url, digest in enc.MODELS["pe-core-b16"].sources}
    for f in ("vision_model_one.xml", "vision_model_one.bin"):
        assert pe[f"onnx/{f}"] == (f"{enc.RELEASE}/pe-core-b16-vision.{f.split('.')[-1]}", measured["sha256"][f])


def test_a_text_tower_saved_for_openvino_runs_with_it_whatever_the_backend(tiny, monkeypatch):
    """As both text towers in 8 bits: a tower in ONNX runs with the backend asked for."""
    used = []

    class Tower:
        def __init__(self, path, *args):
            used.append((type(self).__name__, path.suffix))

        def __call__(self, ids):
            return np.ones((len(ids), 4), np.float32)

    monkeypatch.setattr(enc, "OpenVinoTower", type("OpenVinoTower", (Tower,), {}))
    monkeypatch.setattr(enc, "OnnxRuntimeTower", type("OnnxRuntimeTower", (Tower,), {}))
    eight = enc.ModelSpec("test/tiny", 8, 10.0, 0.0, text_file="onnx/text.xml", text_openvino=True)
    monkeypatch.setitem(enc.MODELS, "tiny-text8", eight)
    enc.Encoder("tiny-text8", folder=tiny, backend="onnxruntime").encode_texts(["a"])
    enc.Encoder("tiny", folder=tiny, backend="onnxruntime").encode_texts(["a"])
    assert used == [("OpenVinoTower", ".xml"), ("OnnxRuntimeTower", ".onnx")]


@pytest.mark.skipif(importlib.util.find_spec("openvino") is None, reason="OpenVINO is not installed")
def test_a_tower_exported_for_openvino_runs_with_it_whatever_the_backend(tiny, monkeypatch):
    """As PE core B/16's image tower, which exists only for OpenVINO: SigLIP 2's may run with ONNX Runtime."""
    ov = enc._import_openvino()
    ov.save_model(ov.Core().read_model(str(tiny / "onnx" / "vision_model.onnx")), str(tiny / "onnx" / "tiny.xml"))
    monkeypatch.setitem(enc.MODELS, "tiny-xml", enc.ModelSpec("test/tiny", 8, 10.0, 0.0, vision_file="onnx/tiny.xml"))
    e = enc.Encoder("tiny-xml", folder=tiny, backend="onnxruntime")
    want = enc.Encoder("tiny", folder=tiny, backend="onnxruntime").encode_images(frames())
    assert isinstance(e.images, enc.OpenVinoTower) and (want * e.encode_images(frames())).sum(axis=1).min() > 0.999
