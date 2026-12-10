"""whenframe's model: Meta's PE core S/16 (Apache 2.0), its image tower trained further by whenframe on videos
published under CC BY or CC BY-SA only, so the model is free to use, commercial use included (docs/CREDITS.md).

Both towers are exported for OpenVINO with 8-bit weights and run on the CPU: OpenVINO computes in bfloat16 on
processors that do so natively (AMX, AVX512-BF16) and in float32 elsewhere. The towers are served by whenframe's
GitHub releases (models-4: the text tower, models-5: the image tower) and checked by their SHA-256.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import math
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

# ONNX Runtime 1.29 sends usage telemetry to Microsoft unless told not to; nothing should leave the machine
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

if TYPE_CHECKING:
    import openvino as ov


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    image_size: int
    logit_scale: float  # probability that a frame matches = sigmoid(logit_scale * cos + logit_bias)
    logit_bias: float
    vision_file: str = "onnx/vision_model.onnx"
    text_file: str = "onnx/text_model.onnx"
    image_output: str = "pooler_output"
    text_output: str = "pooler_output"
    text_length: int = 64
    pad_token: str | None = "<pad>"  # None pads with id 0
    tokenizer_file: str = "tokenizer.json"
    image_input: str = "pixel_values"
    text_input: str = "input_ids"
    text_dtype: str = "int64"
    # the files, when they are not all at the repository's main: (path in the model's folder, URL, SHA-256)
    sources: tuple[tuple[str, str, str], ...] = ()
    text_openvino: bool = False  # the text tower runs with OpenVINO too, when the image tower does
    bank_beta: float = 50.0  # query-bank correction, as tuned on DiDeMo training videos
    bank_lambda: float = 1.0
    spans_lambda: float | None = None  # its strength when moments are adaptive spans; None: as bank_lambda
    # what is said and what is heard in a search, as chosen with this model on YouCook2's and UnAV-100's tuning sets
    speech_pad: float = 0.0  # seconds before and after a frame in which what is said counts
    sound_weight: float = 2.0  # of CLAP's standardised score, added to the frames'
    # weight of the clips around each frame in its score (context.py), as chosen on the four tuning sets; 0: off
    context: float = 0.0


# the tokenizer, from PE core's own repository
PE_CORE = "https://huggingface.co/timm/PE-Core-S-16-384/resolve/3249a38eb1c432ec19231c6fe1774acb6a4e4efe"
RELEASE4 = "https://github.com/qthullie/whenframe/releases/download/models-4"  # the text tower
RELEASE5 = "https://github.com/qthullie/whenframe/releases/download/models-5"  # the image tower and the order head
MODEL = "pe-core-s16-240-open"

MODELS = {
    # PE core S/16 at 240 pixels. The query bank's beta and strength were tuned with this text tower. The scale and
    # bias only set how sure a result is shown, not the ranking: on DiDeMo training videos the image tower never learnt
    # from, each description's first fifty frames get the spread of the logits earlier versions showed.
    MODEL: ModelSpec(
        repo="whenframe/pe-core-s16-240-open",
        image_size=240,
        logit_scale=157.7752,
        logit_bias=-31.9426,
        vision_file="onnx/vision_model_int8.xml",
        text_file="onnx/text_model_int8.xml",
        image_output="image_embeds",
        text_output="text_embeds",
        text_length=32,
        pad_token=None,
        text_openvino=True,
        bank_beta=20.0,
        bank_lambda=0.5,
        spans_lambda=0.5,
        # as chosen with PE core S/16 on YouCook2's and UnAV-100's tuning sets
        speech_pad=5.0,
        sound_weight=1.5,
        context=0.5,
        sources=(
            (
                "tokenizer.json",
                f"{PE_CORE}/tokenizer.json",
                "43d4281659ce30b6aca2c7485944b3d73925bb7f87c7234daf3b6b094a6d618c",
            ),
            (
                "onnx/text_model_int8.xml",
                f"{RELEASE4}/pe-core-s16-240-text-int8.xml",
                "38e230d65c782b6595a1d199504379ac8f8abc97cc35a3bc570a9382e66daf97",
            ),
            (
                "onnx/text_model_int8.bin",
                f"{RELEASE4}/pe-core-s16-240-text-int8.bin",
                "898dde4ea0fc755b7d7c50ba78a44edce2607d6d7904e9f3ba47f339e72a6b1a",
            ),
            (
                "onnx/vision_model_int8.xml",
                f"{RELEASE5}/pe-core-s16-240-open-vision-int8.xml",
                "aa721b9bace3b1073d5ca8eb40d691958a2c05721b36b2c4a4477211822a0fc8",
            ),
            (
                "onnx/vision_model_int8.bin",
                f"{RELEASE5}/pe-core-s16-240-open-vision-int8.bin",
                "438734276cac41ffc7a570afce6f779a23a6ba456f678fe498741388129dee61",
            ),
        ),
    ),
}


def cache_dir() -> Path:
    root = os.environ.get("WHENFRAME_CACHE") or Path.home() / ".cache" / "whenframe"
    return Path(root)


def model_folder(repo: str) -> Path:
    """Where a model's files are kept in the cache."""
    return cache_dir() / "models" / repo.replace("/", "--")


def fetch(spec: ModelSpec) -> Path:
    """Download the model files once into the cache and return their folder."""
    if spec.sources:
        folder = model_folder(spec.repo)
        for name, url, digest in spec.sources:
            download(url, folder / name, digest)
        return folder
    return fetch_files(spec.repo, (spec.tokenizer_file, spec.vision_file, spec.text_file))


def download(url: str, dest: Path, sha256: str = "") -> None:
    """A file, once: written next to its place and moved there whole, after its SHA-256 is checked when given."""
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink()
        raise OSError(f"{url}: SHA-256 {h.hexdigest()}, expected {sha256}")
    tmp.replace(dest)


def fetch_files(repo: str, names: tuple[str, ...]) -> Path:
    """Download files of a Hugging Face repository once into the cache and return their folder."""
    folder = model_folder(repo)
    for name in names:
        download(f"https://huggingface.co/{repo}/resolve/main/{name}", folder / name)
    return folder


def ort_session(model: Path | bytes, threads: int | None = None) -> ort.InferenceSession:
    """An ONNX Runtime session on the CPU, from a file or the model's bytes."""
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # idle threads sleep instead of spinning: as fast here, and less CPU burnt on a shared machine
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    source = model if isinstance(model, bytes) else str(model)
    return ort.InferenceSession(source, opts, providers=["CPUExecutionProvider"])


BACKENDS = ("auto", "onnxruntime", "openvino")


def backend_name(name: str | None = None) -> str:
    """The runtime of the image tower: the one asked for, else $WHENFRAME_BACKEND, else OpenVINO if installed."""
    name = name or os.environ.get("WHENFRAME_BACKEND") or "auto"
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; one of {', '.join(BACKENDS)}")
    if name != "auto":
        return name
    return "openvino" if importlib.util.find_spec("openvino") else "onnxruntime"


def _import_openvino() -> ModuleType:
    """OpenVINO, without the usage report its model converter sends to Google Analytics on import.

    `import openvino` loads openvino.tools.ovc, which sends an "import" event through
    the openvino_telemetry package; when that package cannot be imported, OpenVINO
    uses a silent stub of its own instead.
    """
    sys.modules.setdefault("openvino_telemetry", None)  # type: ignore[arg-type]  # a None entry makes the import fail
    return importlib.import_module("openvino")


class OnnxRuntimeTower:
    """A tower run by ONNX Runtime, on any number of inputs at once or, if its graph says so, one at a time."""

    precision = "f32"

    def __init__(self, path: Path, input: str, output: str, threads: int | None):
        self._session = ort_session(path, threads)
        self._input, self._output = input, output
        self.one_at_a_time: bool = next(i for i in self._session.get_inputs() if i.name == input).shape[0] == 1
        self.dim: int = next(o for o in self._session.get_outputs() if o.name == output).shape[-1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.one_at_a_time:
            return np.concatenate([self._run(x[i : i + 1]) for i in range(len(x))])
        return self._run(x)

    def _run(self, x: np.ndarray) -> np.ndarray:
        out: np.ndarray = self._session.run([self._output], {self._input: x})[0]
        return out


class OpenVinoTower:
    """A tower compiled by OpenVINO, in the precision OpenVINO picks for this processor.

    A graph that takes one input at a time runs several at once, each in a request
    of its own (OpenVINO's throughput mode), which costs less CPU time per frame
    than one request after another.
    """

    def __init__(self, path: Path, input: str, output: str, threads: int | None):
        ov = _import_openvino()
        core = ov.Core()
        model = core.read_model(str(path))
        batch = model.input(input).get_partial_shape()[0]
        self.one_at_a_time: bool = batch.is_static and batch.get_length() == 1
        config: dict[str, int | str] = {"INFERENCE_NUM_THREADS": threads} if threads else {}
        if self.one_at_a_time:
            config["PERFORMANCE_HINT"] = "THROUGHPUT"
        self._compiled = core.compile_model(model, "CPU", config)
        self._output = self._compiled.output(output)
        self.dim: int = self._output.get_partial_shape()[-1].get_length()
        self.precision: str = self._compiled.get_property("INFERENCE_PRECISION_HINT").get_type_name()  # bf16, f32
        if self.one_at_a_time:
            requests = self._compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS")
            self._queue = ov.AsyncInferQueue(self._compiled, requests)
            self._queue.set_callback(self._done)
            self._out: dict[int, np.ndarray] = {}

    def _done(self, request: ov.InferRequest, i: int) -> None:
        self._out[i] = request.get_tensor(self._output).data.copy()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self.one_at_a_time:
            out: np.ndarray = self._compiled(x)[self._output]
            return out
        self._out.clear()
        for i in range(len(x)):
            self._queue.start_async({0: x[i : i + 1]}, i)
        self._queue.wait_all()
        return np.concatenate([self._out[i] for i in range(len(x))])


Tower = OnnxRuntimeTower | OpenVinoTower


def normalize(x: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length."""
    unit: np.ndarray = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return unit


class Encoder:
    def __init__(
        self,
        model: str = MODEL,
        folder: str | Path | None = None,
        threads: int | None = None,
        backend: str | None = None,
    ):
        self.name = model
        self.spec = MODELS[model]
        self.backend = backend_name(backend)
        folder = Path(folder) if folder else fetch(self.spec)
        self._vision_path = folder / self.spec.vision_file
        self._text_path = folder / self.spec.text_file
        self._threads = threads
        self._tokenizer = Tokenizer.from_file(str(folder / self.spec.tokenizer_file))
        # fixed-length input ending with the end-of-text token, as the model was trained
        n = self.spec.text_length
        pad = self.spec.pad_token
        self._tokenizer.enable_truncation(n)
        self._tokenizer.enable_padding(length=n, pad_id=self._tokenizer.token_to_id(pad) if pad else 0)

    @property
    def size(self) -> int:
        return self.spec.image_size

    @functools.cached_property
    def images(self) -> Tower:
        """The image tower, loaded on first use: searching only needs the text tower."""
        openvino = self.backend == "openvino"
        return self._tower(self._vision_path, self.spec.image_input, self.spec.image_output, openvino)

    @functools.cached_property
    def _text_tower(self) -> Tower:
        """The text tower, loaded on first use: only a search needs it."""
        openvino = self.backend == "openvino" and self.spec.text_openvino
        return self._tower(self._text_path, self.spec.text_input, self.spec.text_output, openvino)

    def _tower(self, path: Path, input: str, output: str, openvino: bool) -> Tower:
        # a tower exported for OpenVINO (.xml) runs with it whatever the backend
        runtime = OpenVinoTower if openvino or path.suffix == ".xml" else OnnxRuntimeTower
        return runtime(path, input, output, self._threads)

    def encode_images(self, frames: np.ndarray, batch: int = 32) -> np.ndarray:
        """uint8 (n, size, size, 3) RGB -> unit vectors (n, d)."""
        out = []
        for i in range(0, len(frames), batch):
            x = frames[i : i + batch].astype(np.float32)
            x = x / 127.5 - 1.0
            out.append(self.images(np.ascontiguousarray(x.transpose(0, 3, 1, 2))))
        if not out:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.concatenate(out))

    def tokenize(self, texts: list[str]) -> np.ndarray:
        return np.array([e.ids for e in self._tokenizer.encode_batch(texts)], dtype=self.spec.text_dtype)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return normalize(self._text_tower(self.tokenize(texts)))

    @property
    def dim(self) -> int:
        return self.images.dim

    def probability(self, cos: float) -> float:
        """The model's estimate that a frame matches the text, from their cosine."""
        z = self.spec.logit_scale * cos + self.spec.logit_bias
        return 1.0 / (1.0 + math.exp(-z))
