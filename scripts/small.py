"""The thirteenth to sixteenth rounds (docs/PROTOCOL.md): PE core S/16 and T/16 for a small model (S/16 read at 256
pixels in the fifteenth, at 240 in the sixteenth), PE core L/14 for a large one, exported here.

    python scripts/small.py sample --annotations didemo_train.json --videos DIR --folder CHECK
    TORCH_PYTHON -I scripts/small.py export --model pe-core-s16-224 --folder CHECK --out DIR   # PyTorch, open_clip
    python scripts/small.py check --folder DIR                     # the export against open_clip, before any number
    NNCF_PYTHON -I scripts/small.py compress --folder DIR          # both towers in 8 bits, for OpenVINO
    NNCF_PYTHON -I scripts/small.py compress --folder DIR --text-only   # L/14: its text tower alone
    python scripts/small.py one --folder DIR                       # L/14: its image tower in float, for OpenVINO
    python scripts/small.py install --folder DIR                   # into whenframe's cache, as MODELS names it
    python scripts/small.py measured --model M --folder DIR        # what `release` compares with (L/14, S/16 at 240)
    python scripts/small.py release --model M --out DIR            # built again for the release models-3 or models-4

`sample` decodes the ninth round's 16 frames of DiDeMo's tuning videos (the middle cached frame of the first 16
videos with a description) at 224, 240, 256 and 384 pixels, squashed as the tool squashes frames, with one description
of each and five more sentences for the tokenizer alone (scripts/pe_core.py's).

`export` runs where PyTorch and open_clip are installed (not whenframe's dependencies): open_clip's PE-Core-S-16-384
or T-16-384 with timm's weights at a fixed revision, read into memory, the image tower set to the candidate's size as
timm resizes its positions, its rotary embedding written as scripts/pe_core.py's fast_rope writes it (the same
arithmetic, fewer operations); then the image tower and the text tower exported to ONNX in float32, the reference's
embeddings of the sample, its token ids and its logit scale beside them, and timm's tokenizer at the same revision.

`check` compares, as the protocol fixes it: the token ids whenframe's tokenizer gives must be open_clip's, and each
embedding of the export (ONNX Runtime, float32) at a cosine of at least 0.999 to the reference's.

`compress` saves both towers for OpenVINO with their weights in 8 bits (scripts/text8.py's compression, each tower in
a process of its own); `install` puts them, with the tokenizer, where whenframe's cache keeps the model (a second name
for each file, so as not to hold it twice, or a copy where that fails).

PE core L/14 keeps its image tower in float, as PE core B/16's (`one`: saved for OpenVINO one frame at a time, as
scripts/pe_core.py's `one` saves B/16's, and its embeddings of the sample compared with the reference's); only its
text tower's weights go to 8 bits (`compress --text-only`). Its weights, 2.7 GB in float32, are held once in memory.

PE core L/14's towers are the large model's, which whenframe downloads from its release models-3, and PE core S/16's
at 240 pixels the small model's, from models-4 (with the text tower for a browser, `web`): `release` builds them again
where that release is published (.github/workflows/models.yml), by the steps the fourteenth or sixteenth round
measured them through, and checks them against the towers measured, whose embeddings of fixed inputs and files'
SHA-256 `measured` wrote (models/MODEL/check.npz and check.json).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# the candidates: open_clip's model and timm's weights at the revision read, and the image size
TIMM = {
    "PE-Core-S-16-384": ("timm/PE-Core-S-16-384", "3249a38eb1c432ec19231c6fe1774acb6a4e4efe"),
    "PE-Core-T-16-384": ("timm/PE-Core-T-16-384", "7fe539ed578ac49a1c2b4f946e4b0747704c825a"),
    "PE-Core-L-14-336": ("timm/PE-Core-L-14-336", "8eff41b3f687e50a323662c2dda5eb3588c6dd35"),  # fourteenth round
}
CANDIDATES = {
    "pe-core-s16-224": ("PE-Core-S-16-384", 224),
    "pe-core-s16-384": ("PE-Core-S-16-384", 384),
    "pe-core-t16-224": ("PE-Core-T-16-384", 224),
    "pe-core-t16-384": ("PE-Core-T-16-384", 384),
    "pe-core-l14-224": ("PE-Core-L-14-336", 224),  # 256 patches of 14 pixels
    "pe-core-s16-256": ("PE-Core-S-16-384", 256),  # fifteenth round: 256 patches of 16 pixels
    "pe-core-s16-240": ("PE-Core-S-16-384", 240),  # sixteenth round: 225 patches
}
SIZES = (224, 240, 256, 384)
TEXT_LENGTH = 32
MIN_COSINE = 0.999
VISION, TEXT = "onnx/vision_model.onnx", "onnx/text_model.onnx"
VISION8, TEXT8 = "onnx/vision_model_int8.xml", "onnx/text_model_int8.xml"
ONE = "onnx/vision_model_one.xml"  # an image tower in float, one frame at a time (PE core B/16's and L/14's)
WEB = "onnx/text_model_web.onnx"  # the text tower for a browser: TEXT8's 8-bit weights, in ONNX
# the towers whenframe's releases serve: each one's release, the steps after `export` and `check` that built the towers
# measured, the image tower `measured` and `release` embed fixed images with, and each file published, by its name in
# the release; what `release` compares them with is in models/MODEL (`measured`)
RELEASES = {
    "pe-core-l14-224": {  # the large model's (fourteenth round)
        "name": "PE core L/14", "release": "models-3", "round": "fourteenth",
        "steps": (["one"], ["compress", "--text-only"]), "image": ONE,
        "assets": {"pe-core-l14-224-vision.xml": ONE, "pe-core-l14-224-vision.bin": ONE.replace(".xml", ".bin"),
                   "pe-core-l14-224-text-int8.xml": TEXT8,
                   "pe-core-l14-224-text-int8.bin": TEXT8.replace(".xml", ".bin")},
    },
    "pe-core-s16-240": {  # the small model's (sixteenth round), with its text tower for a browser
        "name": "PE core S/16", "release": "models-4", "round": "sixteenth",
        "steps": (["compress"], ["web"]), "image": VISION8,
        "assets": {"pe-core-s16-240-vision-int8.xml": VISION8,
                   "pe-core-s16-240-vision-int8.bin": VISION8.replace(".xml", ".bin"),
                   "pe-core-s16-240-text-int8.xml": TEXT8,
                   "pe-core-s16-240-text-int8.bin": TEXT8.replace(".xml", ".bin"),
                   "pe-core-s16-240-text-web.onnx": WEB, "pe-core-s16-240-merges.txt": "merges.txt"},
    },
}  # fmt: skip
RELEASE_MODEL = "pe-core-l14-224"  # `measured` and `release` without --model: the release models-3's, as it was built
RELEASE_MIN_COSINE = 0.99999  # as the release models-1's check


def sample(args) -> None:
    import didemo
    from pe_core import EXTRA

    from whenframe.video import sample_frames

    out = Path(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    base = np.load(ROOT / "results" / "cache" / "didemo_train_openvino.npz")
    names = [str(n) for n in base["names"]]
    frozen, queries, _ = didemo.load("train", args.annotations)
    said = {}
    for q in queries:
        said.setdefault(frozen.names[q["video"]] if isinstance(q["video"], int) else q["video"], []).append(q["text"])
    frames = {size: [] for size in SIZES}
    texts, picked = [], []
    for v, name in enumerate(names):
        if len(texts) == 16:
            break
        path = Path(args.videos) / name
        path = path if path.exists() else path.with_name(f"{name}.mp4")
        if not path.exists() or name not in said:
            continue
        want = base["times"][base["starts"][v] : base["starts"][v] + base["counts"][v]]
        at_size = {}
        for size in SIZES:
            t, f = sample_frames(path, 1.0, size)
            at = np.flatnonzero(np.round(t, 3) == np.round(want[len(want) // 2], 3))
            if len(at):
                at_size[size] = (f[at[0]], float(t[at[0]]))
        if len(at_size) == len(SIZES):
            for size in SIZES:
                frames[size].append(at_size[size][0])
            texts.append(said[name][0])
            picked.append([name, at_size[SIZES[0]][1]])
    for size in SIZES:
        np.save(out / f"frames_{size}.npy", np.stack(frames[size]))
    (out / "texts.json").write_text(json.dumps(texts + EXTRA, indent=1))
    (out / "picked.json").write_text(json.dumps(picked, indent=1))
    print(f"{len(texts)} frames at {SIZES} pixels, {len(texts)} descriptions and {len(EXTRA)} more sentences in {out}")


def load_open_clip(name: str):
    """open_clip's model with timm's weights at the revision fixed above, read into memory (never to disk)."""
    import open_clip
    from safetensors.torch import load

    repo, revision = TIMM[name]
    t0 = time.time()
    with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/open_clip_model.safetensors") as r:  # noqa: S310
        data = r.read()
    print(f"{repo}: {len(data) / 1e6:.0f} MB read into memory in {time.time() - t0:.0f} s", flush=True)
    weights = load(data)
    del data  # the weights once in memory, not three times (2.7 GB for L/14)
    model = open_clip.create_model(name, pretrained=None)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


def set_size(visual, size: int) -> None:
    """The image tower at `size` pixels: timm resizes its absolute positions and its rotary embedding's grid."""
    trunk = getattr(visual, "trunk", visual)
    current = trunk.patch_embed.img_size
    if tuple(current) != (size, size):
        trunk.set_input_size(img_size=size)


class TextTower:
    """open_clip's encode_text as a module, for the export: token ids in, the text's embedding out (not normalised,
    as the tool normalises)."""

    def __new__(cls, model):
        import torch

        class Tower(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, input_ids):
                return self.model.encode_text(input_ids)

        return Tower(model)


def export(args) -> None:
    import open_clip
    import torch
    from pe_core import cosines, fast_rope

    torch.set_num_threads(4)
    name, size = CANDIDATES[args.model]
    repo, revision = TIMM[name]
    here, out = Path(args.folder), Path(args.out)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    model = load_open_clip(name)
    set_size(model.visual, size)
    frames = np.load(here / f"frames_{size}.npy")
    texts = json.loads((here / "texts.json").read_text())
    x = torch.from_numpy(frames.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()  # PE's [-1, 1]
    ids = open_clip.get_tokenizer(name)(texts)
    assert ids.shape[1] == TEXT_LENGTH, ids.shape
    with torch.no_grad():
        ref_images = model.encode_image(x).numpy()
        ref_texts = model.encode_text(ids).numpy()
    layers = fast_rope(model.visual)
    with torch.no_grad():
        fast = model.encode_image(x).numpy()
    info = {"model": args.model, "open_clip": name, "repo": repo, "revision": revision, "size": size,
            "torch": torch.__version__, "open_clip_version": open_clip.__version__,
            "logit_scale": float(model.logit_scale.exp().detach()),
            "fast_rope": {"layers": layers, "cosine_min": float(cosines(fast, ref_images).min())},
            "weights": {"image": sum(p.numel() for p in model.visual.parameters()),
                        "all": sum(p.numel() for p in model.parameters())}}  # fmt: skip
    with torch.no_grad():
        torch.onnx.export(model.visual, (x[:2],), str(out / VISION), input_names=["pixel_values"],
                          output_names=["image_embeds"], opset_version=18, dynamo=False,
                          dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}})  # fmt: skip
        torch.onnx.export(TextTower(model), (ids[:2],), str(out / TEXT), input_names=["input_ids"],
                          output_names=["text_embeds"], opset_version=18, dynamo=False,
                          dynamic_axes={"input_ids": {0: "batch"}, "text_embeds": {0: "batch"}})  # fmt: skip
    np.save(out / "ref_images.npy", ref_images)
    np.save(out / "ref_texts.npy", ref_texts)
    np.save(out / "ref_ids.npy", ids.numpy())
    shutil.copy(here / f"frames_{size}.npy", out / "frames.npy")
    shutil.copy(here / "texts.json", out / "texts.json")
    with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json") as r:  # noqa: S310
        (out / "tokenizer.json").write_bytes(r.read())
    (out / "export.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


def check(args) -> None:
    """The export against the reference, as the protocol fixes it; writes check.json in the folder."""
    import onnxruntime as ort

    from whenframe.encoder import Encoder

    folder = Path(args.folder)
    info = json.loads((folder / "export.json").read_text())
    texts = json.loads((folder / "texts.json").read_text())
    ids = Encoder(info["model"], folder=folder).tokenize(texts)  # the tool's own tokenisation (towers not loaded)
    ids_equal = bool(np.array_equal(ids.astype(np.int64), np.load(folder / "ref_ids.npy")))
    from pe_core import cosines

    frames = np.load(folder / "frames.npy")
    x = (frames.astype(np.float32) / 127.5 - 1.0).transpose(0, 3, 1, 2)
    images = ort.InferenceSession(str(folder / VISION)).run(["image_embeds"], {"pixel_values": x})[0]
    text = ort.InferenceSession(str(folder / TEXT)).run(["text_embeds"], {"input_ids": ids.astype(np.int64)})[0]
    result = {"ids_equal": ids_equal,
              "image_cosine_min": float(cosines(images, np.load(folder / "ref_images.npy")).min()),
              "text_cosine_min": float(cosines(text, np.load(folder / "ref_texts.npy")).min())}  # fmt: skip
    result["passed"] = ids_equal and min(result["image_cosine_min"], result["text_cosine_min"]) >= MIN_COSINE
    (folder / "check.json").write_text(json.dumps(result, indent=1))
    print(info["model"], result)
    if not result["passed"]:
        sys.exit("the export is not the reference: the protocol leaves this size out")


def compress(args) -> None:
    """Both towers for OpenVINO with their weights in 8 bits, each compressed in a process of its own (or the text
    tower alone, `--text-only`)."""
    folder = Path(args.folder)
    towers = ((TEXT, TEXT8),) if args.text_only else ((VISION, VISION8),) if args.vision_only else (
        (VISION, VISION8), (TEXT, TEXT8))  # fmt: skip
    for source, dest in towers:
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "text8.py"), "compress", "--source",
                        str(folder / source), "--out", str(folder / dest)], check=True)  # fmt: skip
        sizes = sum(p.stat().st_size for p in (folder / dest, (folder / dest).with_suffix(".bin")))
        print(f"{dest}: {sizes / 1e6:.1f} MB", flush=True)


def one(args) -> None:
    """The image tower in float for OpenVINO, fixed to one frame at a time, as scripts/pe_core.py's `one` saves
    PE core B/16's; its embeddings of the sample against the reference's (one.json)."""
    from pe_core import _openvino, cosines

    ov = _openvino()
    folder = Path(args.folder)
    size = json.loads((folder / "export.json").read_text())["size"]
    model = ov.Core().read_model(str(folder / VISION))
    model.reshape({"pixel_values": [1, 3, size, size]})
    ov.save_model(model, str(folder / ONE), compress_to_fp16=False)
    del model
    frames = np.load(folder / "frames.npy")
    x = (frames.astype(np.float32) / 127.5 - 1.0).transpose(0, 3, 1, 2)
    compiled = ov.Core().compile_model(str(folder / ONE), "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    got = np.concatenate([compiled(x[i : i + 1])[0] for i in range(len(x))])
    files = (folder / ONE, (folder / ONE).with_suffix(".bin"))
    result = {"cosine_min": float(cosines(got, np.load(folder / "ref_images.npy")).min()),
              "mb": sum(p.stat().st_size for p in files) / 1e6}  # fmt: skip
    (folder / "one.json").write_text(json.dumps(result, indent=1))
    print(f"saved {folder / ONE}: {json.dumps(result)}")


def install(args) -> None:
    """The towers the tool reads and the tokenizer where whenframe's cache keeps the model (MODELS[model].repo)."""
    import os

    from whenframe.encoder import MODELS, cache_dir

    folder = Path(args.folder)
    info = json.loads((folder / "export.json").read_text())
    spec = MODELS[info["model"]]
    dest = cache_dir() / "models" / spec.repo.replace("/", "--")
    for name in ("tokenizer.json", spec.vision_file, spec.vision_file.replace(".xml", ".bin"), spec.text_file,
                 spec.text_file.replace(".xml", ".bin")):  # fmt: skip
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        (dest / name).unlink(missing_ok=True)
        try:
            os.link(folder / name, dest / name)
        except OSError:
            shutil.copy(folder / name, dest / name)
    total = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"{info['model']}: installed in {dest}, {total / 1e6:.1f} MB")


def compressed_weights(xml: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Each weight NNCF compressed in an OpenVINO model (INT8_ASYM): its 8-bit values, zero points and scales, by the
    name of the ONNX initializer it was converted from; OpenVINO computes the weight as (q - zero point) * scale."""
    from pe_core import _openvino

    model = _openvino().Core().read_model(str(xml))
    out = {}
    for op in model.get_ordered_ops():
        name = op.get_friendly_name()
        if op.get_type_name() != "Constant" or op.get_output_element_type(0).get_type_name() != "u8":
            continue
        if name.endswith("/zero_point"):
            continue
        (convert,) = [t.get_node() for t in op.output(0).get_target_inputs()]
        (subtract,) = [t.get_node() for t in convert.output(0).get_target_inputs()]
        (multiply,) = [t.get_node() for t in subtract.output(0).get_target_inputs()]
        assert (subtract.get_type_name(), multiply.get_type_name()) == ("Subtract", "Multiply"), name

        def other(node, source):
            inputs = [i.get_source_output().get_node() for i in node.inputs()]
            (x,) = [n for n in inputs if n.get_friendly_name() != source.get_friendly_name()]
            while x.get_type_name() == "Convert":  # the zero point, converted before the subtraction
                x = x.input(0).get_source_output().get_node()
            return x.get_data()

        zero, scale = other(subtract, convert), other(multiply, subtract)
        out[name] = (op.get_data().copy(), zero.copy(), scale.astype(np.float32))
    return out


def web(args) -> None:
    """The text tower for a browser (onnxruntime-web): the float32 export's graph with the 8-bit weights the tool
    runs (TEXT8). Each compressed weight is kept as its 8-bit values, zero points and scales and dequantized before
    its product as OpenVINO dequantizes it, (q - zero point) * scale; the token embeddings after the lookup, only the
    rows of the description's tokens, so that the table stays in 8 bits in memory. Writes onnx/text_model_web.onnx
    and checks it with ONNX Runtime against the 8-bit tower as OpenVINO runs it (web.json)."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
    from pe_core import cosines

    from whenframe.encoder import Encoder

    folder = Path(args.folder)
    weights = compressed_weights(folder / TEXT8)
    model = onnx.load(str(folder / TEXT))
    graph = model.graph
    floats = {i.name: i for i in graph.initializer}
    first, inits = [], []
    for name, (q, zero, scale) in weights.items():
        w = numpy_helper.to_array(floats[name])
        assert w.shape == q.shape, (name, w.shape, q.shape)
        deq = (q.astype(np.float32) - zero.astype(np.float32)) * scale
        # within a step of its channel (half a step, and the scale's own rounding to 16 bits): this weight's 8 bits
        assert (np.abs(deq - w) <= scale + 1e-7).all(), f"{name}: not this weight's 8 bits"
        axis = 1 if zero.shape[0] == 1 else 0
        z, s = zero.reshape(-1), scale.reshape(-1)
        graph.initializer.remove(floats[name])
        inits += [numpy_helper.from_array(q, f"{name}.q"), numpy_helper.from_array(z, f"{name}.zero"),
                  numpy_helper.from_array(s, f"{name}.scale")]  # fmt: skip
        users = [n for n in graph.node if name in n.input]
        if [n.op_type for n in users] == ["Gather"] and axis == 0:  # the token embeddings: the rows looked up only
            (g,) = users
            ids, out = g.input[1], g.output[0]
            p = f"{name}.rows"
            nodes = [helper.make_node("Gather", [f"{name}.q", ids], [f"{p}.q"], axis=0),
                     helper.make_node("Gather", [f"{name}.zero", ids], [f"{p}.zero"], axis=0),
                     helper.make_node("Gather", [f"{name}.scale", ids], [f"{p}.scale"], axis=0),
                     helper.make_node("Cast", [f"{p}.q"], [f"{p}.qf"], to=TensorProto.FLOAT),
                     helper.make_node("Cast", [f"{p}.zero"], [f"{p}.zf"], to=TensorProto.FLOAT),
                     helper.make_node("Unsqueeze", [f"{p}.zf", f"{p}.last"], [f"{p}.zu"]),
                     helper.make_node("Unsqueeze", [f"{p}.scale", f"{p}.last"], [f"{p}.su"]),
                     helper.make_node("Sub", [f"{p}.qf", f"{p}.zu"], [f"{p}.d"]),
                     helper.make_node("Mul", [f"{p}.d", f"{p}.su"], [out])]  # fmt: skip
            inits.append(numpy_helper.from_array(np.array([-1], np.int64), f"{p}.last"))
            at = list(graph.node).index(g)
            graph.node.remove(g)
            for k, n in enumerate(nodes):
                graph.node.insert(at + k, n)
        else:  # a matrix of a product: dequantized whole, as its operator reads it
            first.append(helper.make_node("DequantizeLinear", [f"{name}.q", f"{name}.scale", f"{name}.zero"], [name],
                                          axis=axis))  # fmt: skip
    for k, n in enumerate(first):
        graph.node.insert(k, n)
    graph.initializer.extend(inits)
    # any length up to 32: the tower is causal and reads the end token's output, so the tokens after it change
    # nothing, and a browser computes only the description's own (checked below)
    length = graph.input[0].type.tensor_type.shape.dim[1]
    length.ClearField("dim_value")
    length.dim_param = "length"
    onnx.checker.check_model(model)
    out = folder / WEB
    onnx.save(model, str(out))
    texts = json.loads((folder / "texts.json").read_text()) + list(args.sentences or [])
    if args.annotations:  # and the 200 descriptions round13.py's stage 1 timed the tool's tower on
        import didemo

        texts += [q["text"] for q in didemo.load("train", args.annotations)[1][:200]]
    enc = Encoder(json.loads((folder / "export.json").read_text())["model"], folder=folder)
    ids = enc.tokenize(texts).astype(np.int64)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = np.concatenate([session.run(["text_embeds"], {"input_ids": ids[i : i + 1]})[0] for i in range(len(ids))])
    ends = ids.argmax(axis=1) + 1  # the end token is the largest id
    short = np.concatenate([session.run(["text_embeds"], {"input_ids": ids[i : i + 1, :n]})[0]
                            for i, n in enumerate(ends)])  # fmt: skip
    # the 8-bit tower as the tool runs it (OpenVINO, normalised), a description at a time as a search embeds it
    tool = np.concatenate([enc.encode_texts([t]) for t in texts])
    ref = np.load(folder / "ref_texts.npy")
    result = {"mb": out.stat().st_size / 1e6, "weights_8bit": len(weights), "texts": len(texts),
              "cosine_to_tool_min": float(cosines(got, tool).min()),
              "own_tokens_only_cosine_min": float(cosines(short, got).min()),
              "cosine_to_reference_min": float(cosines(got[: len(ref)], ref).min()),
              "tool_to_reference_min": float(cosines(tool[: len(ref)], ref).min())}  # fmt: skip
    (folder / "web.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    # for the browser (site/clip.js, scripts/web_text.mjs): CLIP's merges, from which its vocabulary follows, and
    # what the browser must find: the tool's token ids and embeddings
    merges = json.loads((folder / "tokenizer.json").read_text())["model"]["merges"]
    (folder / "merges.txt").write_text("".join(f"{' '.join(m) if isinstance(m, list) else m}\n" for m in merges))
    (folder / "web_check.json").write_text(json.dumps({"texts": texts, "ids": ids.tolist(),
                                                        "tool": tool.astype(float).round(7).tolist()}))  # fmt: skip


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fixed_embeds(folder: Path, model: str = RELEASE_MODEL) -> dict[str, np.ndarray]:
    """The towers' embeddings of fixed inputs, the same on every machine: the image tower's (RELEASES[model]["image"],
    with OpenVINO in float32) of scripts/pe_core.py's six check images at the model's size, one at a time, the 8-bit
    text tower's (TEXT8) of its five sentences as whenframe tokenizes them, and, for a model with a text tower for a
    browser (WEB), that tower's with ONNX Runtime, a sentence at a time."""
    from pe_core import EXTRA, _openvino, check_inputs

    from whenframe.encoder import Encoder

    core, f32 = _openvino().Core(), {"INFERENCE_PRECISION_HINT": "f32"}
    image = core.compile_model(core.read_model(str(folder / RELEASES[model]["image"])), "CPU", f32)
    x = check_inputs(CANDIDATES[model][1])
    images = np.concatenate([image(x[i : i + 1])[image.output(0)] for i in range(len(x))])
    ids = Encoder(model, folder=folder).tokenize(EXTRA).astype(np.int64)  # its towers not loaded
    text = core.compile_model(core.read_model(str(folder / TEXT8)), "CPU", f32)
    out = {"images": images, "texts": text(ids)[text.output(0)], "ids": ids}
    if WEB in RELEASES[model]["assets"].values():
        import onnxruntime as ort

        session = ort.InferenceSession(str(folder / WEB), providers=["CPUExecutionProvider"])
        out["web"] = np.concatenate([session.run(["text_embeds"], {"input_ids": ids[i : i + 1]})[0]
                                     for i in range(len(ids))])  # fmt: skip
    return out


def measured(args) -> None:
    """What `release` compares the towers it builds with: the towers a round measured (the folder they were exported
    to), their embeddings of fixed inputs (models/MODEL/check.npz) and their files' SHA-256 (check.json)."""
    model = args.model or RELEASE_MODEL
    folder, dest = Path(args.folder), ROOT / "models" / model
    info = json.loads((folder / "export.json").read_text())
    assert info["model"] == model, info["model"]
    e = fixed_embeds(folder, model)
    np.savez_compressed(dest / "check.npz", **e)
    steps = ", ".join(f"`{' '.join(s)}`" for s in (["export"], ["check"], *RELEASES[model]["steps"]))
    record = {
        "towers": f"{RELEASES[model]['name']}'s as the {RELEASES[model]['round']} round measured them ({steps})",
        "weights": f"{info['repo']} at revision {info['revision']}",
        "exported_with": {"torch": info["torch"], "open_clip": info["open_clip_version"]},
        "embeds": "scripts/pe_core.py's check_inputs() and EXTRA, with OpenVINO in float32"
                  + (", and the browser's text tower with ONNX Runtime" if "web" in e else "") + " (check.npz)",
        "min_cosine": RELEASE_MIN_COSINE,
        "sha256": {"tokenizer.json": sha256(folder / "tokenizer.json")}
                  | {asset: sha256(folder / name) for asset, name in RELEASES[model]["assets"].items()},
    }  # fmt: skip
    (dest / "check.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


NOTES = {  # what each release's notes say of its towers
    "pe-core-l14-224": "**PE core L/14's towers** (Meta's Perception Encoder; Apache License 2.0, "
    "`pe-core-l14-224-LICENSE.txt` and `pe-core-l14-224-NOTICE.txt`), for OpenVINO: the image tower in float, one "
    "image of 224 pixels at a time, and the text tower with its weights in 8 bits. `scripts/small.py release` built "
    "them from timm/PE-Core-L-14-336's weights (revision {rev}), as the fourteenth round built the towers "
    "whenframe's large model was measured with (docs/PROTOCOL.md).",
    "pe-core-s16-240": "**PE core S/16's towers** (Meta's Perception Encoder; Apache License 2.0, "
    "`pe-core-s16-240-LICENSE.txt` and `pe-core-s16-240-NOTICE.txt`): for OpenVINO, the image tower reading images "
    "of 240 pixels and the text tower, both with their weights in 8 bits; for a browser (onnxruntime-web), the text "
    "tower again in ONNX with the same 8-bit weights, and the merges of its tokenizer. `scripts/small.py release` "
    "built them from timm/PE-Core-S-16-384's weights (revision {rev}), as the sixteenth round built the towers "
    "whenframe's small model was measured with (docs/PROTOCOL.md).",
}


def release(args) -> None:
    """A model's towers built again from timm's weights, for its whenframe release (RELEASES), by the steps its round
    measured them through, each in a process of its own: `export` (traced on the six check images and the five
    sentences in place of DiDeMo's sample, which sets the graph's shapes, not its values), `check` against open_clip,
    then L/14's `one` and `compress --text-only`, or S/16's `compress` and `web`. Then checked against the towers
    measured: the token ids equal, and the files' SHA-256 equal to the measured files', or else their embeddings of
    fixed inputs at a cosine of at least RELEASE_MIN_COSINE. The same bytes are the towers measured; the cosines are
    recorded either way, as OpenVINO's 8-bit kernels differ by processor (the same text tower's bytes gave 0.99991
    on GitHub's runner). Writes export.json, and the release's notes.md when the check passes."""
    from importlib.metadata import PackageNotFoundError, version

    from pe_core import EXTRA, check_inputs, cosines

    model = args.model or RELEASE_MODEL
    spec, released = RELEASES[model], ROOT / "models" / model
    size = CANDIDATES[model][1]
    out = Path(args.out)
    sample = out / "sample"
    sample.mkdir(parents=True, exist_ok=True)
    frames = np.round((check_inputs(size).transpose(0, 2, 3, 1) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    np.save(sample / f"frames_{size}.npy", frames)
    (sample / "texts.json").write_text(json.dumps(EXTRA, indent=1))
    after = [[step, "--folder", str(out), *flags] for step, *flags in spec["steps"]]
    for step in (["export", "--model", model, "--folder", str(sample), "--out", str(out)],
                 ["check", "--folder", str(out)], *after):  # fmt: skip
        subprocess.run([sys.executable, "-I", __file__, *step], check=True)
    measured_ = json.loads((released / "check.json").read_text())
    ref, got = np.load(released / "check.npz"), fixed_embeds(out, model)
    cos = {k: float(cosines(got[k], ref[k]).min()) for k in ("images", "texts", "web") if k in ref}
    files = {"tokenizer.json": sha256(out / "tokenizer.json")}
    files |= {asset: sha256(out / name) for asset, name in spec["assets"].items()}

    def installed(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    packages = ("torch", "open_clip_torch", "timm", "onnx", "onnxruntime", "openvino", "nncf", "numpy")
    record = {
        "model": model, "release": spec["release"],
        "versions": {"python": sys.version.split()[0], **{p: installed(p) for p in packages}},
        "sha256": files, "same_bytes_as_measured": {k: v == measured_["sha256"][k] for k, v in files.items()},
        "ids_equal": bool(np.array_equal(got["ids"], ref["ids"])), "cosine_min": cos,
    }  # fmt: skip
    same = all(record["same_bytes_as_measured"].values())
    record["passed"] = record["ids_equal"] and (same or min(cos.values()) >= RELEASE_MIN_COSINE)
    (out / "export.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))
    if not record["passed"]:
        raise SystemExit(f"the towers built are not the towers measured: {cos}")
    checked = ("the same bytes" if same else
               f"embeddings of six fixed images and five sentences at a cosine of at least {min(cos.values()):.6f} to "
               f"the measured towers'")  # fmt: skip
    rows = "\n".join(f"| `{name}` | `{files[name]}` |" for name in spec["assets"])
    towers = NOTES[model].format(rev=TIMM[CANDIDATES[model][0]][1][:8])
    (out / "notes.md").write_text(f"""Files whenframe downloads that no model hub serves, built and published once \
by the workflow Models (`.github/workflows/models.yml`); a file published here is never replaced.

{towers}

| file | SHA-256 |
|---|---|
{rows}

Checked against the towers measured (`models/{model}/check.json`): {checked}.
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "export", "check", "compress", "one", "install", "web", "measured",
                                      "release"])  # fmt: skip
    ap.add_argument("--sentences", nargs="*", help="web: more descriptions to check the tower on")
    ap.add_argument("--annotations", help="sample: DiDeMo's didemo_train.json; web: its 200 tuning descriptions too")
    ap.add_argument("--videos", help="sample: the folder of DiDeMo's tuning videos")
    ap.add_argument("--folder", help="sample: where the sample goes; export: where it is; others: the export's")
    ap.add_argument(
        "--model",
        choices=list(CANDIDATES),
        help="export: the candidate; measured, release: the released model's (pe-core-l14-224 if none)",
    )
    ap.add_argument("--out", help="export: the candidate's folder; release: where the towers are built")
    ap.add_argument("--text-only", action="store_true", help="compress: the text tower alone (L/14)")
    ap.add_argument(
        "--vision-only",
        action="store_true",
        help="compress: the image tower alone (a learnt S/16 tower, scripts/gpu.py export)",
    )
    args = ap.parse_args()
    stages = {"sample": sample, "export": export, "check": check, "compress": compress, "one": one, "install": install,
              "web": web, "measured": measured, "release": release}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    main()
