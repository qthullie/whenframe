"""The seventeenth round's steps on a computer with a GPU (docs/PROTOCOL.md): the frames of the collections, decoded
from the same copies of the videos at the instants whenframe's caches hold (results/instants), kept losslessly; their
embeddings by an image tower in PyTorch, in scripts/compare.py's layout; PE core S/16's image tower trained on the
described moments; and that tower exported as the small model ships it.

    python scripts/gpu.py frames --dataset didemo-all --out FRAMES   # also msrvtt, charades-train, youcook2-train,
                                                                     # didemo-train, charades-tuning, activitynet
    python scripts/gpu.py queries --annotations-dir DIR --model-dir SIGLIP2_BASE   # ActivityNet's descriptions
    python scripts/gpu.py embed --dataset didemo-all --frames FRAMES --model pe-core-s16-240 [--tower RUN --alpha A]
    python scripts/gpu.py finetune --frames FRAMES --out RUN [--activitynet] [--without charades|youcook2]
    python scripts/gpu.py export --tower RUN --alpha A --out DIR
    python scripts/gpu.py embed --dataset didemo-all --frames FRAMES --export DIR --name NAME   # as DIR ships it
    python scripts/gpu.py lab --folder LAB     # the measuring computer's files, from qthullie/whenframe-lab

Each video's frames are kept as VIDEO.webps, its frames one after the other as lossless WebP (240 by 240 pixels,
squashed as the tool reads a frame: a JPEG of quality 95 moved S/16's embedding of a frame to a cosine of 0.92 to the
raw frame's), beside VIDEO.npz, their times, their sizes in bytes and the video's duration. A video whose frames are
not at the instants of the caches is left out and said.

ActivityNet Captions (Krishna et al., ICCV 2017) is read from friedrichor/ActivityNet_Captions on the Hugging Face
Hub, one split archive read from the start (as DiDeMo's), every frame at one a second kept: its training and
validation videos, but for the two that are UnAV-100 videos.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CACHE = ROOT / "results" / "cache"
SIZE = 240  # PE core S/16 as the small model reads a frame
SMALL = "pe-core-s16-240"
ANET = "https://huggingface.co/datasets/friedrichor/ActivityNet_Captions/resolve/main/"
ANET_PARTS = [(f"ActivityNet_Videos.tar.part-{i:03d}", 5368709120) for i in range(7)]
ANET_PARTS.append(("ActivityNet_Videos.tar.part-007", 4401192960))
ANET_SPLITS = ("train.json", "val_1.json", "val_2.json")  # the second validation set describes the first's videos
ANET_LEFT_OUT = ("v_-v-Zail6TNw", "v_7uhJ_0oKV6s")  # UnAV-100 videos (checked against unav100_all.json)
DONE = object()


def stem(name: str) -> str:
    return Path(name).stem


# ---------------------------------------------------------------- frames
def activitynet_annotations(folder: Path) -> dict[str, dict]:
    """ActivityNet Captions' videos and their described moments (raw_data/ of the copy), the left-out ones removed."""
    import urllib.request

    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in ANET_SPLITS:
        path = folder / name
        if not path.exists():
            with urllib.request.urlopen(f"{ANET}raw_data/{name}", timeout=120) as r:  # noqa: S310 (fixed host)
                path.write_bytes(r.read())
        for video, v in json.loads(path.read_text()).items():
            if video in ANET_LEFT_OUT:
                continue
            item = out.setdefault(video, {"duration": float(v["duration"]), "moments": []})
            pairs = zip(v["timestamps"], v["sentences"], strict=True)
            item["moments"] += [(float(a), float(b), s.strip()) for (a, b), s in pairs if s.strip()]
    return out


def activitynet_videos(wanted: set[str], work: Path):
    """ActivityNet Captions' archive read from the start, the wanted videos written to `work` one at a time."""
    import tarfile

    from train_data import Archive

    stream = io.BufferedReader(Archive(0, url=ANET, parts=ANET_PARTS), buffer_size=1 << 22)
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for member in tar:
            name = stem(member.name)
            if member.isfile() and name in wanted:
                path = work / f"{name}.mp4"
                with tar.extractfile(member) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                yield name, path, True


def source(dataset: str, names: list[str], work: Path):
    """The videos of a dataset, from the copies scripts/compare.py reads them from (DiDeMo's tuning videos from its
    training archive, which holds them)."""
    import moments_data
    from compare import charades_tuning_source, training_source, unav_source, youcook2_source

    if dataset == "activitynet":
        return activitynet_videos(set(names), work)
    if dataset == "didemo-train":  # its tuning videos are named with their extension, the archive's members without
        named = {stem(n): n for n in names}
        return ((named[n], p, True) for n, p in moments_data.didemo_stream(set(named), work))
    if dataset == "charades-tuning":
        return charades_tuning_source(names, work)
    if dataset == "youcook2":  # its validation videos (the tuning and test parts), as compare.py extract reads them
        return youcook2_source(names, work)
    if dataset == "unav":
        return unav_source(names, work)
    return training_source(dataset, names, work)


def stored(frame: np.ndarray) -> bytes:
    """A frame as lossless WebP (its fastest effort: 11 ms and 58 KB a frame of Charades-STA, against 93 ms and 52 KB
    at effort 4), so that what is learnt from is what the tool reads."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, "WEBP", lossless=True, method=0)
    return buf.getvalue()


def frames(args) -> None:
    import instants

    from whenframe.video import probe, sample_frames

    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    if args.dataset == "activitynet":
        names, want = sorted(activitynet_annotations(Path(args.out) / "activitynet_annotations")), None
    else:
        inst = instants.load(args.dataset)
        names = inst["names"].tolist()
        want = {n: inst["times"][s : s + c] for n, s, c in zip(names, inst["starts"], inst["counts"], strict=True)}
    todo = [n for n in names if not (out / f"{stem(n)}.npz").exists()]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.dataset}: {len(names)} videos, {len(todo)} to read", flush=True)
    if not todo:
        return
    work = Path(tempfile.mkdtemp(prefix="gpu-", dir=args.work))
    todo_q, ready = queue.Queue(maxsize=8), queue.Queue(maxsize=8)

    def read():
        try:
            for item in source(args.dataset, todo, work):
                todo_q.put(item)
        finally:
            for _ in range(args.decoders):
                todo_q.put(DONE)

    def decode():
        while (item := todo_q.get()) is not DONE:
            name, path, temporary = item
            try:
                # DiDeMo's training videos were embedded over their first 30 seconds only, as scripts/compare.py reads
                seconds = 30.0 if args.dataset == "didemo-all" else None
                t, f = sample_frames(path, 1.0, SIZE, seconds=seconds)
                duration = float(probe(path).duration or (t[-1] + 1.0 if len(t) else 0.0))
                if want is not None:
                    at = np.isin(np.round(t, 3), np.round(want[name], 3))
                    t, f = t[at], f[at]
                    if not np.array_equal(np.round(t, 3), np.round(want[name], 3)):
                        raise ValueError(f"not the cached instants ({len(t)} of {len(want[name])})")
                ready.put((name, t, [stored(x) for x in f], duration, None))
            except Exception as ex:  # noqa: BLE001 - a broken file is left out, not fatal
                ready.put((name, None, None, None, ex))
            finally:
                if temporary:
                    path.unlink(missing_ok=True)
        ready.put(DONE)

    threading.Thread(target=read, daemon=True).start()
    for _ in range(args.decoders):
        threading.Thread(target=decode, daemon=True).start()
    finished, n, t0 = 0, 0, time.time()
    while finished < args.decoders:
        item = ready.get()
        if item is DONE:
            finished += 1
            continue
        name, t, blobs, duration, err = item
        n += 1
        if err is not None:
            print(f"left out {name}: {err}", file=sys.stderr, flush=True)
            continue
        (out / f"{stem(name)}.webps").write_bytes(b"".join(blobs))
        tmp = out / f"{stem(name)}.tmp.npz"
        np.savez(tmp, times=t.astype(np.float32), sizes=np.array([len(j) for j in blobs], np.int64),
                 duration=np.float32(duration))  # fmt: skip
        tmp.replace(out / f"{stem(name)}.npz")  # written last: a video with its .npz is complete
        if n % 100 == 0:
            print(f"{args.dataset}: {n} videos this run, {time.time() - t0:.0f} s", flush=True)
    shutil.rmtree(work, ignore_errors=True)


class Bundles:
    """A dataset's frames as `frames` kept them: each video's frames read by their offsets, decoded on demand."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.meta: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    def video(self, name: str) -> tuple[np.ndarray, np.ndarray, float]:
        if name not in self.meta:
            z = np.load(self.folder / f"{stem(name)}.npz")
            offsets = np.concatenate([[0], np.cumsum(z["sizes"])])
            self.meta[name] = (z["times"], offsets, float(z["duration"]))
        return self.meta[name]

    def has(self, name: str) -> bool:
        return (self.folder / f"{stem(name)}.npz").exists()

    def pixels(self, name: str, index) -> np.ndarray:
        """(n, SIZE, SIZE, 3) uint8: the video's frames at these positions."""
        _, offsets, _ = self.video(name)
        index = list(index)
        with open(self.folder / f"{stem(name)}.webps", "rb") as f:
            blobs = []
            for i in index:
                f.seek(int(offsets[i]))
                blobs.append(f.read(int(offsets[i + 1] - offsets[i])))
        out = np.empty((len(index), SIZE, SIZE, 3), np.uint8)
        for k, frame in enumerate(decoders().map(decoded, blobs)):
            out[k] = frame
        return out


POOL = None


def decoders():
    """The threads frames are decoded on (WebP is decoded outside Python's lock)."""
    global POOL
    if POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor

        POOL = ThreadPoolExecutor(max(1, min(12, os.cpu_count() or 2)))
    return POOL


def decoded(blob: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def queries(args) -> None:
    """ActivityNet Captions' described moments as whenframe's model reads a collection's (results/cache/
    activitynet_queries.json: the video, the description, its start and end in seconds; a moment that ends before it
    starts is left out), and their embeddings by the text towers the seventeenth round reads them with: the small
    model's (S/16, in 8 bits), and the teacher's, SigLIP 2 B/16's in float and PE core L/14's in 8 bits, as
    scripts/moments_data.py embeds a collection's in blocks (float16)."""
    from moments_data import encode_blocks

    anet = activitynet_annotations(Path(args.annotations_dir))
    out = [{"video": v, "text": text, "seconds": [a, min(b, item["duration"])]}
           for v, item in sorted(anet.items()) for a, b, text in item["moments"] if b > a]  # fmt: skip
    path = CACHE / "activitynet_queries.json"
    if not path.exists():
        path.write_text(json.dumps(out))
    texts = [q["text"] for q in json.loads(path.read_text())]
    print(f"{len(texts)} described moments of {len({q['video'] for q in out})} videos", flush=True)
    encode_blocks(SMALL, texts, CACHE / f"activitynet_text_{SMALL}.npy")
    encode_blocks("pe-core-l14-224", texts, CACHE / "activitynet_text_pe-core-l14-224.npy")
    encode_blocks(siglip_in_float(), texts, CACHE / "activitynet_text.npy", args.model_dir)


def siglip_in_float() -> str:
    """SigLIP 2 B/16 with its text tower in float (onnx/text_model.onnx of --model-dir, run by ONNX Runtime), as the
    seventh round embedded the collections' descriptions the teacher reads (NAME_text.npy): the tool's own reads its
    8-bit text tower since the twelfth round. Registered under a name of its own, for this process only."""
    from dataclasses import replace

    from whenframe import encoder

    name = "siglip2-base-float-text"
    encoder.MODELS[name] = replace(encoder.MODELS["siglip2-base"], text_file="onnx/text_model.onnx",
                                   text_openvino=False, sources=())  # fmt: skip
    return name


# ---------------------------------------------------------------- towers in PyTorch
def tower(model: str, weights: str | None = None, alpha: float = 1.0):
    """(module, size): an image tower that takes (n, 3, size, size) in [-1, 1] and gives its embeddings, not
    normalised. PE core's from timm's weights (scripts/small.py), with `weights` (a run of `finetune`) averaged in at
    `alpha` (WiSE-FT); SigLIP 2 B/16's, the teacher's first encoder, from google/siglip2-base-patch16-224; PE core
    B/16's, the standard model's second, as scripts/pe_core.py reads it."""
    import torch
    from small import CANDIDATES, load_open_clip, set_size

    if model == "siglip2-base":
        from transformers import AutoModel

        full = AutoModel.from_pretrained("google/siglip2-base-patch16-224", torch_dtype=torch.float32)

        class Siglip(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.vision = m.vision_model  # its pooled output is SigLIP's image embedding

            def forward(self, x):
                return self.vision(pixel_values=x).pooler_output

        return Siglip(full).eval(), 224
    if model == "pe-core-b16":  # the standard model's second encoder (ninth round), as scripts/pe_core.py reads it
        import pe_core

        return pe_core.load_open_clip(pe_core.REVISION).visual.eval(), 224
    name, size = CANDIDATES[model]
    visual = load_open_clip(name).visual
    set_size(visual, size)
    if weights:
        learnt = torch.load(Path(weights) / "tower.pt", map_location="cpu", weights_only=True)
        if alpha < 1.0:
            own = visual.state_dict()
            learnt = {k: (1.0 - alpha) * own[k] + alpha * v if v.is_floating_point() else v for k, v in learnt.items()}
        visual.load_state_dict(learnt, strict=True)
    return visual.eval(), size


def shipped(visual, folder: Path) -> int:
    """The tower's weights replaced by the 8-bit ones its export ships (`export`: small.py compress), each dequantized
    as OpenVINO computes it, (q - zero point) * scale: the frames then embedded as with the export's own file. Each
    weight is found by its value in the export's ONNX (a product's matrix is kept there transposed, under a name of
    its own), which checks that the export is this tower's. Returns how many weights were replaced."""
    import onnx
    import torch
    from onnx import numpy_helper
    from small import VISION, VISION8, compressed_weights

    floats = {i.name: numpy_helper.to_array(i) for i in onnx.load(str(folder / VISION)).graph.initializer}
    params = dict(visual.named_parameters())
    by_value = {}
    for k, p in params.items():
        a = p.detach().cpu().numpy()
        by_value[(a.shape, a.tobytes())] = (k, False)
        if a.ndim == 2:
            t = np.ascontiguousarray(a.T)
            by_value[(t.shape, t.tobytes())] = (k, True)
    n = 0
    with torch.no_grad():
        for name, (q, zero, scale) in compressed_weights(folder / VISION8).items():
            w = np.ascontiguousarray(floats[name])
            found = by_value.get((w.shape, w.tobytes()))
            assert found, f"{folder}: {name} is none of this tower's weights (an export of another tower?)"
            k, transposed = found
            deq = (q.astype(np.float32) - zero.astype(np.float32)) * scale
            # within a step of its channel, and the scale's rounding to 16 bits (a subnormal one's too)
            assert (np.abs(deq - w) <= scale + 255 * 2.98e-8 + 1e-7).all(), f"{name}: not this weight's 8 bits"
            params[k].copy_(torch.from_numpy(np.ascontiguousarray(deq.T) if transposed else deq))
            n += 1
    return n


def check_shipped(module, folder: Path, size: int, device: str, least: float = 0.9999) -> float:
    """The tower with its shipped weights (`shipped`) against OpenVINO's run of the export's 8-bit file in float32,
    without the dynamic quantization of the activations it applies by default to 8-bit weights, so the same
    arithmetic, on pe_core.check_inputs' six images: the lowest cosine, at least `least`."""
    import torch
    from pe_core import _openvino, check_inputs, cosines
    from small import VISION8

    x = check_inputs(size)
    with torch.no_grad():
        got = torch.nn.functional.normalize(module(torch.from_numpy(x).to(device)).float(), dim=-1).cpu().numpy()
    config = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": 0}
    ref = _openvino().Core().compile_model(str(folder / VISION8), "CPU", config)(x)[0]
    low = float(cosines(got, ref / np.linalg.norm(ref, axis=1, keepdims=True)).min())
    assert low >= least, f"{folder}: the tower with its 8-bit weights is not the export's file (cosine {low:.6f})"
    return low


def to_input(pixels: np.ndarray, size: int, device):
    """uint8 frames (n, SIZE, SIZE, 3) -> (n, 3, size, size) in [-1, 1], resized when the tower reads another size
    (SigLIP 2 B/16's and PE core L/14's 224 pixels, for the teacher)."""
    import torch
    import torch.nn.functional as F

    x = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if size != pixels.shape[1]:
        x = F.interpolate(x, size=(size, size), mode="bicubic", antialias=True, align_corners=False)
    return x


def cache_for(dataset: str, model: str) -> str:
    """Where `model`'s embeddings of the dataset's frames go, as scripts/compare.py names its caches."""
    from compare import BASE, cache_name

    if dataset == "activitynet":
        return "activitynet_openvino" if model == "siglip2-base" else f"activitynet_{model}_openvino"
    assert dataset in BASE, dataset
    return cache_name(dataset, model)


def embed(args) -> None:
    """A dataset's frames embedded by an image tower: one of the encoders (--model), a finetune run's at its share
    (--tower, --alpha), in bfloat16 on the GPU; or, with --export, a learnt tower as its export ships it (`shipped`:
    its 8-bit weights), in float32 without TF32, checked first against OpenVINO's run of the export's own file, in
    float32 without its dynamic quantization (the same arithmetic), on six synthetic images."""
    import instants
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    exact = bool(args.export)
    if exact:
        info = json.loads((Path(args.export) / "export.json").read_text())
        assert args.name, "--export: the name its embeddings are kept under (--name)"
        module, size = tower(info["model"], info["tower"], info["alpha"])
        n = shipped(module, Path(args.export))
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        module = module.to(device)
        check_shipped(module, Path(args.export), size, device)
        print(f"{args.export}: {n} weights in 8 bits, as shipped; checked against OpenVINO", flush=True)
    else:
        module, size = tower(args.model, args.tower, args.alpha)
        module = module.to(device)
    name = args.name or args.model
    bundles = Bundles(Path(args.frames) / args.dataset)
    if args.dataset == "activitynet":
        names = [n for n in sorted(activitynet_annotations(Path(args.frames) / "activitynet_annotations"))
                 if bundles.has(n)]  # fmt: skip
        keep_of = {}
    else:
        inst = instants.load(args.dataset)
        names = [n for n in inst["names"].tolist() if bundles.has(n)]
        keep_of = {n: inst["keep"][s : s + c] for n, s, c in
                   zip(inst["names"].tolist(), inst["starts"], inst["counts"], strict=True)}  # fmt: skip
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    def read(n: str):
        t, _, duration = bundles.video(n)
        return n, t, duration, bundles.pixels(n, range(len(t))) if len(t) else None

    reader = ThreadPoolExecutor(1)  # the next videos decoded while the GPU embeds this one
    ahead = deque(reader.submit(read, n) for n in names[:3])
    kept, embs, times, keeps, counts, durations = [], [], [], [], [], []
    t0 = time.time()
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda" and not exact):
        for i in range(len(names)):
            n, t, duration, pix = ahead.popleft().result()
            if i + 3 < len(names):
                ahead.append(reader.submit(read, names[i + 3]))
            if pix is None:  # a video without a frame at the instants: nothing to embed
                continue
            out = []
            for s in range(0, len(pix), args.batch):
                e = module(to_input(pix[s : s + args.batch], size, device)).float()
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
            kept.append(n)
            embs.append(np.concatenate(out).astype(np.float16))
            times.append(t)
            keeps.append(keep_of.get(n, np.ones(len(t), bool)))
            counts.append(len(t))
            durations.append(duration)
            if (i + 1) % 500 == 0:
                print(f"{args.dataset} by {name}: {i + 1} of {len(names)} videos, {time.time() - t0:.0f} s", flush=True)
    counts = np.array(counts, np.int64)
    out = CACHE / f"{cache_for(args.dataset, name)}.npz"  # `duration` too: compare.py's UnAV reads it
    np.savez(out, names=np.array(kept), emb=np.concatenate(embs), times=np.concatenate(times).astype(np.float32),
             keep=np.concatenate(keeps), counts=counts, starts=np.concatenate([[0], np.cumsum(counts)[:-1]]),
             durations=np.array(durations, np.float32),
             duration=np.array(durations, np.float32))  # fmt: skip
    print(f"wrote {out.name}: {len(kept)} videos, {int(counts.sum())} frames, {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- the image tower, trained on described moments
DATASET_OF = {"didemo_all_openvino": "didemo-all", "msrvtt_openvino": "msrvtt",
              "charades_train_openvino": "charades-train", "youcook2_train_openvino": "youcook2-train",
              "activitynet_openvino": "activitynet"}  # fmt: skip


class Moments:
    """The described moments of the training collections, drawn as whenframe's model draws them (scripts/temporal.py
    Videos: each collection by the square root of its number of descriptions), each with up to `frames` of its
    frames; half of them with another moment of the same video, which is then among its negatives."""

    def __init__(self, folder: Path, extra: tuple[str, ...], seed: int, frames: int,
                 licences: tuple[str, ...] = ()):
        import random

        import temporal

        temporal.ENCODER = SMALL  # its frames (the original tower's, the leash's targets) and its descriptions
        bank = np.load(CACHE / f"didemo_bank_text_{SMALL}.npy")
        self.v = temporal.Videos(seed, bank, 1, extra=extra, mix="sqrt", licences=licences)
        names = ["didemo"] + [c for c in temporal.COLLECTIONS if c in extra and c not in ("didemo", "library")]
        self.collections = names
        sizes = [len(np.load(CACHE / f"{temporal.frames_file(temporal.COLLECTIONS[c][0])}.npz")["names"])
                 for c in names]  # fmt: skip
        first = np.cumsum([0, *sizes])
        self.dataset_of_video = np.repeat([DATASET_OF[temporal.COLLECTIONS[c][0]] for c in names], sizes)
        assert first[-1] == len(self.v.names)
        self.bundles = {d: Bundles(folder / d) for d in set(self.dataset_of_video.tolist())}
        self.k, self.rng = frames, random.Random(seed)
        # only the moments of videos whose frames were read (a video that could not be is left out, and said)
        have = [self.bundles[d].has(n) for d, n in zip(self.dataset_of_video.tolist(), self.v.names, strict=True)]
        v = self.v
        v.of_collection = [[qi for qi in qs if have[v.video_of[qi]]] for qs in v.of_collection]
        size = np.array([len(qs) for qs in v.of_collection], np.float64)
        v.weights = list(np.sqrt(size) / np.sqrt(size).sum())  # by the square root of the moments kept
        self.kept = {c: int(n) for c, n in zip(names, size, strict=True)}
        print(f"moments of videos with frames: {self.kept}; {len(have) - sum(have)} videos without", flush=True)

    def teacher(self, model: str) -> np.ndarray:
        """Another encoder's embeddings of the same frames, in the same rows (its caches hold the same instants)."""
        import temporal

        files = [CACHE / f"{temporal.COLLECTIONS[c][0].replace('_openvino', f'_{model}_openvino')}.npz"
                 for c in self.collections]  # fmt: skip
        zs = [np.load(f) for f in files]
        assert np.array_equal(np.concatenate([z["times"] for z in zs]), self.v.times), f"{model}: not the same frames"
        return np.concatenate([z["emb"] for z in zs])

    def batch(self, n: int):
        """rows (n, k) of the videos' frames (-1: none), the moments' description rows (n,), and for each frame its
        video and position in it."""
        v = self.v
        rows = np.full((n, self.k), -1, np.int64)
        texts = np.zeros(n, np.int64)
        i = 0
        while i < n:
            vid, qi = v.draw(1)[0]
            pick = [qi]
            others = [q for q in v.by_video[vid] if q != qi]
            if others and i + 1 < n and self.rng.random() < 0.5:
                pick.append(self.rng.choice(others))
            for q in pick:
                a, b = v.moment(q, vid)
                s, c = int(v.starts[vid]), int(v.counts[vid])
                local = np.flatnonzero((v.times[s : s + c] + 0.5 >= a) & (v.times[s : s + c] + 0.5 < b))
                if not len(local):  # a moment between two frames: the nearest one
                    local = np.array([int(np.argmin(np.abs(v.times[s : s + c] + 0.5 - (a + b) / 2)))])
                chosen = sorted(self.rng.sample(local.tolist(), min(self.k, len(local))))
                rows[i, : len(chosen)] = s + np.array(chosen)
                texts[i] = q
                i += 1
        return rows, texts

    def pixels(self, rows: np.ndarray) -> np.ndarray:
        """The frames of these rows, (count of rows >= 0, SIZE, SIZE, 3), in the rows' order."""
        v = self.v
        flat = rows[rows >= 0]
        video = np.searchsorted(v.starts, flat, side="right") - 1
        out = np.empty((len(flat), SIZE, SIZE, 3), np.uint8)
        for vid in np.unique(video):
            at = np.flatnonzero(video == vid)
            name, d = v.names[vid], self.dataset_of_video[vid]
            out[at] = self.bundles[d].pixels(name, (flat[at] - v.starts[vid]).tolist())
        return out


def finetune(args) -> None:
    """PE core S/16's image tower trained on the described moments (docs/PROTOCOL.md, seventeenth round): each
    description against the mean of its moment's frames, SigLIP's sigmoid loss over the batch's moments, and a leash
    keeping each frame near the original tower's embedding of it. Writes RUN/tower.pt and RUN/log.json."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = ("msrvtt", "charades", "youcook2", "tempo") + (("activitynet",) if args.activitynet else ())
    extra = tuple(c for c in extra if c != args.without)  # a left-out run (stage 2): without that collection
    licences: tuple[str, ...] = ()
    if args.open:  # the open model: DiDeMo's videos under CC BY or CC BY-SA and their descriptions only
        import temporal

        extra, licences = ("tempo",), temporal.OPEN
    data = Moments(Path(args.frames), extra, args.seed, args.frames_per_moment, licences)
    visual, size = tower(SMALL)
    visual = visual.to(device).eval()  # no dropout in PE core: the same in either mode, and both passes alike
    if args.checkpointing and hasattr(visual, "set_grad_checkpointing"):
        visual.set_grad_checkpointing(True)
    # a larger encoder's embeddings of the same frames, which the tower learns to predict through a linear map
    # (feature distillation, as CLIP-KD, Yang et al., 2024): unlabelled frames, as many as the collections hold
    teacher = data.teacher(args.teacher) if args.distil else None
    proj = torch.nn.Linear(data.v.emb.shape[1], teacher.shape[1], bias=False).to(device) if args.distil else None
    scale = torch.nn.Parameter(torch.tensor(math.log(100.0), device=device))  # PE core's logit scale, and a bias
    bias = torch.nn.Parameter(torch.tensor(-20.0, device=device))  # (even odds at a cosine of 0.2), learnt
    opt = torch.optim.AdamW([{"params": visual.parameters(), "lr": args.lr},
                             {"params": [scale, bias, *(proj.parameters() if proj else [])], "lr": args.lr * 100,
                              "weight_decay": 0.0}],
                            weight_decay=args.weight_decay, betas=(0.9, 0.98))  # fmt: skip
    lr_at = [g["lr"] for g in opt.param_groups]

    def rate(step: int) -> float:
        if step < args.warmup:
            return (step + 1) / args.warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))

    text = F.normalize(torch.from_numpy(data.v.text.astype(np.float32)), dim=-1)
    original = data.v.emb  # the original tower's embeddings of every frame (gpu.py embed --model pe-core-s16-240)
    log = {"args": vars(args), "moments": data.kept, "steps": []}

    def moments_of(x, valid):
        """A part of the batch: its frames' embeddings, and each moment's, the mean of its frames' (normalised)."""
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            f = F.normalize(visual(x).float(), dim=-1)
        frames_ = torch.zeros(*valid.shape, f.shape[1], device=device)
        frames_[valid] = f
        w = valid.float().unsqueeze(-1)
        return f, F.normalize((frames_ * w).sum(1) / w.sum(1).clamp(min=1.0), dim=-1)

    def drawn():
        rows, texts = data.batch(args.batch)
        return rows, texts, data.pixels(rows)

    from concurrent.futures import ThreadPoolExecutor

    reader = ThreadPoolExecutor(1)  # the next batch drawn and decoded while the GPU learns from this one
    coming = reader.submit(drawn)
    t0 = time.time()
    for step in range(args.steps):
        for g, lr in zip(opt.param_groups, lr_at, strict=True):
            g["lr"] = lr * rate(step)
        rows, texts, pix = coming.result()
        coming = reader.submit(drawn)
        valid = rows >= 0
        first = np.concatenate([[0], np.cumsum(valid.sum(1))])  # each moment's first frame in pix
        parts = [(a, min(a + args.micro, len(rows))) for a in range(0, len(rows), args.micro)]
        # the batch's moments embedded in parts without their activations, the loss's gradient taken at the moments'
        # embeddings, then each part embedded again with them and that gradient carried through it: the same
        # gradient as the whole batch at once, on a GPU too small to hold it (GradCache, Gao et al., 2021)
        with torch.no_grad():
            m_all = torch.cat([moments_of(to_input(pix[first[a] : first[b]], size, device),
                                          torch.from_numpy(valid[a:b]).to(device))[1] for a, b in parts])  # fmt: skip
        m_all.requires_grad_(True)
        t = text[torch.from_numpy(texts)].to(device)
        logits = scale.exp() * m_all @ t.T + bias
        same = torch.from_numpy(texts[:, None] == texts[None, :]).to(device)  # a description drawn twice: its own
        siglip = -F.logsigmoid((2.0 * same.float() - 1.0) * logits).sum() / len(texts)
        opt.zero_grad(set_to_none=True)
        siglip.backward()
        grad = m_all.grad
        old = F.normalize(torch.from_numpy(original[rows[valid]].astype(np.float32)), dim=-1)
        if teacher is not None:
            taught = F.normalize(torch.from_numpy(teacher[rows[valid]].astype(np.float32)), dim=-1)
        frames_in_batch, leash_sum, distil_sum = int(valid.sum()), 0.0, 0.0
        for a, b in parts:
            f, m = moments_of(to_input(pix[first[a] : first[b]], size, device), torch.from_numpy(valid[a:b]).to(device))
            leash = (1.0 - (f * old[first[a] : first[b]].to(device)).sum(-1)).sum() / frames_in_batch
            loss = (m * grad[a:b]).sum() + args.leash * leash
            if teacher is not None:
                guess = F.normalize(proj(f), dim=-1)
                distil = (1.0 - (guess * taught[first[a] : first[b]].to(device)).sum(-1)).sum() / frames_in_batch
                loss = loss + args.distil * distil
                distil_sum += distil.item()
            loss.backward()
            leash_sum += leash.item()
        torch.nn.utils.clip_grad_norm_(visual.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            entry = {"step": step + 1, "loss": siglip.item() + args.leash * leash_sum + args.distil * distil_sum,
                     "siglip": siglip.item(), "leash": leash_sum, "distil": distil_sum, "scale": scale.exp().item(),
                     "bias": bias.item(),
                     "seconds": time.time() - t0}  # fmt: skip
            log["steps"].append(entry)
            print(json.dumps(entry), flush=True)
    torch.save({k: v.detach().cpu() for k, v in visual.state_dict().items()}, out / "tower.pt")
    log["seconds"] = time.time() - t0
    log["device"] = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"wrote {out / 'tower.pt'}: {args.steps} steps of {args.batch} moments, {log['seconds']:.0f} s")


# ---------------------------------------------------------------- what the measuring computer sends
LAB = {"descriptions": CACHE, "teacher": CACHE, "checks": CACHE, "weights": ROOT / "results" / "temporal"}


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def lab(args) -> None:
    """The files the measuring computer sends through the private repository qthullie/whenframe-lab (never
    published), each checked against its folder's SHA256SUMS and put where the scripts read it: descriptions/,
    teacher/ and checks/ into results/cache, weights/ into results/temporal. A file over GitHub's 100 MB is kept
    there in parts (NAME.000, NAME.001, ...), joined here before its check; a file in place with the same SHA-256 is
    left as it is."""
    root = Path(args.folder)
    for sub, dest in LAB.items():
        sums = root / sub / "SHA256SUMS"
        if not sums.exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for line in sums.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            name = name.lstrip("*")
            target = dest / name
            if target.exists() and sha256(target) == digest:
                continue
            parts = sorted((root / sub).glob(f"{name}.[0-9][0-9][0-9]")) or [root / sub / name]
            tmp = target.with_name(f"{target.name}.tmp")
            with open(tmp, "wb") as out:
                for part in parts:
                    with open(part, "rb") as src:
                        shutil.copyfileobj(src, out, 1 << 22)
            if sha256(tmp) != digest:
                tmp.unlink()
                raise SystemExit(f"{sub}/{name}: not the file the measuring computer sent (SHA-256)")
            tmp.replace(target)
            print(f"{sub}/{name} -> {target.relative_to(ROOT)}", flush=True)


# ---------------------------------------------------------------- export, as the small model ships
def export(args) -> None:
    """The learnt tower (averaged in at `alpha`) to ONNX at 240 pixels, as scripts/small.py export writes S/16's
    (its rotary embedding written as pe_core.fast_rope writes it), then its weights in 8 bits for OpenVINO (small.py
    compress --vision-only): DIR/onnx/vision_model_int8.xml and .bin, the text tower being the release models-4's."""
    import subprocess

    import torch
    from pe_core import check_inputs, fast_rope
    from small import VISION

    visual, size = tower(SMALL, args.tower, args.alpha)
    fast_rope(visual)
    out = Path(args.out)
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    x = torch.from_numpy(check_inputs(size)[:2])
    with torch.no_grad():
        torch.onnx.export(visual, (x,), str(out / VISION), input_names=["pixel_values"], output_names=["image_embeds"],
                          opset_version=18, dynamo=False,
                          dynamic_axes={"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}})  # fmt: skip
    (out / "export.json").write_text(json.dumps({"model": SMALL, "tower": args.tower, "alpha": args.alpha,
                                                 "size": size, "torch": torch.__version__}, indent=1))  # fmt: skip
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "small.py"), "compress", "--folder", str(out),
                    "--vision-only"], check=True)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["frames", "queries", "embed", "finetune", "export", "lab"])
    ap.add_argument("--folder", help="lab: the clone of qthullie/whenframe-lab")
    ap.add_argument("--dataset", help="frames, embed: one of results/instants' datasets, or activitynet")
    ap.add_argument("--out", help="frames: where the frames go; finetune: the run's folder; export: the tower's")
    ap.add_argument("--frames", help="embed, finetune: where `frames` put the frames")
    ap.add_argument("--work", help="frames: where a video is written while it is read (a temporary folder if none)")
    ap.add_argument("--annotations-dir", help="queries: where ActivityNet Captions' annotations are kept")
    ap.add_argument("--model-dir", help="queries: SigLIP 2 B/16's folder (its text tower in float)")
    ap.add_argument("--limit", type=int, default=0, help="frames: at most this many videos (a check)")
    ap.add_argument("--decoders", type=int, default=4, help="frames: videos decoded at once")
    ap.add_argument("--model", default=SMALL, help="embed: pe-core-s16-240, pe-core-l14-224 or siglip2-base")
    ap.add_argument("--tower", help="embed, export: a finetune run's folder")
    ap.add_argument("--alpha", type=float, default=1.0, help="embed, export: the learnt tower's share (WiSE-FT)")
    ap.add_argument("--name", help="embed: the name the embeddings are kept under (default: --model)")
    ap.add_argument("--batch", type=int, default=256, help="embed: frames at once; finetune: moments in a batch")
    ap.add_argument("--activitynet", action="store_true", help="finetune: with ActivityNet Captions' moments")
    ap.add_argument("--open", action="store_true", help="finetune: DiDeMo's CC BY and CC BY-SA videos only")
    ap.add_argument("--without", choices=["charades", "youcook2"], help="finetune: without that collection's videos")
    ap.add_argument("--export", help="embed: an `export` folder, its tower embedding with its 8-bit weights")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--leash", type=float, default=1.0)
    ap.add_argument("--distil", type=float, default=0.0, help="finetune: weight of the distillation from --teacher")
    ap.add_argument("--teacher", default="pe-core-l14-224", help="finetune: the encoder whose frames are distilled")
    ap.add_argument("--frames-per-moment", type=int, default=8)
    ap.add_argument("--checkpointing", action="store_true", help="finetune: recompute activations (less memory)")
    ap.add_argument(
        "--micro",
        type=int,
        default=8,
        help="finetune: moments embedded at once (the batch in parts, the same gradient: less memory)",
    )
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    stages = {"frames": frames, "queries": queries, "embed": embed, "finetune": finetune, "export": export,
              "lab": lab}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    main()
