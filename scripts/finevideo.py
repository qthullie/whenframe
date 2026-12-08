"""FineVideo (HuggingFaceFV/finevideo): 43,751 YouTube videos under CC BY, each described scene by scene by its
activities, every one with its start and end. whenframe's open models learn from these described moments: the
videos are read once, their frames embedded by the four encoders whenframe ships models for, and only the
embeddings kept (no video is stored or redistributed).

The dataset is gated: accept its terms on the Hub, then `hf auth login`. Its 1,357 files are read one at a time,
each deleted once its videos are embedded.

    python scripts/finevideo.py embed --out DIR [--first 0 --last 1357] [--decoders 8]
    python scripts/finevideo.py merge --out DIR --model-dir SIGLIP2_BASE [--last N]

`embed` writes, for each of the dataset's files, DIR/NNNNN.npz (each video's frames at one a second, their
embeddings by each encoder) and DIR/NNNNN.json (each video's described moments and its credit). `merge` gathers the
first files into the caches scripts/temporal.py reads: finevideo_openvino.npz and finevideo_MODEL_openvino.npz,
finevideo_queries.json, the descriptions' embeddings by each text tower, and finevideo_credits.json, the videos'
authors as CC BY asks.

Frames are read at 240 pixels, as scripts/gpu.py reads ActivityNet's, and resized to 224 for the encoders that read
224 (docs/PROTOCOL.md). Each encoder embeds in bfloat16 on the GPU.
"""

from __future__ import annotations

import argparse
import json
import queue
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CACHE = ROOT / "results" / "cache"
REPO = "HuggingFaceFV/finevideo"
FILES = 1357
SIZE = 240
MODELS = ("siglip2-base", "pe-core-b16", "pe-core-s16-240", "pe-core-l14-224")  # the standard, small and large
BATCH = 128


def file_name(i: int) -> str:
    return f"data/train-{i:05d}-of-{FILES:05d}.parquet"


def seconds(stamp: str) -> float:
    """'00:01:16.034' -> 76.034."""
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def moments(meta: dict, duration: float) -> list[dict]:
    """A video's activities as described moments: the description, its start and end in seconds, within the video;
    one that ends before it starts, or whose times cannot be read, is left out."""
    out = []
    for scene in meta.get("scenes") or []:
        for act in scene.get("activities") or []:
            text, stamp = (act.get("description") or "").strip(), act.get("timestamp") or {}
            try:
                a, b = seconds(stamp["start_timestamp"]), min(seconds(stamp["end_timestamp"]), duration)
            except (AttributeError, KeyError, TypeError, ValueError):  # a time missing or malformed
                continue
            if text and b > a:
                out.append({"text": text, "seconds": [a, b]})
    return out


def credit(row: dict, name: str) -> dict:
    return {"channel": row.get("youtube_channel"), "title": row.get("youtube_title"),
            "url": f"https://www.youtube.com/watch?v={name}"}  # fmt: skip


# ---------------------------------------------------------------- embed
def towers(models: tuple[str, ...], device: str) -> dict:
    """Each encoder's image tower (scripts/gpu.py's) on the device, in bfloat16 on a GPU, and the size it reads."""
    import torch
    from gpu import tower

    out = {}
    for model in models:
        module, size = tower(model)
        out[model] = (module.to(device, torch.bfloat16 if device == "cuda" else torch.float32), size)
    return out


def done(out: Path, i: int, models: tuple[str, ...]) -> bool:
    return (out / f"{i:05d}.npz").exists() and all((out / f"{i:05d}.{m}.npy").exists() for m in models)


def downloads(first: int, last: int, out: Path, work: Path, models: tuple[str, ...]):
    """The dataset's files not yet embedded by these encoders, each downloaded while the one before is read (at most
    two ahead)."""
    from huggingface_hub import hf_hub_download

    ahead: queue.Queue = queue.Queue(maxsize=2)

    def fetch():
        for i in range(first, last):
            if not done(out, i, models):
                for attempt in range(5):
                    try:
                        path = hf_hub_download(REPO, file_name(i), repo_type="dataset", local_dir=work)
                        break
                    except OSError:
                        if attempt == 4:
                            raise
                        time.sleep(30)
                ahead.put((i, Path(path)))
        ahead.put(None)

    threading.Thread(target=fetch, daemon=True).start()
    while (item := ahead.get()) is not None:
        yield item


def decoded(i: int, path: Path, work: Path, pool: ThreadPoolExecutor):
    """One of the dataset's files read: each video's name, frames at one a second, duration, moments and credit."""
    import pyarrow.parquet as pq

    from whenframe.video import probe, sample_frames

    rows = pq.read_table(path).to_pylist()
    path.unlink()

    def one(k: int):
        row, meta = rows[k], rows[k]["json"]
        name = Path(meta["original_video_filename"]).stem
        video = work / f"{i:05d}-{k:03d}.mp4"
        video.write_bytes(row["mp4"])
        try:
            t, f = sample_frames(video, 1.0, SIZE)
            duration = float(probe(video).duration or len(t))
        except Exception as ex:  # noqa: BLE001 - a broken video is left out, not fatal
            print(f"left out {name}: {ex}", file=sys.stderr, flush=True)
            return None
        finally:
            video.unlink(missing_ok=True)
        if not len(t):
            return None
        return name, t, f, duration, moments(meta["content_metadata"] or {}, duration), credit(meta, name)

    return [v for v in pool.map(one, range(len(rows))) if v is not None]


def embedded(videos: list, models: dict, device: str) -> dict[str, np.ndarray]:
    """Every frame of these videos by each encoder, normalised, float16."""
    import torch
    from gpu import to_input

    frames = np.concatenate([v[2] for v in videos])
    out = {}
    with torch.no_grad():
        for model, (module, size) in models.items():
            dtype = next(module.parameters()).dtype
            parts = []
            for s in range(0, len(frames), BATCH):
                e = module(to_input(frames[s : s + BATCH], size, device).to(dtype)).float()
                parts.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16))
            out[model] = np.concatenate(parts)
    return out


def embed(args) -> None:
    """Each of the dataset's files: its videos' frames (NNNNN.npz), moments and credits (NNNNN.json), and their
    embeddings by each encoder (NNNNN.MODEL.npy); an encoder can be added later, the videos read again."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out, names = Path(args.out), tuple(args.models.split(","))
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="finevideo-", dir=args.work))
    models = towers(names, device)
    pool = ThreadPoolExecutor(args.decoders)
    ready: queue.Queue = queue.Queue(maxsize=1)  # the next file decoded while this one is embedded

    def decode():
        try:
            for i, path in downloads(args.first, args.last, out, work, names):
                ready.put((i, decoded(i, path, work, pool)))
        except BaseException as e:  # handed to the main thread, which would otherwise wait forever
            ready.put(e)
        ready.put(None)

    threading.Thread(target=decode, daemon=True).start()
    t0, frames = time.time(), 0
    while (item := ready.get()) is not None:
        if isinstance(item, BaseException):
            raise item
        i, videos = item
        for model, e in embedded(videos, models, device).items():
            np.save(out / f"{i:05d}.{model}.tmp.npy", e)
            (out / f"{i:05d}.{model}.tmp.npy").replace(out / f"{i:05d}.{model}.npy")
        counts = np.array([len(v[1]) for v in videos], np.int64)
        (out / f"{i:05d}.json").write_text(json.dumps({v[0]: {"moments": v[4], "credit": v[5]} for v in videos}))
        np.savez(out / f"{i:05d}.tmp.npz", names=np.array([v[0] for v in videos]),
                 times=np.concatenate([v[1] for v in videos]), counts=counts,
                 durations=np.array([v[3] for v in videos], np.float32))  # fmt: skip
        (out / f"{i:05d}.tmp.npz").replace(out / f"{i:05d}.npz")  # written last: a file with its .npz is done
        frames += int(counts.sum())
        print(f"{i:05d}: {len(videos)} videos, {int(counts.sum())} frames; {frames / (time.time() - t0):.0f} frames/s",
              flush=True)  # fmt: skip


# ---------------------------------------------------------------- merge
def merge(args) -> None:
    """The first embedded files gathered into the caches of a collection, as scripts/temporal.py reads them."""
    from gpu import siglip_in_float
    from moments_data import encode_blocks

    out = Path(args.out)
    models = tuple(args.models.split(","))
    files = [out / f"{i:05d}.npz" for i in range(args.last) if done(out, i, models)]
    zs = [np.load(p) for p in files]
    names = [n for z in zs for n in z["names"].tolist()]
    assert len(set(names)) == len(names), "a video in two of the dataset's files"
    counts = np.concatenate([z["counts"] for z in zs])
    shared = {"names": np.array(names), "times": np.concatenate([z["times"] for z in zs]).astype(np.float32),
              "keep": np.ones(int(counts.sum()), bool), "counts": counts,
              "starts": np.concatenate([[0], np.cumsum(counts)[:-1]]),
              "durations": np.concatenate([z["durations"] for z in zs])}  # fmt: skip
    for model in models:
        cache = "finevideo_openvino" if model == "siglip2-base" else f"finevideo_{model}_openvino"
        emb = np.concatenate([np.load(p.with_name(f"{p.stem}.{model}.npy")) for p in files])
        np.savez(CACHE / f"{cache}.npz", emb=emb, **shared)
    info = {k: v for p in files for k, v in json.loads(p.with_suffix(".json").read_text()).items()}
    queries = [{"video": n, **m} for n in names for m in info[n]["moments"]]
    (CACHE / "finevideo_queries.json").write_text(json.dumps(queries))
    (ROOT / "results" / "finevideo_credits.json").write_text(json.dumps({n: info[n]["credit"] for n in names}))
    print(f"{len(files)} files: {len(names)} videos, {int(counts.sum())} frames, {len(queries)} described moments",
          flush=True)  # fmt: skip
    texts = [q["text"] for q in queries]
    for model in models:
        path = CACHE / ("finevideo_text.npy" if model == "siglip2-base" else f"finevideo_text_{model}.npy")
        path.unlink(missing_ok=True)  # the descriptions of fewer files, from an earlier merge
        shutil.rmtree(path.with_name(path.stem + "_parts"), ignore_errors=True)
        if model == "siglip2-base":  # in float, as the other collections' (scripts/gpu.py queries)
            encode_blocks(siglip_in_float(), texts, path, args.model_dir)
        else:
            encode_blocks(model, texts, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["embed", "merge"])
    ap.add_argument("--out", required=True, help="where each of the dataset's files' embeddings are kept")
    ap.add_argument("--first", type=int, default=0, help="embed: the first of the dataset's files")
    ap.add_argument("--last", type=int, default=FILES, help="embed, merge: the dataset's files before this one")
    ap.add_argument("--decoders", type=int, default=8, help="embed: videos decoded at once")
    ap.add_argument("--work", help="embed: where the files and videos wait while read (deleted after)")
    ap.add_argument("--models", default=",".join(MODELS), help="embed, merge: the encoders, comma-separated")
    ap.add_argument("--model-dir", help="merge: SigLIP 2 B/16's files (onnx/text_model.onnx), its text in float")
    args = ap.parse_args()
    {"embed": embed, "merge": merge}[args.stage](args)


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # the decoders' threads would keep a failed run waiting forever
        import os
        import traceback

        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
