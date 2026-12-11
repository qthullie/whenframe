"""Three ways of placing "A, then B" on OrderBench, on whenframe libraries of its videos (pip install whenframe):

- head: whenframe's order head, which reads the video's frames with the two clauses each embedded alone;
- phrase: the whole phrase embedded as one text, the moment its best window of 4 s or more (the mean cosine of the
  window's frames to the text, minus that of the rest of the video); "A, then B" against "B, then A" by that score;
- apart: each clause's best window that way; the moment the smallest one holding both, the order right when A's
  window's middle comes before B's.

Each method reads a video's frames at one a second, as the order head does. Index each set's videos first, one
library a set, as whenframe's test did: every frame of Charades-STA's, DiDeMo's and YouCook2's with repeats skipped
(the default). DiDeMo's frames after its first 30 s, which its annotators did not see, are left out here.

    whenframe --library libs/charades index --dedup 0 charades_videos/
    whenframe --library libs/didemo index didemo_videos/
    whenframe --library libs/youcook2 index youcook2_videos/
    python reference.py orderbench.json --method head --out head.json \\
        --library charades=libs/charades --library didemo=libs/didemo --library youcook2=libs/youcook2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from whenframe import __version__, order
from whenframe.encoder import normalize
from whenframe.half import to_float32
from whenframe.library import Library

SECONDS = {"didemo": 30.0}  # what DiDeMo's annotators saw of each video
SHORTEST = 4  # frames: the shortest window the phrase and apart methods place


def best_windows(frames: np.ndarray, texts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each text (Q, d), the best window [s, e) of frames (n, d) of at least SHORTEST frames, by the mean cosine
    inside it minus the mean cosine outside it: the scores (Q,) and the windows (Q, 2)."""
    sims = normalize(frames.astype(np.float32)) @ normalize(texts.astype(np.float32)).T
    n = len(sims)
    s, e = np.triu_indices(n + 1, k=1)
    length = e - s
    cum = np.concatenate([np.zeros((1, sims.shape[1])), np.cumsum(sims, 0, dtype=np.float64)])
    total = cum[e] - cum[s]
    inside = total / length[:, None]
    rest = (cum[-1][None, :] - total) / np.maximum(n - length, 1)[:, None]
    score = inside - np.where((length >= n)[:, None], inside, rest)
    score[length < min(SHORTEST, n)] = -np.inf
    best = score.argmax(0)
    return score[best, np.arange(score.shape[1])], np.stack([s[best], e[best]], -1)


def per_second(library: Library, kind: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each video's frames at one a second, as the order head reads them, and the seconds, by the video's name."""
    videos, embs, times = library.snapshot()
    out = {}
    for v in videos:
        t = np.asarray(times[v.start : v.start + v.count])
        keep = t < SECONDS[kind] if kind in SECONDS else np.ones(len(t), bool)
        rows, seconds = order.each_second(t[keep])
        frames = to_float32(np.asarray(embs[library.settings.model][v.start : v.start + v.count]))[keep]
        out[Path(v.path).stem] = (frames[rows], seconds)
    return out


def place(method: str, library: Library, frames: np.ndarray, seconds: np.ndarray, p: dict[str, Any]) -> dict[str, Any]:
    """One pair's moment and its scores of "A, then B" (ab) and "B, then A" (ba)."""
    encode = library.encoder.encode_texts
    if method == "head":
        head = order.head_for(library.settings.model)
        if head is None:
            raise SystemExit(f"whenframe has no order head for {library.settings.model}")
        ((start, end, ab),) = head.place_many([(frames, seconds)], encode(p["clauses"]))
        ((_, _, ba),) = head.place_many([(frames, seconds)], encode(p["swapped_clauses"]))
        return {"moment": [start, end], "ab": ab, "ba": ba}
    texts = [p["phrase"], p["swapped"]] if method == "phrase" else p["clauses"]
    score, w = best_windows(frames, encode(texts))
    found = [(float(seconds[a]), float(seconds[b - 1] + 1.0)) for a, b in w]
    if method == "phrase":
        return {"moment": list(found[0]), "ab": float(score[0]), "ba": float(score[1])}
    middle = [(a + b) / 2 for a, b in found]
    hull = [min(found[0][0], found[1][0]), max(found[0][1], found[1][1])]
    return {"moment": hull, "ab": middle[1] - middle[0], "ba": middle[0] - middle[1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bench", type=Path, help="orderbench.json, as build.py writes it")
    ap.add_argument("--method", choices=("head", "phrase", "apart"), required=True)
    ap.add_argument("--library", action="append", required=True, metavar="SET=FOLDER", help="a set's library")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    folders = dict(spec.split("=", 1) for spec in args.library)
    found: dict[str, Any] = {}
    for kind, folder in folders.items():
        library = Library(folder)
        frames = per_second(library, kind)
        pairs = [p for p in bench["pairs"] if p["set"] == kind]
        missing = sorted({p["video"] for p in pairs} - set(frames))
        if missing:
            print(f"{kind}: {len(missing)} videos are not in {folder}; their pairs are left out", file=sys.stderr)
        for p in pairs:
            if p["video"] in frames:
                found[p["id"]] = place(args.method, library, *frames[p["video"]], p)
        print(f"{kind}: {sum(p['id'] in found for p in pairs)} of {len(pairs)} pairs placed", file=sys.stderr)
    method = {"head": f"whenframe {__version__}, order head", "phrase": "the phrase, best window",
              "apart": "the clauses apart, best windows"}[args.method]  # fmt: skip
    lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in found.items())
    args.out.write_text(f'{{\n "method": {json.dumps(method)},\n "pairs": {{\n{lines}\n }}\n}}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
