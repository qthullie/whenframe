"""Build OrderBench from the annotation files it names.

OrderBench ships no annotation text and no video. pairs.json lists each pair as a video and two rows of a source
annotation file: a description of what happens first (A) and of what happens next (B). This script reads those files,
checks each against its SHA-256, draws the pairs again as they were drawn, checks that they are the ones listed, and
writes orderbench.json: for each pair, the phrase "A, then B", its two clauses, their moments and the target moment
(from the start of A to the end of B).

    python build.py ANNOTATIONS --download     # fetch the three files into ANNOTATIONS first
    python build.py ANNOTATIONS --out orderbench.json

Needs numpy and pyarrow.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
GAP = 10.0  # B starts at most 1 s before A ends and at most this many seconds after
PAIRS = 400  # pairs drawn from each set
SEGMENT = 5.0  # DiDeMo's moments are given in segments of five seconds
SETS = ("charades", "didemo", "youcook2")


def stem(name: str) -> str:
    return Path(name).stem


def didemo_moment(times: list[list[int]], duration: float) -> tuple[float, float]:
    """The segments most annotators chose, in seconds, ending with the video (and at least a second long)."""
    (a, b), _ = Counter(map(tuple, times)).most_common(1)[0]
    return a * SEGMENT, min((b + 1) * SEGMENT, max(duration, a * SEGMENT + 1.0))


def rows(kind: str, path: Path, videos: dict[str, float]) -> list[dict[str, Any]]:
    """The set's annotation rows of the benchmark's videos, in the file's order: row, text, video and moment."""
    if kind == "didemo":
        items = json.loads(path.read_text(encoding="utf-8"))
        return [
            {
                "row": i,
                "text": a["description"].strip(),
                "video": stem(a["video"]),
                "moment": didemo_moment(a["times"], videos[stem(a["video"])]),
            }
            for i, a in enumerate(items)
            if stem(a["video"]) in videos
        ]
    import pyarrow.parquet as pq

    table = pq.read_table(path).to_pylist()
    if kind == "charades":
        return [
            {
                "row": i,
                "text": r["caption"].strip(),
                "video": stem(r["video"]),
                "moment": (max(0.0, float(r["timestamp"][0])), min(float(r["timestamp"][1]), videos[stem(r["video"])])),
            }
            for i, r in enumerate(table)
            if stem(r["video"]) in videos
        ]
    return [
        {
            "row": i,
            "text": r["sentence"].strip(),
            "video": r["youtube_id"],
            "moment": (float(r["segment"][0]), float(r["segment"][1])),
        }
        for i, r in enumerate(table)
        if r["youtube_id"] in videos
    ]


def ordered(moments: list[tuple[float, float, str]]) -> list[tuple[int, int]]:
    """The pairs (i, j) of one video's moments where j follows i: it starts from 1 s before i ends to GAP seconds
    after, ends after i, and says something else."""
    out = []
    for i, (_, b1, t1) in enumerate(moments):
        for j, (a2, b2, t2) in enumerate(moments):
            if b1 - 1 <= a2 <= b1 + GAP and b2 > b1 and t1.strip().lower() != t2.strip().lower():
                out.append((i, j))
    return out


def phrase(a: str, b: str) -> str:
    return f"{a.rstrip('.')}, then {b[0].lower()}{b[1:].rstrip('.')}"


def clauses(a: str, b: str) -> list[str]:
    """The two clauses of phrase(a, b), as they read in it."""
    return [a.rstrip("."), f"{b[0].lower()}{b[1:].rstrip('.')}"]


def draw(found: list[dict[str, Any]]) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], int]:
    """Every ordered pair of the set (videos in the order the file first names them), shuffled once with seed 0: the
    first PAIRS of them, and how many there are."""
    by_video: dict[str, list[dict[str, Any]]] = {}
    for r in found:
        by_video.setdefault(r["video"], []).append(r)
    pairs = []
    for rs in by_video.values():
        for i, j in ordered([(r["moment"][0], r["moment"][1], r["text"]) for r in rs]):
            pairs.append((rs[i], rs[j]))
    total = len(pairs)
    np.random.default_rng(0).shuffle(pairs)
    return pairs[:PAIRS], total


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(sources: dict[str, dict[str, str]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for source in sources.values():
        path = folder / source["file"]
        if path.exists() and sha256(path) == source["sha256"]:
            continue
        print(f"downloading {source['url']}", file=sys.stderr)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(source["url"], timeout=120) as r, open(part, "wb") as f:
            f.write(r.read())
        part.replace(path)


def build(spec: dict[str, Any], folder: Path) -> dict[str, Any]:
    listed: dict[str, list[dict[str, Any]]] = {kind: [] for kind in SETS}
    for p in spec["pairs"]:
        listed[p["set"]].append(p)
    out = []
    for kind in SETS:
        source = spec["sources"][kind]
        path = folder / source["file"]
        if sha256(path) != source["sha256"]:
            raise SystemExit(f"{path} is not the file OrderBench was drawn from: get it with --download")
        videos = spec["videos"][kind]
        pairs, total = draw(rows(kind, path, videos))
        drawn = [(a["video"], a["row"], b["row"]) for a, b in pairs]
        if total != spec["found"][kind] or drawn != [(p["video"], p["a"], p["b"]) for p in listed[kind]]:
            raise SystemExit(f"{kind}: the pairs drawn again are not those of pairs.json")
        for p, (a, b) in zip(listed[kind], pairs, strict=True):
            out.append(
                {
                    "id": p["id"],
                    "set": kind,
                    "video": p["video"],
                    "duration": videos[p["video"]],
                    "phrase": phrase(a["text"], b["text"]),
                    "clauses": clauses(a["text"], b["text"]),
                    "swapped": phrase(b["text"], a["text"]),
                    "swapped_clauses": clauses(b["text"], a["text"]),
                    "A": {"row": a["row"], "text": a["text"], "moment": list(a["moment"])},
                    "B": {"row": b["row"], "text": b["text"], "moment": list(b["moment"])},
                    "target": [a["moment"][0], b["moment"][1]],
                }
            )
    return {"name": spec["name"], "version": spec["version"], "task": spec["task"], "pairs": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("annotations", type=Path, help="folder holding the three annotation files")
    ap.add_argument("--download", action="store_true", help="fetch the annotation files into the folder first")
    ap.add_argument("--pairs", type=Path, default=HERE / "pairs.json", help="the benchmark's definition")
    ap.add_argument("--out", type=Path, default=Path("orderbench.json"))
    args = ap.parse_args()
    spec = json.loads(args.pairs.read_text(encoding="utf-8"))
    if args.download:
        fetch(spec["sources"], args.annotations)
    bench = build(spec, args.annotations)
    lines = ",\n".join(f"  {json.dumps(p, ensure_ascii=False)}" for p in bench.pop("pairs"))
    head = ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in bench.items())
    args.out.write_text(f'{{\n{head},\n "pairs": [\n{lines}\n ]\n}}\n', encoding="utf-8")
    print(f"{args.out}: {len(spec['pairs'])} pairs, as listed", file=sys.stderr)


if __name__ == "__main__":
    main()
