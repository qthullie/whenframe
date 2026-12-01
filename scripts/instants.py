"""The instants at which whenframe's caches hold frames (docs/PROTOCOL.md, seventeenth round), for another computer.

For each dataset of scripts/compare.py (the collections whenframe's models learnt from, the tuning sets and the four
tests): the names of its videos, each frame's time, whether the tool keeps it (repeats skipped), and each video's
first frame, number of frames and duration. No embedding and no picture: what another computer needs to decode the
same frames from the same copies of the videos (scripts/gpu.py frames), checked against these instants as
scripts/compare.py extract checks its own.

    python scripts/instants.py export     # results/cache's caches -> results/instants/DATASET.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "results" / "instants"


def export(args) -> None:
    from compare import BASE, CACHE

    OUT.mkdir(parents=True, exist_ok=True)
    for dataset, name in BASE.items():
        z = np.load(CACHE / f"{name}.npz", allow_pickle=False)
        times = z["times"].astype(np.float32)
        keep = z["keep"].astype(bool) if "keep" in z.files else np.ones(len(times), bool)
        durations = z["durations"] if "durations" in z.files else z["duration"]
        record = {"names": z["names"].astype(str), "times": times, "keep": keep, "starts": z["starts"].astype(np.int64),
                  "counts": z["counts"].astype(np.int64), "durations": durations.astype(np.float32)}  # fmt: skip
        assert record["starts"][-1] + record["counts"][-1] == len(times), dataset
        np.savez_compressed(OUT / f"{dataset}.npz", **record)
        size = (OUT / f"{dataset}.npz").stat().st_size / 1e6
        print(f"{dataset}: {len(record['names'])} videos, {len(times)} frames, {size:.2f} MB")


def load(dataset: str) -> dict[str, np.ndarray]:
    z = np.load(OUT / f"{dataset}.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export"])
    args = ap.parse_args()
    {"export": export}[args.stage](args)


if __name__ == "__main__":
    main()
