"""Score a method's predictions on OrderBench, for each set and for all its pairs:

- placed: the moment predicted for "A, then B" overlaps the target (from the start of A to the end of B) with an
  intersection over union of 0.5 or more;
- order: the method scores "A, then B" above "B, then A" in the video (strictly: a tie is wrong).

With --against, the pairs on which each method is right and the other wrong are counted, with the two-sided exact sign
test over them.

    python score.py orderbench.json predictions.json [--against other.json] [--json scores.json]

A predictions file: {"method": "...", "pairs": {"charades-000": {"moment": [start, end], "ab": 0.71, "ba": 0.42}, ...}}
with times in seconds. A pair left out is wrong on both measures; one without "ab" and "ba" is wrong on order.
Needs only Python.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

SETS = ("charades", "didemo", "youcook2")
MEASURES = ("placed", "order")


def iou(a: list[float], b: list[float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact binomial test of wins against losses, ties left out."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)


def items(bench: dict[str, Any], predictions: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    """For each set: each pair's placed (0 or 1), order (0 or 1) and IoU, in the benchmark's order."""
    out: dict[str, dict[str, list[float]]] = {k: {"placed": [], "order": [], "iou": []} for k in SETS}
    for p in bench["pairs"]:
        guess = predictions["pairs"].get(p["id"], {})
        overlap = iou(guess["moment"], p["target"]) if "moment" in guess else 0.0
        right = "ab" in guess and "ba" in guess and guess["ab"] > guess["ba"]
        out[p["set"]]["placed"].append(float(overlap >= 0.5))
        out[p["set"]]["order"].append(float(right))
        out[p["set"]]["iou"].append(overlap)
    return out


def summary(per: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float]]:
    every = {m: [x for k in SETS for x in per[k][m]] for m in (*MEASURES, "iou")}
    out = {k: {m: 100 * sum(v) / len(v) for m, v in per[k].items()} | {"pairs": len(per[k]["placed"])} for k in SETS}
    out["all"] = {m: 100 * sum(v) / len(v) for m, v in every.items()} | {"pairs": len(every["placed"])}
    return out


def compare(per: dict[str, dict[str, list[float]]], other: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    out = {}
    for m in MEASURES:
        a = [x for k in SETS for x in per[k][m]]
        b = [x for k in SETS for x in other[k][m]]
        wins = sum(x > y for x, y in zip(a, b, strict=True))
        losses = sum(x < y for x, y in zip(a, b, strict=True))
        out[m] = {"better": wins, "worse": losses, "p": sign_test(wins, losses)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bench", type=Path, help="orderbench.json, as build.py writes it")
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--against", type=Path, help="another method's predictions, for the sign test")
    ap.add_argument("--json", type=Path, help="write the scores there too")
    args = ap.parse_args()
    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    mine = json.loads(args.predictions.read_text(encoding="utf-8"))
    per = items(bench, mine)
    result: dict[str, Any] = {"method": mine.get("method", args.predictions.stem), "scores": summary(per)}
    print(f"{result['method']}: placed (IoU >= 0.5) and order right, % of the pairs")
    for k, s in result["scores"].items():
        print(f"  {k:9} {s['placed']:6.2f} {s['order']:6.2f}   mean IoU {s['iou']:5.1f}   ({s['pairs']} pairs)")
    if args.against:
        theirs = json.loads(args.against.read_text(encoding="utf-8"))
        result["against"] = {"method": theirs.get("method", args.against.stem)}
        result["against"] |= compare(per, items(bench, theirs))
        print(f"against {result['against']['method']}, pairs better / worse, sign test:")
        for m in MEASURES:
            c = result["against"][m]
            print(f"  {m:6} {c['better']:4} / {c['worse']:4}   p = {c['p']:.3g}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
