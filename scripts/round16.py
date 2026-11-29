"""The sixteenth round (docs/PROTOCOL.md): the small model at 240 pixels, PE core S/16 taught by the fourteenth
round's large model; S/16 at 224 pixels should S/16 at 240 not be within the thirteenth round's limits.

Stage 1, on the tuning sets (S/16 at 240 pixels exported and checked first: scripts/small.py sample, then export,
check, compress and install for pe-core-s16-240; S/16 at 224's files as the thirteenth round installed them):

    python scripts/compare.py extract --dataset D --models pe-core-s16-240,pe-core-s16-224   # D: didemo-train,
                                                                    #    charades-tuning, youcook2, unav
    python scripts/round16.py bank ARGS     # each candidate's query bank and spans' strength
    python scripts/round16.py tune ARGS     # each on the four tuning sets, its speech and sound weights chosen there
    python scripts/round16.py cost --videos DIDEMO_TEST_VIDEOS   # each candidate's indexing cost, then the current
                                                                 # model's, one after the other
    python scripts/round16.py stage1 ARGS   # files and text times beside, and the rule: results/round16_stage1.json

ARGS are scripts/compare.py's (--annotations, --youcook2-annotations, --unav-annotations, --clap-dir, ...).

`bank` and `tune` choose each candidate's settings as the thirteenth and fifteenth rounds chose theirs
(scripts/round13.py bank, scripts/compare.py tune --round 16; results/round16_bank.json, results/round16_tuned.json).
`cost` measures each candidate's indexing cost and the current model's, each in a process of its own, one after the
other on an idle machine (scripts/compare.py cost --round 16, results/round16_cost.json). `stage1` applies the rule:
of the candidates whose files weigh at most 150 MB and that index at most at half the current model's cost, the one
with the highest tuning mean goes to stage 2. Reported beside: the fifteenth round's S/16 at 256 pixels as measured
then.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CANDIDATES = ("pe-core-s16-240", "pe-core-s16-224")  # in the protocol's order (the first on a tie)
CURRENT = "siglip2-base+pe-core-b16"  # the current model: both encoders, each frame decoded once
MAX_MB, MAX_COST_SHARE = 150.0, 0.5  # the thirteenth round's limits
BANK = ROOT / "results" / "round16_bank.json"
TUNED = ROOT / "results" / "round16_tuned.json"
COST = ROOT / "results" / "round16_cost.json"
STAGE1 = ROOT / "results" / "round16_stage1.json"


def chosen_bank() -> dict:
    return json.loads(BANK.read_text()) if BANK.exists() else {}


def with_banks() -> None:
    """Each candidate's spec with the bank settings chosen for it (results/round16_bank.json)."""
    from whenframe import encoder

    for model, b in chosen_bank().items():
        encoder.MODELS[model] = replace(encoder.MODELS[model], bank_beta=b["bank"]["beta"],
                                        bank_lambda=b["bank"]["lam"], spans_lambda=b["spans"]["lam"])  # fmt: skip


def bank(args) -> None:
    """As scripts/round13.py's bank, for the two candidates."""
    import round13

    round13.BANK, round13.CANDIDATES = BANK, CANDIDATES
    round13.bank(args)


def tune(args) -> None:
    """Each candidate measured once with its bank settings (a stopped stage resumes with those not measured yet)."""
    import compare

    with_banks()
    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    todo = [f"{m}={m}:" for m in CANDIDATES if done.get(m, {}).get("spec") != f"{m}={m}:"]
    if todo:
        args.round, args.candidates = 16, ",".join(todo)
        compare.tune(args)


def cost(args) -> None:
    """Each candidate, then the current model, each in a process of its own (scripts/compare.py cost --round 16); a
    model measured before is not measured again."""
    for model in (*CANDIDATES, CURRENT):
        if model in (json.loads(COST.read_text()) if COST.exists() else {}):
            continue
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "compare.py"), "cost", "--round", "16",
                        "--videos", args.videos, "--models", model], check=True)  # fmt: skip


def stage1(args) -> None:
    import didemo
    import round14

    tuned, costs = json.loads(TUNED.read_text()), json.loads(COST.read_text())
    _, queries, _ = didemo.load("train", args.annotations)
    texts = [q["text"] for q in queries[:200]]
    current = costs[CURRENT]["cpu_min_per_hour"]
    limit = MAX_COST_SHARE * current
    rows = {}
    for m in CANDIDATES:
        mine, mb = costs[m]["cpu_min_per_hour"], round14.files_mb(m)
        rows[m] = {"tuning": {k: tuned[m][k] for k in ("didemo", "charades", "youcook2", "unav", "mean")},
                   "mb": mb, "cost": mine, "share": mine / current, "text_ms": 1000 * round14.text_time(m, texts),
                   "within": mb <= MAX_MB and mine <= limit}  # fmt: skip
    within = [m for m in CANDIDATES if rows[m]["within"]]
    kept = max(within, key=lambda m: rows[m]["tuning"]["mean"]) if within else None  # the first on a tie
    then = json.loads((ROOT / "results" / "round15_stage1.json").read_text())
    beside = {"pe-core-s16-256": {"mean": then["tuning"]["mean"], "share": then["share"]}}
    out = {"current_cost": current, "cost_limit": limit, "mb_limit": MAX_MB, "candidates": rows, "kept": kept,
           "fifteenth": beside}  # fmt: skip
    STAGE1.write_text(json.dumps(out, indent=1))
    for m, r in rows.items():
        print(f"{m}: tuning mean {100 * r['tuning']['mean']:.2f}, {r['mb']:.1f} MB, {r['cost']:.4f} CPU min per hour "
              f"against the current model's {current:.4f} ({r['share']:.4f} of it, at most {MAX_COST_SHARE:g}), text "
              f"{r['text_ms']:.1f} ms{'' if r['within'] else ', outside the limits'}")  # fmt: skip
    print(f"kept: {kept}" if kept else "neither is within the limits: the round ends here")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bank", "tune", "cost", "stage1"])
    ap.add_argument("--annotations", help="DiDeMo's didemo_train.json")
    ap.add_argument("--test-annotations")
    ap.add_argument("--charades-annotations")
    ap.add_argument("--youcook2-annotations")
    ap.add_argument("--unav-annotations")
    ap.add_argument("--clap-dir")
    ap.add_argument("--model-dir")
    ap.add_argument("--videos", help="cost: the folder of DiDeMo's test videos")
    args = ap.parse_args()
    {"bank": bank, "tune": tune, "cost": cost, "stage1": stage1}[args.stage](args)


if __name__ == "__main__":
    main()
