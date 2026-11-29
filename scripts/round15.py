"""The fifteenth round (docs/PROTOCOL.md): the small model again, PE core S/16 with its frames read at 256 pixels,
taught by the fourteenth round's large model.

Stage 1, on the tuning sets (PE core S/16 at 256 pixels exported and checked first: scripts/small.py sample, then
export, check, compress and install for pe-core-s16-256):

    python scripts/compare.py extract --dataset D --models pe-core-s16-256   # D: didemo-train, charades-tuning,
                                                                             #    youcook2, unav
    python scripts/round15.py bank ARGS     # its query bank and spans' strength
    python scripts/round15.py tune ARGS     # on the four tuning sets, its speech and sound weights chosen there
    python scripts/round15.py cost --videos DIDEMO_TEST_VIDEOS   # its indexing cost, then the current model's
    python scripts/round15.py stage1 ARGS   # its files and text time beside, and the rule: results/round15_stage1.json

ARGS are scripts/compare.py's (--annotations, --youcook2-annotations, --unav-annotations, --clap-dir, ...).

`bank` and `tune` choose its settings as the thirteenth round chose its candidates' (scripts/round13.py bank and
tune): the bank's beta and strength on DiDeMo's tuning videos over the fourth round's grid, then the bank's strength
for adaptive spans on YouCook2's tuning steps (results/round15_bank.json), then its speech and sound weights on the
tuning sets (scripts/compare.py tune --round 15, results/round15_tuned.json). `cost` measures its indexing cost and
the current model's, each in a process of its own, one after the other on an idle machine, as the eleventh round
measured them (scripts/compare.py cost --round 15, results/round15_cost.json). `stage1` applies the rule, the
thirteenth round's limits: stage 2 only if its files weigh at most 150 MB and it indexes at most at half the current
model's cost. Reported beside: the thirteenth round's S/16 at 224 and at 384 pixels, as measured then.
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

CANDIDATE = "pe-core-s16-256"
CURRENT = "siglip2-base+pe-core-b16"  # the current model: both encoders, each frame decoded once
MAX_MB, MAX_COST_SHARE = 150.0, 0.5  # the thirteenth round's limits
BANK = ROOT / "results" / "round15_bank.json"
TUNED = ROOT / "results" / "round15_tuned.json"
COST = ROOT / "results" / "round15_cost.json"
STAGE1 = ROOT / "results" / "round15_stage1.json"
EARLIER = ("pe-core-s16-224", "pe-core-s16-384")  # the thirteenth round's S/16, reported beside


def chosen_bank() -> dict:
    return json.loads(BANK.read_text()) if BANK.exists() else {}


def with_banks() -> None:
    """S/16 at 256's spec with the bank settings chosen for it (results/round15_bank.json)."""
    from whenframe import encoder

    for model, b in chosen_bank().items():
        encoder.MODELS[model] = replace(encoder.MODELS[model], bank_beta=b["bank"]["beta"],
                                        bank_lambda=b["bank"]["lam"], spans_lambda=b["spans"]["lam"])  # fmt: skip


def bank(args) -> None:
    """As scripts/round13.py's bank, for S/16 at 256 pixels."""
    import round13

    round13.BANK, round13.CANDIDATES = BANK, (CANDIDATE,)
    round13.bank(args)


def tune(args) -> None:
    """S/16 at 256 pixels measured once with its bank settings (a stopped stage resumes)."""
    import compare

    with_banks()
    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    spec = f"{CANDIDATE}={CANDIDATE}:"
    if done.get(CANDIDATE, {}).get("spec") != spec:
        args.round, args.candidates = 15, spec
        compare.tune(args)


def cost(args) -> None:
    """S/16 at 256 pixels, then the current model, each in a process of its own (scripts/compare.py cost --round
    15); a model measured before is not measured again."""
    for model in (CANDIDATE, CURRENT):
        if model in (json.loads(COST.read_text()) if COST.exists() else {}):
            continue
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "compare.py"), "cost", "--round", "15",
                        "--videos", args.videos, "--models", model], check=True)  # fmt: skip


def stage1(args) -> None:
    import didemo
    import round14

    tuned, costs = json.loads(TUNED.read_text()), json.loads(COST.read_text())
    _, queries, _ = didemo.load("train", args.annotations)
    texts = [q["text"] for q in queries[:200]]
    mine, current = costs[CANDIDATE]["cpu_min_per_hour"], costs[CURRENT]["cpu_min_per_hour"]
    limit = MAX_COST_SHARE * current
    mb = round14.files_mb(CANDIDATE)
    then_tuned = json.loads((ROOT / "results" / "round13_tuned.json").read_text())
    then_cost = json.loads((ROOT / "results" / "round13_cost.json").read_text())
    out = {
        "tuning": {k: tuned[CANDIDATE][k] for k in ("didemo", "charades", "youcook2", "unav", "mean")},
        "mb": mb, "mb_limit": MAX_MB,
        "cost": mine, "current_cost": current, "cost_limit": limit, "share": mine / current,
        "text_ms": 1000 * round14.text_time(CANDIDATE, texts),
        "thirteenth": {m: {"mean": then_tuned[m]["mean"], "cost": then_cost[m]["cpu_min_per_hour"],
                           "share": then_cost[m]["cpu_min_per_hour"] / then_cost[CURRENT]["cpu_min_per_hour"]}
                       for m in EARLIER},
        "within_mb": mb <= MAX_MB, "within_cost": mine <= limit, "stage2": mb <= MAX_MB and mine <= limit,
    }  # fmt: skip
    STAGE1.write_text(json.dumps(out, indent=1))
    print(f"{CANDIDATE}: tuning mean {100 * out['tuning']['mean']:.2f}, {mb:.1f} MB (at most {MAX_MB:g}), "
          f"{mine:.2f} CPU min per hour against the current model's {current:.2f} ({out['share']:.3f} of it, at most "
          f"{MAX_COST_SHARE:g}), text {out['text_ms']:.1f} ms")  # fmt: skip
    for m, r in out["thirteenth"].items():
        print(f"the thirteenth round's {m}: tuning mean {100 * r['mean']:.2f}, {r['share']:.3f} of the cost then")
    print("stage 2" if out["stage2"] else "the rule is not met: the round ends here")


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
