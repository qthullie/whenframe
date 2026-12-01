"""The seventeenth round (docs/PROTOCOL.md): PE core S/16's image tower trained on described moments on a GPU
(scripts/gpu.py, docs/GPU.md), on the four collections (candidate B) or with ActivityNet Captions' too (C), then
whenframe's model on its frames, against the current small model (A).

On the measuring computer, the share of each learnt tower (scripts/gpu.py export's folders, from the private
repository qthullie/whenframe-lab's exports/, named B-0.25 ... C-1):

    python scripts/round17.py towers --exports LAB/exports ARGS   # results/round17_towers.json, round17_shares.json

On the GPU computer, whenframe's model on each candidate's frames at its share (embedded first by scripts/gpu.py
embed --export, docs/GPU.md):

    python scripts/round17.py model --candidate B --frames FRAMES --lab LAB   # then C; LAB/models/ goes back

On the measuring computer, stage 1's rule:

    python scripts/round17.py stage1 --models LAB/models ARGS     # results/round17_stage1.json

ARGS are scripts/compare.py's (--annotations, --youcook2-annotations, --unav-annotations, --clap-dir, --videos for
DiDeMo's tuning videos, --work).

`towers` installs each export in whenframe's cache as an encoder of its own (pe-core-s16-240-b50: B at 0.5), with
S/16 at 240's text tower, tokenizer, query bank and spans' strength (the same files: its text tower did not learn),
embeds the four tuning sets with the eight at once (each video decoded once), and measures each alone, as the tool
searches without whenframe's model (scripts/compare.py tune --round 17), S/16 at 240 alone measured again beside;
each candidate keeps the share with the highest tuning mean (the smaller share on a tie).

`model` embeds the frames it needs with the candidate's export at its share (scripts/gpu.py embed --export: the
8-bit weights as shipped), then trains whenframe's model on them by the sixteenth round's kept recipe
(results/round16_stage2.json: v4's flags, taught at weight 10 by the large model, v3 and v6 fused at PE's weight 2),
the teacher's arrays written first from the frames embedded on that computer by SigLIP 2 B/16 and PE core L/14
(scripts/round11.py teacher); the run is checked against the recipe the sixteenth round logged, exported as the
package would ship it (alpha 1), and copied with its log to LAB/models with their SHA-256. With --without, a
left-out run (stage 2): the tower trained without that collection, at the same share (exports/C-0.5-no-charades),
and the large model's runs without it as the teacher.

`stage1` measures A (the package's small model, measured again), B and C on the four tuning sets, each with its
speech and sound weights chosen there, and applies the rule: the better of B and C (B on a tie) goes to stage 2 if
its mean is at least 1.5 points above A's; otherwise the round ends there and nothing changes in whenframe.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SMALL = "pe-core-s16-240"
CANDIDATES = ("B", "C")  # in the protocol's order (the first on a tie)
SHARES = (0.25, 0.5, 0.75, 1.0)  # the learnt tower's share (WiSE-FT), in the protocol's order (the first on a tie)
TUNING = ("didemo-train", "charades-tuning", "youcook2", "unav")  # the datasets holding the four tuning sets
RULE = 0.015  # stage 1: the better of B and C at least 1.5 points above A
KEYS = ("didemo", "charades", "youcook2", "unav", "mean")
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results" / "temporal"
TOWERS = ROOT / "results" / "round17_towers.json"
SHARES_FILE = ROOT / "results" / "round17_shares.json"
STAGE1 = ROOT / "results" / "round17_stage1.json"
TUNED = ROOT / "results" / "round17_tuned.json"
RECIPE = OUT / "small16-d10.json"  # the sixteenth round's kept run, as it logged its recipe
# the descriptions' embeddings each measure reads, by scripts/compare.py's keys: S/16's, the same for a learnt tower
TEXTS = ("didemo_train", "charades_tuning", "youcook2", "unav_labels", "didemo_test", "charades_test")
COLLECTIONS = ("msrvtt", "charades", "youcook2", "tempo")  # besides DiDeMo's, as the sixteenth round's runs
# the files whenframe's model is checked on while it learns: DiDeMo's tuning videos, Charades-STA's held-out ones
CHECKS = {"didemo": "didemo-train", "charades": "charades-tuning"}


def log(text: str) -> None:
    import time

    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {text}", flush=True)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def tower_name(candidate: str, alpha: float, without: str = "") -> str:
    """The name a learnt tower's files and frames are kept under: pe-core-s16-240-b50 for B at 0.5."""
    return f"{SMALL}-{candidate.lower()}{round(100 * alpha)}" + (f"-no-{without}" if without else "")


def run_name(candidate: str, without: str = "") -> str:
    """whenframe's model on a candidate's frames: results/temporal/small17-b.npz."""
    return f"small17-{candidate.lower()}" + (f"-no-{without}" if without else "")


def sha256(path: Path) -> str:
    from gpu import sha256 as digest

    return digest(path)


# ---------------------------------------------------------------- a learnt tower as an encoder of its own
def register(name: str) -> None:
    """A learnt tower for this process: S/16 at 240's spec (text tower, query bank and its settings, scale and bias)
    but its own files in whenframe's cache, and the query bank the package ships for S/16 at 240."""
    from whenframe import bank, encoder

    encoder.MODELS[name] = replace(encoder.MODELS[SMALL], repo=f"whenframe/{name}", sources=())
    bank.BANKS[name] = bank.BANKS[SMALL]


def install(folder: Path, name: str) -> dict:
    """An export's 8-bit image tower into whenframe's cache as `name`'s, beside S/16 at 240's text tower and
    tokenizer (linked: the same files); the descriptions' embeddings and DiDeMo's bank linked under its name too.
    Returns its image tower's files with their SHA-256."""
    from whenframe.encoder import MODELS, cache_dir

    own = cache_dir() / "models" / MODELS[SMALL].repo.replace("/", "--")
    dest = cache_dir() / "models" / f"whenframe/{name}".replace("/", "--")
    (dest / "onnx").mkdir(parents=True, exist_ok=True)
    files = {}
    for f in ("onnx/vision_model_int8.xml", "onnx/vision_model_int8.bin"):
        if not (dest / f).exists():
            shutil.copyfile(folder / f, dest / f".{Path(f).name}.part")
            (dest / f".{Path(f).name}.part").replace(dest / f)
        files[f] = sha256(dest / f)
        assert files[f] == sha256(folder / f), f"{dest / f}: not {folder / f}"
    for f in ("tokenizer.json", "onnx/text_model_int8.xml", "onnx/text_model_int8.bin"):
        if not (dest / f).exists():
            (dest / f).symlink_to(own / f)
    links = [(f"{k}_text_compare_{name}.npy", f"{k}_text_compare_{SMALL}.npy") for k in TEXTS]
    links.append((f"didemo_bank_text_{name}.npy", f"didemo_bank_text_{SMALL}.npy"))
    for link, target in links:
        if (CACHE / target).exists() and not (CACHE / link).exists():
            (CACHE / link).symlink_to(target)
    return files


def exports(folder: Path) -> dict[str, dict]:
    """The eight exports (B-0.25 ... C-1), each checked: S/16 at 240's tower at the share its folder names."""
    found = {}
    for sub in sorted(p for p in folder.iterdir() if p.is_dir() and "-no-" not in p.name):  # not stage 2's
        info = json.loads((sub / "export.json").read_text())
        candidate, _, share = sub.name.partition("-")
        assert info["model"] == SMALL and candidate in CANDIDATES, f"{sub}: {info}"
        assert float(share) == info["alpha"] and info["alpha"] in SHARES, f"{sub}: share {info['alpha']}"
        found[tower_name(candidate, info["alpha"])] = {"candidate": candidate, "alpha": info["alpha"],
                                                       "folder": sub, "export": info}  # fmt: skip
    want = {tower_name(c, a) for c in CANDIDATES for a in SHARES}
    assert set(found) == want, f"exports missing: {sorted(want - set(found))}"
    return found


def towers(args) -> None:
    import compare

    found = exports(Path(args.exports))
    for name, e in found.items():
        e["files"] = install(e["folder"], name)
        register(name)
    names = list(found)
    for dataset in TUNING:  # each dataset's videos decoded once for the eight, then their parts removed
        log(f"embed {dataset} with the eight towers")
        compare.extract(Namespace(**{**vars(args), "dataset": dataset, "models": ",".join(names), "limit": None}))
        for name in names:
            assert (CACHE / f"{compare.cache_name(dataset, name)}.npz").exists(), f"{dataset}, {name}: not embedded"
            shutil.rmtree(CACHE / f"compare_parts_{dataset}_{compare.short(name)}", ignore_errors=True)
    specs = [f"{SMALL}={SMALL}:"] + [f"{n}={n}:" for n in names]  # each alone, S/16 at 240 alone again beside
    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    todo = [s for s in specs if done.get(s.split("=")[0], {}).get("spec") != s]
    if todo:
        compare.tune(Namespace(**{**vars(args), "round": 17, "candidates": ",".join(todo)}))
    t = json.loads(TUNED.read_text())
    shares = {}
    for c in CANDIDATES:
        best = max((tower_name(c, a) for a in SHARES), key=lambda n: t[n]["mean"])  # the smaller share on a tie
        shares[c] = {"alpha": found[best]["alpha"], "tower": best, "tuning": {k: t[best][k] for k in KEYS}}
        log(f"{c}: share {found[best]['alpha']:g}, tuning mean {100 * t[best]['mean']:.2f}")
    record = {"original": {k: t[SMALL][k] for k in KEYS},
              "towers": {n: {"candidate": e["candidate"], "alpha": e["alpha"], "export": e["export"],
                             "files": e["files"], "tuning": {k: t[n][k] for k in KEYS}} for n, e in found.items()},
              "shares": shares}  # fmt: skip
    TOWERS.write_text(json.dumps(record, indent=1))
    SHARES_FILE.write_text(json.dumps(shares, indent=1))
    log(f"wrote {rel(TOWERS)} and {rel(SHARES_FILE)}: the GPU computer trains whenframe's model on these shares")


# ---------------------------------------------------------------- whenframe's model, on the GPU computer
def recipe(candidate: str, frames: str, without: str = "") -> tuple[list[str], dict]:
    """A run's flags for scripts/temporal.py train, the sixteenth round's kept recipe on the candidate's frames, and
    the configuration its log must show: the sixteenth round's own (RECIPE), but for the collections, the frames
    and, for a left-out run, its teacher."""
    import round13
    import round16

    extra = [c for c in COLLECTIONS + (("activitynet",) if candidate == "C" else ()) if c != without]
    teacher = round16.TEACHERS[without]
    flags = [*round13.COMMON, "--extra", ",".join(extra), "--leash", "30", "--width", "256", "--layers", "2",
             "--heads", "4", "--seed", "0", "--encoder", SMALL, "--frames-of", frames, "--distil", "10",
             "--fusion-teacher", teacher, "--fusion-weight", f"{round16.large_weight():g}",
             "--fusion-encoder", round16.TEACHER_B]  # fmt: skip
    if "charades" in extra:  # checked on Charades-STA's held-out videos only when it trains on Charades-STA
        flags.append("--check-charades")
    expected = json.loads(RECIPE.read_text())["config"]
    expected = {k: v for k, v in expected.items() if k not in ("name", "frames_of")}
    expected |= {"extra": ",".join(extra), "fusion_teacher": teacher, "check_charades": "charades" in extra}
    return flags, expected


def complete(dataset: str, frames: str) -> None:
    """A check's frames, embedded at every one of its instants (scripts/temporal.py reads them beside the measuring
    computer's files of the same videos)."""
    import compare
    import instants

    z, want = np.load(CACHE / f"{compare.cache_name(dataset, frames)}.npz"), instants.load(dataset)
    assert z["names"].tolist() == want["names"].tolist(), f"{dataset} by {frames}: not every video"
    assert np.array_equal(z["times"], want["times"]), f"{dataset} by {frames}: not the same frames"


def model(args) -> None:
    import round11
    import round16
    import temporal
    from gpu import cache_for

    shares = json.loads(SHARES_FILE.read_text())
    c, without = args.candidate, args.without or ""
    frames = tower_name(c, shares[c]["alpha"], without)
    name = run_name(c, without)
    collections = [k for k in ("didemo", *COLLECTIONS, "activitynet") if k in temporal.COLLECTIONS and k != "tempo"
                   and k != without and (k != "activitynet" or c == "C")]  # fmt: skip
    datasets = {"didemo": "didemo-all", "msrvtt": "msrvtt", "charades": "charades-train",
                "youcook2": "youcook2-train", "activitynet": "activitynet"}  # fmt: skip
    needed = [datasets[k] for k in collections] + [d for k, d in CHECKS.items() if k == "didemo" or k in collections]
    export = Path(args.exports) / (f"{c}-{shares[c]['alpha']:g}" + (f"-no-{without}" if without else ""))
    for d in needed:  # each dataset's frames by the tower as its export ships it, once
        if not (CACHE / f"{cache_for(d, frames)}.npz").exists():
            log(f"embed {d} with {export} as {frames}")
            subprocess.run([sys.executable, "-I", "scripts/gpu.py", "embed", "--dataset", d, "--frames", args.frames,
                            "--export", str(export), "--name", frames], cwd=ROOT, check=True)  # fmt: skip
    for k, d in CHECKS.items():
        if k == "didemo" or k in collections:
            complete(d, frames)
    path = OUT / f"{name}.npz"
    flags, expected = recipe(c, frames, without)
    if not path.exists():
        # the teacher's arrays over the run's collections, from the frames embedded here (siglip2-base and
        # pe-core-l14-224), written once for both candidates
        round11.FRAMES = {k: temporal.COLLECTIONS[k][0] for k in collections}
        tag = round16.teacher(without)
        log(f"train {name}: {' '.join(flags)}")
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-I", "scripts/temporal.py", "train", "--annotations", args.annotations, "--name", name,
               *flags]  # fmt: skip
        with open(OUT / "logs" / f"{name}.log", "w") as out:
            subprocess.run(cmd, cwd=ROOT, check=True, stdout=out, stderr=subprocess.STDOUT)
        log(f"trained {name} (the teacher's arrays {tag} kept for the other candidate)")
    got = json.loads(path.with_suffix(".json").read_text())["config"]
    differs = {k: (got.get(k), v) for k, v in expected.items() if got.get(k) != v}
    assert not differs, f"{path} was not trained by the recipe: {differs}"
    assert got["frames_of"] == frames, f"{path}: the frames of {got['frames_of']}"
    shipped = OUT / f"temporal-{name}.npz"  # as the package would ship it (alpha 1)
    subprocess.run([sys.executable, "-I", "scripts/temporal.py", "export", "--annotations", args.annotations,
                    "--encoder", SMALL, "--model", str(path), "--out", str(shipped)], cwd=ROOT, check=True)  # fmt: skip
    dest = Path(args.lab) / "models"
    dest.mkdir(parents=True, exist_ok=True)
    files = [path, path.with_suffix(".json"), shipped, OUT / "logs" / f"{name}.log"]
    for f in files:
        shutil.copyfile(f, dest / f.name)
    sums = dest / "SHA256SUMS"
    lines = {ln.split(maxsplit=1)[1]: ln for ln in sums.read_text().splitlines()} if sums.exists() else {}
    lines |= {f.name: f"{sha256(dest / f.name)}  {f.name}" for f in files}
    sums.write_text("".join(f"{ln}\n" for _, ln in sorted(lines.items())))
    lg = json.loads(path.with_suffix(".json").read_text())
    log(f"{name}: best check at step {lg['best_step']}; copied to {dest}: commit and push it")


# ---------------------------------------------------------------- stage 1's rule, on the measuring computer
def received(folder: Path) -> None:
    """The runs the GPU computer sent (LAB/models), checked against their SHA-256, into results/temporal."""
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha256(folder / name) == digest, f"{folder / name}: not the file the GPU computer sent"
        dest = OUT / "logs" / name if name.endswith(".log") else OUT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists() or sha256(dest) != digest:
            shutil.copyfile(folder / name, dest)


def stage1(args) -> None:
    import compare

    shares = json.loads(SHARES_FILE.read_text())
    received(Path(args.models))
    specs = [f"A={SMALL}:whenframe/data/temporal-{SMALL}.npz@1"]  # the small model as the package ships it
    for c in CANDIDATES:
        register(shares[c]["tower"])
        run = OUT / f"{run_name(c)}.npz"
        assert json.loads(run.with_suffix(".json").read_text())["config"]["frames_of"] == shares[c]["tower"], run
        specs.append(f"{c}={shares[c]['tower']}:{rel(run)}@1")
    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    todo = [s for s in specs if done.get(s.split("=")[0], {}).get("spec") != s]
    if todo:
        compare.tune(Namespace(**{**vars(args), "round": 17, "candidates": ",".join(todo)}))
    t = json.loads(TUNED.read_text())
    best = max(CANDIDATES, key=lambda c: t[c]["mean"])  # B on a tie
    kept = best if t[best]["mean"] >= t["A"]["mean"] + RULE - 1e-12 else None
    runs = {}
    for c in CANDIDATES:
        lg = json.loads((OUT / f"{run_name(c)}.json").read_text())
        runs[c] = {"tower": shares[c]["tower"], "alpha": shares[c]["alpha"], "run": rel(OUT / f"{run_name(c)}.npz"),
                   "best_step": lg["best_step"], "seconds": lg["seconds"], "tuning": {k: t[c][k] for k in KEYS},
                   "speech": t[c]["speech"], "sound_weight": t[c]["sound_weight"]}  # fmt: skip
    record = {"A": {k: t["A"][k] for k in KEYS}, "candidates": runs, "rule": RULE, "best": best, "kept": kept}
    STAGE1.write_text(json.dumps(record, indent=1))
    for c in ("A", *CANDIDATES):
        log(f"{c}: tuning sets' mean {100 * t[c]['mean']:.2f}")
    log(f"kept: {kept}" if kept else f"neither B nor C is {100 * RULE:.1f} points above A: the round ends here")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["towers", "model", "stage1"])
    ap.add_argument("--models", help="stage1: the runs' folder (qthullie/whenframe-lab's models/)")
    ap.add_argument("--candidate", choices=CANDIDATES, help="model: the candidate whose frames it learns from")
    ap.add_argument("--without", choices=["charades", "youcook2"], help="model: a left-out run (stage 2)")
    ap.add_argument("--lab", help="model: the clone of qthullie/whenframe-lab, where the run is copied")
    ap.add_argument("--frames", help="model: where scripts/gpu.py frames put the frames")
    ap.add_argument("--exports", default="exports", help="towers: qthullie/whenframe-lab's exports/; model: "
                    "scripts/gpu.py export's folders (B-0.5, ...)")  # fmt: skip
    ap.add_argument("--annotations", default=str(CACHE / "didemo_train.json"), help="DiDeMo's didemo_train.json")
    ap.add_argument("--youcook2-annotations", help="YouCook2's validation parquet")
    ap.add_argument("--unav-annotations", help="UnAV-100's unav100_all.json")
    ap.add_argument("--clap-dir", help="CLAP's folder")
    ap.add_argument("--model-dir", help="SigLIP 2 base's folder")
    ap.add_argument("--videos", help="towers: the folder of DiDeMo's tuning videos")
    ap.add_argument("--work", help="towers: where each video is written while it is decoded")
    args = ap.parse_args()
    {"towers": towers, "model": model, "stage1": stage1}[args.stage](args)


if __name__ == "__main__":
    main()
