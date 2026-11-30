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

Stage 2, whenframe's model on the kept candidate's frames, taught by the fourteenth round's large model:

    python scripts/compare.py extract --dataset D --models KEPT   # D: the four collections, didemo-test, charades
    ROUND11_TEACHER_DIR=/dev/shm/... python scripts/round16.py stage2 ARGS   # results/round16_stage2.json

The test, once, after stage 2 is recorded in docs/PROTOCOL.md:

    python scripts/round16.py test ARGS --media DEMO_MEDIA --web WEB_FOLDER --ort ORT_DIST   # results/round16_test.json

ARGS are scripts/compare.py's (--annotations, --youcook2-annotations, --unav-annotations, --clap-dir, ...).

`bank` and `tune` choose each candidate's settings as the thirteenth and fifteenth rounds chose theirs
(scripts/round13.py bank, scripts/compare.py tune --round 16; results/round16_bank.json, results/round16_tuned.json).
`cost` measures each candidate's indexing cost and the current model's, each in a process of its own, one after the
other on an idle machine (scripts/compare.py cost --round 16, results/round16_cost.json). `stage1` applies the rule:
of the candidates whose files weigh at most 150 MB and that index at most at half the current model's cost, the one
with the highest tuning mean goes to stage 2. Reported beside: the fifteenth round's S/16 at 256 pixels as measured
then.

`stage2` reads the collections' descriptions as the kept candidate's text tower embeds them: S/16's text tower is the
same file at every size, so the thirteenth round's embeddings by S/16 at 224 serve, linked under the kept candidate's
name (results/cache/NAME_text_pe-core-s16-240.npy). The teacher is the fourteenth round's large model
(results/round14_stage2.json): every training frame through v3 and through v6 (PE core L/14's frames), each one's
query-bank offset at the beta the tool gives its encoder, fused at the weight that round's stage 2 chose, as
scripts/round11.py prepared the current model for the thirteenth round (kept where ROUND11_TEACHER_DIR says). Four
runs of v4's recipe on the candidate's frames (scripts/round13.py's flags), two at a time: without a teacher, and
taught at weights 1, 3 and 10. They are measured on the tuning sets (scripts/compare.py tune --round 16); the highest
mean is kept (the protocol's order on a tie), exported (alpha 1) as the package would ship it and measured again as
exported; its two left-out runs are trained with its recipe, taught, if it is, by v3's and v6's runs without the same
collection, fused at the same weight. A stopped stage resumes: a run whose weights exist is not trained again (its
logged recipe is checked), a candidate measured with the same spec is not measured again; a teacher's arrays are
written only while a run it teaches is to be trained, and removed once those runs are.

`test` measures, once, the small model, its encoder alone and the current model with its text towers in 8 bits (the
twelfth round's test: the same numbers again) on the four tests, and the protocol's criteria 56 to 60 as
scripts/round13.py test measured criteria 43 to 47: the files a new small library downloads and the package's share
of them; the mean; DiDeMo's right video among the first five; the indexing cost, its encoder's as stage 1 measured it
and its model's over DiDeMo's test frames, against the current model's both; and the peak memory of a search of the
demo's library, indexed with the small model as the package would ship it (`as-shipped`: its query bank and weights
read from results/cache/round16_package), each search a process of its own. Reported beside: the thirteenth round's
small model on the same tests (its numbers as tested then), the text tower's time per description in a browser
(scripts/web_text.mjs, on the web tower scripts/small.py web built), and each left-out run on the test it left out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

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
STAGE2 = ROOT / "results" / "round16_stage2.json"
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results" / "temporal"
# the teacher: the fourteenth round's large model, v3 (SigLIP 2 B/16's frames) and v6 (PE core L/14's) fused at the
# weight its stage 2 chose; for a run without a collection, v3's and v6's runs without it (scripts/round11.py's tags)
LARGE = ROOT / "results" / "round14_stage2.json"
TEACHER_B = "pe-core-l14-224"
TEACHERS = {"": "large", "charades": "large-no-charades", "youcook2": "large-no-youcook2"}
FUSIONS = {"large": (OUT / "temporal-siglip2-base-v3.npz", OUT / f"temporal-{TEACHER_B}-v6.npz"),
           **{f"large-no-{c}": (OUT / f"v3-no-{c}.npz", OUT / f"v6-no-{c}.npz")
              for c in ("charades", "youcook2")}}  # fmt: skip
RUNS = {"small16-noteacher": 0.0, "small16-d1": 1.0, "small16-d3": 3.0, "small16-d10": 10.0}  # the protocol's order
LEFT_OUT = {"charades": "small16-no-charades", "youcook2": "small16-no-youcook2"}  # the collection each leaves out
KEYS = ("didemo", "charades", "youcook2", "unav", "mean")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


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


# ---------------------------------------------------------------- stage 2, on the kept candidate's frames
def kept_model() -> str:
    """Stage 1's candidate, its bank settings as whenframe.encoder.MODELS carries them (the files scripts/temporal.py
    and the tool read), which must be those chosen for it."""
    from whenframe.encoder import MODELS

    model = json.loads(STAGE1.read_text())["kept"]
    assert model, "no candidate was kept at stage 1: the round ended there"
    b, spec = chosen_bank()[model], MODELS[model]
    chosen = (b["bank"]["beta"], b["bank"]["lam"], b["spans"]["lam"])
    assert (spec.bank_beta, spec.bank_lambda, spec.spans_lambda) == chosen, (
        f"whenframe/encoder.py's {model} must carry the settings {rel(BANK)} chose: {chosen}"
    )
    return model


def large_weight() -> float:
    """PE's weight in the fourteenth round's large model, as its stage 2 chose it."""
    return float(json.loads(LARGE.read_text())["weight"])


def teacher(without: str = "") -> str:
    """The large model's arrays for the runs without this collection ("": the runs with all of them), as
    scripts/round11.py teacher writes the current model's; a teacher written before is kept."""
    import round11

    tag = TEACHERS[without]
    missing = [rel(p) for p in FUSIONS[tag] if not p.exists()]
    assert not missing, f"the fourteenth round's stage 2 first: {missing}"
    round11.FUSIONS[tag], round11.WITHOUT[tag], round11.ENCODERS_B[tag] = FUSIONS[tag], without, TEACHER_B
    round11.teacher(tag)
    return tag


def drop_teacher(tag: str) -> None:
    """A teacher's arrays removed once the runs it teaches are trained: they are written again if a run needs them."""
    import round11

    for name in round11.FRAMES.values():
        for x in ("a", "b", "off"):
            link = CACHE / f"{name}_teacher_{tag}_{x}.npy"
            (round11.TEACHER_DIR / link.name).unlink(missing_ok=True)
            link.unlink(missing_ok=True)


def train(args, name: str, model: str, distil: float, without: str = "") -> Path:
    """A run of v4's recipe on the candidate's frames (scripts/round13.py train), taught by the large model."""
    import round13

    round13.TEACHERS, round13.WEIGHT, round13.FUSION_ENCODER = TEACHERS, large_weight(), TEACHER_B
    return round13.train(args, name, model, distil, without)


def trained(names) -> bool:
    return all((OUT / f"{n}.npz").exists() for n in names)


def measured(args, specs: list[str]) -> dict:
    """The runs on the four tuning sets, each measured once for the same spec (scripts/compare.py tune --round 16)."""
    import compare
    import round13

    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    todo = [s for s in specs if done.get(s.split("=")[0], {}).get("spec") != s]
    if todo:
        round13.log(f"tune {', '.join(s.split('=')[0] for s in todo)}")
        with_banks()
        compare.tune(Namespace(**{**vars(args), "round": 16, "candidates": ",".join(todo)}))
    return json.loads(TUNED.read_text())


def stage2(args) -> None:
    import round11
    import round13

    model = kept_model()
    needed = [f"{n}_text_{model}.npy" for n in round13.SETS]
    needed += [name.replace("_openvino", f"_{model}_openvino.npz") for name in round11.FRAMES.values()]
    missing = [f for f in needed if not (CACHE / f).exists()]
    assert not missing, f"embed these first (scripts/compare.py extract; the descriptions linked): {missing}"
    taught = [n for n in RUNS if RUNS[n]]
    tag = None if trained(taught) else teacher()  # before the runs, which read it together
    with ThreadPoolExecutor(args.parallel) as pool:
        weights = dict(zip(RUNS, pool.map(lambda n: train(args, n, model, RUNS[n]), RUNS), strict=True))
    if tag:
        drop_teacher(tag)
    t = measured(args, [round13.spec(n, model, w) for n, w in weights.items()])
    kept = max(RUNS, key=lambda n: t[n]["mean"])  # the highest tuning mean, in the protocol's order on a tie
    small = OUT / f"temporal-{model}-small.npz"  # the kept run, as the package would ship it (alpha 1)
    before = small.read_bytes() if small.exists() else None
    subprocess.run([sys.executable, "-I", "scripts/temporal.py", "export", "--annotations", args.annotations,
                    "--encoder", model, "--model", str(weights[kept]), "--out", str(small)], cwd=ROOT,
                   check=True)  # fmt: skip
    if before is not None and before != small.read_bytes():  # other weights: measured again
        t = json.loads(TUNED.read_text())
        TUNED.write_text(json.dumps({k: v for k, v in t.items() if k != "small"}, indent=1))
    left = {n: c for c, n in LEFT_OUT.items()}
    tags = [teacher(c) for c in left.values()] if RUNS[kept] and not trained(left) else []
    with ThreadPoolExecutor(args.parallel) as pool:
        lw = dict(zip(left, pool.map(lambda n: train(args, n, model, RUNS[kept], left[n]), left), strict=True))
    for tag in tags:
        drop_teacher(tag)
    t = measured(args, [round13.spec("small", model, small), *(round13.spec(n, model, w) for n, w in lw.items())])
    record = {"encoder": model, "teacher": {"from": rel(LARGE), "weight": large_weight(), "encoders":
                                            ["siglip2-base", TEACHER_B], "fusions": {k: [rel(p) for p in v]
                                                                                    for k, v in FUSIONS.items()}},
              "kept": kept, "small": rel(small), "small_tuning": {k: t["small"][k] for k in KEYS},
              "runs": {n: round13.summary(n, w, t) for n, w in {**weights, **lw}.items()}}  # fmt: skip
    STAGE2.write_text(json.dumps(record, indent=1))
    for n, r in record["runs"].items():
        round13.log(f"{n}: best check at step {r['best_step']}; tuning sets' mean {100 * r['tuning']['mean']:.2f}")
    round13.log(f"kept {kept}, exported as {small.name}: record stage 2 in docs/PROTOCOL.md, then run the test once")


# ---------------------------------------------------------------- the test, once
TEST = ROOT / "results" / "round16_test.json"
PARTIAL = TEST.with_name("round16_test.partial.json")  # the four tests' numbers, kept if a later step stops
MIN_MEAN = 0.3715  # criterion 57, as written: 85 % of the twelfth round's 43.70
EVENTFORMER = 0.254  # criterion 58: the best published system's right video among its first five (DiDeMo's test)
MAX_SEARCH_GB = 0.5  # criterion 60
PACKAGE = CACHE / "round16_package"  # the small model's query bank and weights as the package would ship them
SMALL_LIBRARY = CACHE / "site-library-small16"  # the demo's library, indexed with the small model
THIRTEENTH = ROOT / "results" / "round13_test.json"  # its small model's numbers as tested then (reported beside)


def package(args, model: str, tuned: dict) -> dict:
    """As scripts/round13.py package, for this round's small model: its query bank and its weights with the speech
    and sound settings chosen for it on the tuning sets (results/cache/round16_package)."""
    import round13

    round13.PACKAGE, round13.STAGE2, round13.TUNED = PACKAGE, STAGE2, TUNED
    return round13.package(args, model, tuned)


def small_library(args, model: str) -> None:
    """The demo's library indexed with the small model, as `whenframe index` indexes a new library (its settings
    the defaults, its frames through the small model); an interrupted build resumes."""
    from dataclasses import asdict

    from whenframe.library import Settings

    SMALL_LIBRARY.mkdir(parents=True, exist_ok=True)
    cfg = SMALL_LIBRARY / "config.json"
    settings = asdict(Settings(model=model, temporal=f"temporal-{model}"))
    if not cfg.exists():
        cfg.write_text(json.dumps(settings, indent=1))
    assert json.loads(cfg.read_text()) == settings, f"{SMALL_LIBRARY} was built otherwise"
    subprocess.run([sys.executable, "-I", "scripts/round16.py", "as-shipped", str(PACKAGE), "--library",
                    str(SMALL_LIBRARY), "index", args.media], cwd=ROOT, check=True)  # fmt: skip


def test(args) -> None:
    import compare
    import round12
    import round13
    from compare import Benchmarks, Words, adapter_cost, candidate, paired

    from whenframe.encoder import MODELS, cache_dir

    assert not TEST.exists(), f"{rel(TEST)} exists: the test is run once"
    model = kept_model()
    with_banks()
    tuned = json.loads(TUNED.read_text())
    missing = [n for n in ("small", model, *LEFT_OUT.values()) if n not in tuned]
    assert not missing, f"not measured on the tuning sets: {missing}"
    for need in (args.media, args.web, args.ort):
        assert need and Path(need).exists(), "the test needs --media, --web and --ort"
    # what the measures need, before any number: the package's files, the demo's library indexed with them
    shipped = package(args, model, tuned)
    small_library(args, model)
    b = Benchmarks(args)

    if PARTIAL.exists():  # the four tests' numbers, measured once already
        res = json.loads(PARTIAL.read_text())
    else:
        items = {}
        # the reference: the current model, its text towers in 8 bits, as the twelfth round tested it
        round12.register_eight()
        compare.WORDS = Words("text8", towers=dict(round12.EIGHT))
        current, speech, sound = round12.fusion()
        items["current"] = round13.four(b, current, speech, sound)
        compare.WORDS = Words()
        for name in ("small", model):
            items[name] = round13.four(b, candidate(tuned[name]["spec"]), *round13.chosen_for(tuned[name]))
        res = {n: {k: {"value": v["value"], "full": v["full"]} for k, v in s.items()} for n, s in items.items()}
        for n in items:
            res[n]["mean"] = float(np.mean([res[n][k]["value"] for k in round13.BENCHES]))
            round13.log(f"{n}: " + ", ".join(f"{k} {100 * res[n][k]['value']:.1f}" for k in round13.BENCHES)
                        + f"; mean {100 * res[n]['mean']:.2f}")  # fmt: skip
        res["pairs"] = {"small vs current": paired(items["small"], items["current"]),
                        f"small vs {model}": paired(items["small"], items[model])}  # fmt: skip
        twelfth = json.loads(round12.TEST2.read_text())["runs"]["8bit"]
        res["twelfth_round_unchanged"] = all(res["current"][k]["value"] == twelfth[k] for k in round13.BENCHES)
        res["left_out"] = {}
        for bench, n in LEFT_OUT.items():  # each left-out run on the test it left out
            c, (speech, sound) = candidate(tuned[n]["spec"]), round13.chosen_for(tuned[n])
            s = b.charades_score(c) if bench == "charades" else b.youcook2_score(c, "test", speech)
            res["left_out"][n] = {"test": bench, "value": s["value"], "small": res["small"][bench]["value"]}
        PARTIAL.write_text(json.dumps(res, indent=1))

    # 56: the files a new small library downloads (the encoder's, as whenframe's cache holds them), and the package's
    spec = MODELS[model]
    folder = cache_dir() / "models" / spec.repo.replace("/", "--")
    names = [spec.tokenizer_file]
    for f in (spec.vision_file, spec.text_file):
        names += [f, f.removesuffix(".xml") + ".bin"]
    files = {n: (folder / n).stat().st_size for n in names} | {f"whenframe/data/{n}": s for n, s in shipped.items()}
    web = Path(args.web)
    web_files = {n: (web / n).stat().st_size for n in ("onnx/text_model_web.onnx", "merges.txt")}
    # 59: indexing, the encoder's cost as stage 1 measured it (decoding included) and its model's over DiDeMo's test
    # frames, against the current model's two encoders and v3's and v4's
    costs = json.loads(COST.read_text())
    current = round12.fusion()[0]
    adapters = {"small": adapter_cost(b, candidate(tuned["small"]["spec"])), "v3": adapter_cost(b, current),
                "v4": adapter_cost(b, current.fuse[0])}  # fmt: skip
    small_cost = costs[model]["cpu_min_per_hour"] + adapters["small"]["cpu_min_per_hour"]
    current_cost = costs[CURRENT]["cpu_min_per_hour"] + sum(adapters[k]["cpu_min_per_hour"] for k in ("v3", "v4"))
    # 60: each search a process of its own; the current model's on the demo's library as the site was built
    shipped_search = [sys.executable, "-I", "scripts/round16.py", "as-shipped", str(PACKAGE), "--library",
                      str(SMALL_LIBRARY), "search"]  # fmt: skip
    small_peaks = [round13.peak_gb([*shipped_search, q]) for q in round13.QUERIES]
    site_search = [sys.executable, "-I", "-m", "whenframe", "--library", str(CACHE / "site-library"), "search"]
    current_peaks = [round13.peak_gb([*site_search, q]) for q in round13.QUERIES]
    # beside: the web tower in a browser, one description at a time, and the thirteenth round's small model
    subprocess.run(["node", "scripts/web_text.mjs", str(web), args.ort], cwd=ROOT, check=True)
    browser = json.loads((web / "web_browser.json").read_text())
    then = json.loads(THIRTEENTH.read_text())["small"]
    small = res["small"]
    res |= {
        "encoder": model,
        "files": {"bytes": files, "mb": sum(files.values()) / 1e6, "web": web_files,
                  "web_mb": sum(web_files.values()) / 1e6},
        "cost": {"small": small_cost, "current": current_cost, "encoders": {model: costs[model],
                 CURRENT: costs[CURRENT]}, "adapters": adapters, "share": small_cost / current_cost},
        "memory": {"small_gb": small_peaks, "current_gb": current_peaks, "queries": list(round13.QUERIES)},
        "browser": {k: browser[k] for k in ("median_ms", "max_ms", "load_ms", "threads", "passed", "texts")},
        "share_of_current": small["mean"] / res["current"]["mean"],
        "thirteenth": {**{k: then[k]["value"] for k in round13.BENCHES}, "mean": then["mean"]},
    }  # fmt: skip
    res["criteria"] = {
        "56": res["files"]["mb"] <= MAX_MB,
        "57": small["mean"] >= MIN_MEAN,
        "58": small["didemo"]["full"]["video"]["R@5"] > EVENTFORMER,
        "59": small_cost <= MAX_COST_SHARE * current_cost,
        "60": max(small_peaks) <= MAX_SEARCH_GB,
    }
    TEST.write_text(json.dumps(res, indent=1))
    PARTIAL.unlink()
    r5 = small["didemo"]["full"]["video"]["R@5"]
    round13.log(f"files {res['files']['mb']:.1f} MB; mean {100 * small['mean']:.2f} (current "
                f"{100 * res['current']['mean']:.2f}, the twelfth round's again: {res['twelfth_round_unchanged']}); "
                f"DiDeMo's video among the first five {100 * r5:.1f} %")  # fmt: skip
    round13.log(f"cost {small_cost:.2f} against {current_cost:.2f} CPU min per hour; search peak "
                f"{max(small_peaks):.2f} GB (current {max(current_peaks):.2f}); browser {browser['median_ms']:.0f} "
                f"ms a description")  # fmt: skip
    round13.log(f"criteria {res['criteria']}: wrote {rel(TEST)}")


# ---------------------------------------------------------------- the probability shown, after the test
DISPLAY = ROOT / "results" / "round16_display.json"
TOP = 50  # the frames of a description a search shows the probability of: each model's first fifty


def display(args) -> None:
    """The probability a search shows with each result (whenframe.encoder.Encoder.probability: the first model's
    sigmoid of its cosine). The small model's frames go through whenframe's model before any cosine, so PE core's
    logit scale, with the bias at even odds for a cosine of 0.2, put nearly every result of a search of the demo's
    library at 100 %. Its scale and bias are set here, after the test, on DiDeMo's tuning descriptions: the logits of
    each description's first fifty frames get the mean and the spread of the standard model's, SigLIP 2 B/16 through
    v3, as a search shows them. A search's ranking does not use them, so the test's numbers stay as they are; a
    result shown at under 0.5 % is left out of a search's list, as with the standard model."""
    from compare import Benchmarks, candidate

    from whenframe.encoder import MODELS

    b = Benchmarks(args)
    small = candidate(json.loads(TUNED.read_text())["small"]["spec"])
    v3 = candidate("v3=whenframe/data/temporal-siglip2-base.npz@1")  # the standard model's first model, as shipped
    tops = {}
    for name, c in (("siglip2-base", v3), ("small", small)):
        f, _, text = b.didemo(c, "train")
        cos = np.asarray(text, np.float32) @ np.asarray(f.emb, np.float32).T
        tops[name] = np.sort(cos, axis=1)[:, -TOP:]
        tops[f"{name}_frames"] = len(f.times)
    spec, before = MODELS["siglip2-base"], MODELS["pe-core-s16-240"]
    shown = spec.logit_scale * tops["siglip2-base"] + spec.logit_bias  # SigLIP 2's logits, as a search shows them
    scale = float(shown.std() / tops["small"].std())
    bias = float(shown.mean() - scale * tops["small"].mean())
    record = {
        "descriptions": int(len(shown)), "top": TOP, "frames": tops["siglip2-base_frames"],
        "siglip2-base": {"logit_mean": float(shown.mean()), "logit_sd": float(shown.std()),
                         "scale": spec.logit_scale, "bias": spec.logit_bias},
        "small": {"cosine_mean": float(tops["small"].mean()), "cosine_sd": float(tops["small"].std()),
                  "before": {"scale": before.logit_scale, "bias": before.logit_bias},
                  "scale": round(scale, 4), "bias": round(bias, 4)},
    }  # fmt: skip
    DISPLAY.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bank", "tune", "cost", "stage1", "stage2", "test", "display"])
    ap.add_argument("--parallel", type=int, default=2, help="stage2: runs trained at once")
    ap.add_argument("--annotations", help="DiDeMo's didemo_train.json")
    ap.add_argument("--test-annotations")
    ap.add_argument("--charades-annotations")
    ap.add_argument("--youcook2-annotations")
    ap.add_argument("--unav-annotations")
    ap.add_argument("--clap-dir")
    ap.add_argument("--model-dir")
    ap.add_argument("--videos", help="cost: the folder of DiDeMo's test videos")
    ap.add_argument("--media", help="test: the folder of the demo's videos and photos (site/library.json's)")
    ap.add_argument("--web", help="test: the folder of the web tower (scripts/small.py web)")
    ap.add_argument("--ort", help="test: onnxruntime-web's dist folder (scripts/web_text.mjs)")
    args = ap.parse_args()
    stages = {"bank": bank, "tune": tune, "cost": cost, "stage1": stage1, "stage2": stage2, "test": test,
              "display": display}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    if sys.argv[1:2] == ["as-shipped"]:  # python scripts/round16.py as-shipped PACKAGE WHENFRAME_ARGS...
        import round13

        round13.STAGE1 = STAGE1  # the small model is this round's
        sys.exit(round13.as_shipped(Path(sys.argv[2]), sys.argv[3:]))
    main()
