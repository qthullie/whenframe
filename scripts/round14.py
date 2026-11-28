"""The fourteenth round (docs/PROTOCOL.md): a large model, at most three times the cost.

Part A, stage 1, on the tuning sets (PE core L/14 exported first: scripts/small.py export, check, compress
--text-only, one and install, for pe-core-l14-224):

    python scripts/compare.py extract --dataset D --models pe-core-l14-224   # D: didemo-train, charades-tuning,
                                                                             #    youcook2, unav
    python scripts/round14.py bank ARGS     # its query bank and spans' strength
    python scripts/round14.py tune ARGS     # PE core L/14 alone, and PE core B/16 alone with its text tower in 8 bits
    python scripts/round14.py cost --videos DIDEMO_TEST_VIDEOS   # SigLIP 2 B/16 and PE core L/14 together, then
                                                                 # the current model, one after the other
    python scripts/round14.py stage1 ARGS   # its files and text time beside, and the rule: results/round14_stage1.json

ARGS are scripts/compare.py's (--annotations, --youcook2-annotations, --unav-annotations, --clap-dir, ...).

`bank` embeds DiDeMo's query bank with PE core L/14's text tower and chooses, as the thirteenth round chose its
candidates' (scripts/round13.py bank): the bank's beta and strength on DiDeMo's tuning videos over the fourth round's
grid, then the bank's strength for adaptive spans on YouCook2's tuning steps (results/round14_bank.json). `tune`
measures PE core L/14 with those settings, and PE core B/16 alone with its text tower in 8 bits as the twelfth round
measured it (its descriptions and query bank embedded by that tower), each with its speech and sound weights chosen
there (scripts/compare.py tune --round 14, results/round14_tuned.json). `cost` measures the indexing cost of SigLIP 2
B/16 and PE core L/14 together, each frame decoded once and embedded by both, then the current model's, each in a
process of its own on an idle machine, as the eleventh round measured them (results/round14_cost.json). `stage1`
applies the rule: stage 2 only if PE core L/14 alone has a higher tuning mean than PE core B/16 alone, and the two
encoders together cost at most three times the current model.

Part A, stage 2, if stage 1's rule holds (PE core L/14's bank settings set in whenframe/encoder.py first):

    python scripts/compare.py extract --dataset D --models pe-core-l14-224   # D: didemo-test, charades, and the
                                                                             #    collections didemo-all, msrvtt,
                                                                             #    charades-train, youcook2-train
    python scripts/round14.py texts ARGS    # the collections' descriptions, embedded by its text tower
    python scripts/round14.py stage2 ARGS   # v6, its left-out runs and the large model: results/round14_stage2.json

`stage2` trains v6, v4's recipe unchanged on PE core L/14's frames (scripts/round13.py's flags without a teacher, as
scripts/round9.py trained v4), and its two left-out runs (without Charades-STA's videos, without YouCook2's), two at
a time; it exports v6 as the package would ship it (alpha 1) and measures the three on the four tuning sets. The
large model is v3 and v6 fused as the tenth round fused v3 and v4 (scripts/screen.py), SigLIP 2 B/16's text tower in
8 bits as the tool runs it: PE's weight is the one of the tenth round's grid (0.5, 0.75, 1, 1.5, 2) with the highest
tuning mean (the grid's first on a tie), its speech and sound weights chosen with it. Its left-out runs, v3's and
v6's runs without the same collection fused at that weight, are measured there too. A stopped stage resumes: a run
whose weights exist is not trained again (its logged recipe is checked), a candidate measured with the same spec is
not measured again.

Part B, on the tuning sets, over the current model's frames (its text towers in 8 bits, as the tool runs it):

    python scripts/round14.py hear-texts ARGS   # the descriptions EmbeddingGemma 2 embeds
    EG2_PYTHON -I scripts/hear.py audio --set unav ...; audio --set youcook2 ...; texts ...   # its embeddings
    python scripts/round14.py hear-tune ARGS    # the rule for each set: results/round14_heard.json

`hear-tune` measures UnAV-100's tuning videos with CLAP's scores and with EmbeddingGemma 2's in their place, each
with its weight chosen over the fourth round's grid, and YouCook2's tuning steps with the transcript's full-text
scores (the third round's grid) and with EmbeddingGemma 2's in their place (the third round's speech weights). A
frame takes the best cosine of the windows around its middle, standardised over the library's frames as CLAP's are
(whenframe.sounds). EmbeddingGemma 2 is kept for a set only if that set's tuning metric is higher with it
(`higher` in results/round14_heard.json) and the large model, with what it then hears, stays within criterion
48's limit, its OpenVINO export's cost measured before the test (docs/PROTOCOL.md, the cost condition).

Part B's choices for the large model, after stage 2 and once DiDeMo's and Charades-STA's test frames are embedded
(whenframe's model is timed over DiDeMo's, as the thirteenth round timed it):

    python scripts/round14.py hear-choose ARGS   # results/round14_partb.json

`hear-choose` applies the rule's cost condition. Where EmbeddingGemma 2 was higher, the large model's weight for its
scores is chosen on that set's tuning videos over the same grid. The large model's indexing (its two image towers as
stage 1 measured them, decoding included, v3 and v6, and what it hears) must stay within three times the current
model's (its two image towers, v3 and v4, CLAP and the transcription). What is heard costs what
results/round14_hearing.json measured, one after the other, if EmbeddingGemma 2 was higher for either set; otherwise
what the earlier rounds measured for CLAP (results/unav_test.json) and the transcription (results/youcook2_test.json).

The test, once, after stage 2 and part B's choices are recorded in docs/PROTOCOL.md:

    python scripts/round14.py test ARGS   # results/round14_test.json: criteria 48 to 50

It measures the large model with what part B kept and the current model (the twelfth round's test again), and beside
them PE core L/14 alone, the large model without part B's choices, and each left-out run on the test it left out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

CANDIDATE = "pe-core-l14-224"
REFERENCE = "pe-core-b16"  # PE core B/16 alone, its text tower in 8 bits (the twelfth round's)
LARGE = f"siglip2-base+{CANDIDATE}"  # both encoders, each frame decoded once
CURRENT = "siglip2-base+pe-core-b16"
MAX_COST = 3.0  # the rule's limit, times the current model's cost
BANK = ROOT / "results" / "round14_bank.json"
TUNED = ROOT / "results" / "round14_tuned.json"
COST = ROOT / "results" / "round14_cost.json"
STAGE1 = ROOT / "results" / "round14_stage1.json"
CACHE = ROOT / "results" / "cache"
TEXTS = CACHE / "round14_eg2_texts.json"  # what scripts/hear.py texts embeds
HEARD = ROOT / "results" / "round14_heard.json"


def chosen_bank() -> dict:
    return json.loads(BANK.read_text()) if BANK.exists() else {}


def with_banks() -> None:
    """PE core L/14's spec with the bank settings chosen for it (results/round14_bank.json)."""
    from whenframe import encoder

    for model, b in chosen_bank().items():
        encoder.MODELS[model] = replace(encoder.MODELS[model], bank_beta=b["bank"]["beta"],
                                        bank_lambda=b["bank"]["lam"], spans_lambda=b["spans"]["lam"])  # fmt: skip


def bank(args) -> None:
    """As scripts/round13.py's bank, for PE core L/14."""
    import round13

    round13.BANK, round13.CANDIDATES = BANK, (CANDIDATE,)
    round13.bank(args)


def tune(args) -> None:
    """PE core L/14 and PE core B/16, each alone, measured once (a stopped stage resumes)."""
    import compare
    import round12
    from compare import Words

    with_banks()
    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    args.round = 14
    spec = f"{CANDIDATE}={CANDIDATE}:"
    if done.get(CANDIDATE, {}).get("spec") != spec:
        args.candidates = spec
        compare.tune(args)
    spec = f"{REFERENCE}={REFERENCE}:"
    if done.get(REFERENCE, {}).get("spec") != spec:  # its descriptions and bank embedded by its 8-bit text tower
        round12.register_eight()
        compare.WORDS = Words("text8", towers={REFERENCE: round12.EIGHT[REFERENCE]})
        args.candidates = spec
        compare.tune(args)
        compare.WORDS = Words()


def cost(args) -> None:
    """Both encoders together, then the current model, each in a process of its own (scripts/compare.py cost
    --round 14); a model measured before is not measured again."""
    for model in (LARGE, CURRENT):
        if model in (json.loads(COST.read_text()) if COST.exists() else {}):
            continue
        subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "compare.py"), "cost", "--round", "14",
                        "--videos", args.videos, "--models", model], check=True)  # fmt: skip


def text_time(model: str, texts: list[str]) -> float:
    """The text tower's median time to embed one description, one at a time, after a first one (compiled)."""
    from whenframe.encoder import Encoder

    enc = Encoder(model, backend="openvino")
    enc.encode_texts(["a warm-up"])
    times = []
    for t in texts:
        t0 = time.perf_counter()
        enc.encode_texts([t])
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def files_mb(model: str) -> float:
    from whenframe.encoder import MODELS, cache_dir

    folder = cache_dir() / "models" / MODELS[model].repo.replace("/", "--")
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 1e6


def stage1(args) -> None:
    import didemo

    tuned, costs = json.loads(TUNED.read_text()), json.loads(COST.read_text())
    _, queries, _ = didemo.load("train", args.annotations)
    texts = [q["text"] for q in queries[:200]]
    ratio = costs[LARGE]["cpu_min_per_hour"] / costs[CURRENT]["cpu_min_per_hour"]
    better = tuned[CANDIDATE]["mean"] > tuned[REFERENCE]["mean"]
    out = {
        "means": {m: tuned[m]["mean"] for m in (CANDIDATE, REFERENCE)},
        "cost": {"large": costs[LARGE]["cpu_min_per_hour"], "current": costs[CURRENT]["cpu_min_per_hour"],
                 "ratio": ratio, "limit": MAX_COST},
        "beside": {"files_mb": files_mb(CANDIDATE), "text_ms": 1000 * text_time(CANDIDATE, texts)},
        "higher_mean": better, "within_cost": ratio <= MAX_COST, "stage2": better and ratio <= MAX_COST,
    }  # fmt: skip
    STAGE1.write_text(json.dumps(out, indent=1))
    print(f"tuning means: PE core L/14 {100 * tuned[CANDIDATE]['mean']:.2f}, PE core B/16 "
          f"{100 * tuned[REFERENCE]['mean']:.2f}; both encoders {costs[LARGE]['cpu_min_per_hour']:.2f} CPU min per "
          f"hour against {costs[CURRENT]['cpu_min_per_hour']:.2f} ({ratio:.2f} times, at most {MAX_COST:g}); "
          f"{out['beside']['files_mb']:.0f} MB, text {out['beside']['text_ms']:.1f} ms")  # fmt: skip
    print("stage 2" if out["stage2"] else "the rule is not met: part A ends here")


# ---------------------------------------------------------------- part A, stage 2: v6, and the large model
OUT = ROOT / "results" / "temporal"
STAGE2 = ROOT / "results" / "round14_stage2.json"
SETS = ("didemo_all", "tempo", "msrvtt", "charades_train", "youcook2_train")  # the collections' descriptions
FRAMES = ("didemo_all", "msrvtt", "charades_train", "youcook2_train")  # and their frames
V3 = OUT / "temporal-siglip2-base-v3.npz"
V6 = OUT / f"temporal-{CANDIDATE}-v6.npz"  # v6, exported as the package would ship it (alpha 1)
RUNS = {"v6": "", "v6-no-charades": "charades", "v6-no-youcook2": "youcook2"}  # the collection each run leaves out
V3_WITHOUT = {"charades": OUT / "v3-no-charades.npz", "youcook2": OUT / "v3-no-youcook2.npz"}
FUSES = (0.5, 0.75, 1.0, 1.5, 2.0)  # PE's weight in the fusion: the tenth round's grid
KEYS = ("didemo", "charades", "youcook2", "unav", "mean", "speech", "sound_weight")


def log(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {text}", flush=True)


def kept() -> None:
    """Stage 2 only if stage 1's rule holds, with the bank settings chosen for PE core L/14 carried by
    whenframe.encoder.MODELS (the files scripts/temporal.py and the tool read)."""
    from whenframe.encoder import MODELS

    assert json.loads(STAGE1.read_text())["stage2"], "stage 1's rule is not met: part A ended there"
    b, spec = chosen_bank()[CANDIDATE], MODELS[CANDIDATE]
    chosen = (b["bank"]["beta"], b["bank"]["lam"], b["spans"]["lam"])
    assert (spec.bank_beta, spec.bank_lambda, spec.spans_lambda) == chosen, (
        f"whenframe/encoder.py's {CANDIDATE} must carry the settings results/round14_bank.json chose: {chosen}"
    )


def texts(args) -> None:
    """The collections' descriptions embedded by PE core L/14's text tower, as scripts/round13.py texts embedded
    them for its candidate (results/cache/NAME_text_pe-core-l14-224.npy, float16)."""
    import round13

    kept()
    round13.kept_model = lambda: CANDIDATE
    round13.texts(args)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def large_spec(name: str, v3: Path, v6: Path, weight: float) -> str:
    """v3 and a run of v6 fused as the tenth round fused v3 and v4 (scripts/screen.py), PE's weight `weight`."""
    return f"{name}={rel(v3)}@1|fuse:{weight:g}:{CANDIDATE}:{rel(v6)}@1"


def measured(args, specs: list[str], eight: bool) -> dict:
    """Candidates on the four tuning sets (scripts/compare.py tune --round 14), each measured once for the same spec;
    with `eight`, SigLIP 2 B/16's descriptions and query bank embedded by its text tower in 8 bits, as the tool runs
    it (PE core L/14's tower is in 8 bits already)."""
    import compare
    import round12
    from compare import Words

    done = json.loads(TUNED.read_text()) if TUNED.exists() else {}
    todo = [s for s in specs if done.get(s.split("=")[0], {}).get("spec") != s]
    if todo:
        log(f"tune {', '.join(s.split('=')[0] for s in todo)}")
        with_banks()
        if eight:
            round12.register_eight()
            compare.WORDS = Words("text8", towers={"siglip2-base": round12.EIGHT["siglip2-base"]})
        compare.tune(argparse.Namespace(**{**vars(args), "round": 14, "candidates": ",".join(todo)}))
        compare.WORDS = Words()
    return json.loads(TUNED.read_text())


def stage2(args) -> None:
    import round13

    kept()
    needed = [f"{n}_text_{CANDIDATE}.npy" for n in SETS] + [f"{n}_{CANDIDATE}_openvino.npz" for n in FRAMES]
    missing = [f for f in needed if not (CACHE / f).exists()]
    assert not missing, f"embed these first (scripts/compare.py extract, scripts/round14.py texts): {missing}"
    train = lambda n: round13.train(args, n, CANDIDATE, 0.0, RUNS[n])  # noqa: E731 - v4's recipe, no teacher
    with ThreadPoolExecutor(args.parallel) as pool:
        weights = dict(zip(RUNS, pool.map(train, RUNS), strict=True))
    before = V6.read_bytes() if V6.exists() else None
    subprocess.run([sys.executable, "-I", "scripts/temporal.py", "export", "--annotations", args.annotations,
                    "--encoder", CANDIDATE, "--model", str(weights["v6"]), "--out", str(V6)], cwd=ROOT,
                   check=True)  # fmt: skip
    if before is not None and before != V6.read_bytes() and TUNED.exists():  # other weights: measured again
        t = json.loads(TUNED.read_text())
        TUNED.write_text(json.dumps({k: v for k, v in t.items() if k != "v6" and not k.startswith("large-")}, indent=1))
    alone = [f"v6={CANDIDATE}:{rel(V6)}@1", *(f"{n}={CANDIDATE}:{rel(weights[n])}@1" for n in RUNS if n != "v6")]
    measured(args, alone, eight=False)
    fused = {w: f"large-{w:g}" for w in FUSES}
    t = measured(args, [large_spec(n, V3, V6, w) for w, n in fused.items()], eight=True)
    weight = max(FUSES, key=lambda w: t[fused[w]]["mean"])  # the highest tuning mean, the grid's first on a tie
    left = {f"large-no-{c}": c for c in V3_WITHOUT}
    t = measured(args, [large_spec(n, V3_WITHOUT[c], weights[f"v6-no-{c}"], weight) for n, c in left.items()], True)
    record = {"encoder": CANDIDATE, "v6": rel(V6), "runs": {n: round13.summary(n, weights[n], t) for n in RUNS},
              "fusion": {f"{w:g}": {k: t[n][k] for k in KEYS} for w, n in fused.items()}, "weight": weight,
              "large": fused[weight], "left_out": {n: {k: t[n][k] for k in KEYS} for n in left}}  # fmt: skip
    STAGE2.write_text(json.dumps(record, indent=1))
    for n, r in record["runs"].items():
        log(f"{n}: best check at step {r['best_step']}; tuning sets' mean {100 * r['tuning']['mean']:.2f}")
    for n in fused.values():
        log(f"{n}: tuning sets' mean {100 * t[n]['mean']:.2f}")
    s = t[fused[weight]]
    log(f"the large model: PE's weight {weight:g}, speech {s['speech']}, sound weight {s['sound_weight']:g}; record "
        f"stage 2 in docs/PROTOCOL.md, then run the test once")  # fmt: skip


# ---------------------------------------------------------------- part B: what is heard
def hear_texts(args) -> None:
    """UnAV-100's labels as unav.prepare orders them, and YouCook2's steps in the order of its queries."""
    import compare

    ann = json.loads(Path(args.unav_annotations).read_text())["database"]
    labels = sorted({a["label"] for v in ann.values() for a in v["annotations"]})
    _, queries, _, _, _ = compare.Benchmarks(args).youcook2(compare.Candidate("base"))
    TEXTS.write_text(json.dumps({"unav_labels": labels, "youcook2": [q["text"] for q in queries]}, indent=1))
    print(f"{len(labels)} labels and {len(queries)} steps in {TEXTS.name}")


def heard_frames(times, ranges, video_of_window, starts, audio, text) -> np.ndarray:
    """(frames, descriptions): for each description, the best cosine of the windows around each frame's middle,
    standardised over the library's frames as CLAP's are."""
    from whenframe import sounds

    cos = audio.astype(np.float32) @ text.T
    return np.stack([sounds.standardised(sounds.frame_scores(times, ranges, video_of_window, starts, cos[:, j], 5.0))
                     for j in range(text.shape[0])], axis=1)  # fmt: skip


def eg2_heard():
    """EmbeddingGemma 2's standardised scores of a set's frames, as Benchmarks.unav_score and youcook2_score take them
    (`heard`): UnAV-100's in place of CLAP's, YouCook2's in place of the transcript's. Every video of both sets is
    embedded (scripts/hear.py), so the same scores serve the tuning videos and the test's."""
    import unav

    said = json.loads(TEXTS.read_text())
    texts = np.load(TEXTS.with_suffix(".npz"))
    zu, zy = dict(np.load(CACHE / "unav_eg2.npz")), dict(np.load(CACHE / "youcook2_eg2.npz"))

    def heard_unav(z, keep, labels):  # the windows CLAP's scores were computed on, embedded by EmbeddingGemma 2
        assert [str(n) for n in zu["names"]] == z["names"].tolist() and list(labels) == said["unav_labels"]
        assert np.array_equal(zu["wcounts"], z["wcounts_5"]) and np.allclose(zu["wstarts"], z["wstarts_5"])
        zz = {k: z[k] for k in z.files} | {"audio_5": zu["audio"]}
        return unav.standardise(unav.Library(zz, keep).sound(texts["unav_labels"], 5.0))

    def heard_youcook2(g, queries, which):
        assert [q["text"] for q in queries] == said["youcook2"]
        index = {str(n): i for i, n in enumerate(zy["names"])}
        first = np.concatenate([[0], np.cumsum(zy["wcounts"])[:-1]])
        rows, ids = [], []
        for v, name in enumerate(g.names):
            i = index[str(name)]
            rows.append(np.arange(first[i], first[i] + zy["wcounts"][i]))
            ids.append(np.full(zy["wcounts"][i], v))
        rows, ids = np.concatenate(rows), np.concatenate(ids)
        ranges = {v: (int(g.starts[v]), int(g.counts[v])) for v in range(len(g.names))}
        out = np.zeros((len(g.times), len(queries)), np.float32)
        out[:, which] = heard_frames(g.times, ranges, ids, zy["wstarts"][rows].astype(np.float64), zy["audio"][rows],
                                     texts["youcook2"][which])  # fmt: skip
        return out

    return {"unav": heard_unav, "youcook2": heard_youcook2}, {"unav": zu, "youcook2": zy}


def hear_tune(args) -> None:
    import compare
    import round12
    from compare import Benchmarks

    heard, eg2 = eg2_heard()
    heard_unav, heard_youcook2 = heard["unav"], heard["youcook2"]
    round12.register_eight()
    compare.WORDS = compare.Words("text8", towers=dict(round12.EIGHT))
    current = round12.fusion()[0]
    b = Benchmarks(args)
    res = {"unav": {"clap": b.unav_score(current, "tuning"), "eg2": b.unav_score(current, "tuning", heard=heard_unav)},
           "youcook2": {"transcript": b.youcook2_score(current, "tuning"),
                        "eg2": b.youcook2_score(current, "tuning", heard=heard_youcook2)}}  # fmt: skip
    for k in res:
        for v in res[k].values():
            v.pop("items", None)
    res["higher"] = {"unav": res["unav"]["eg2"]["value"] > res["unav"]["clap"]["value"],
                     "youcook2": res["youcook2"]["eg2"]["value"] > res["youcook2"]["transcript"]["value"]}  # fmt: skip
    res["hours_of_sound"] = {k: float(z["seconds"].sum() / 3600) for k, z in eg2.items()}
    HEARD.write_text(json.dumps(res, indent=1))
    u, y = res["unav"], res["youcook2"]
    print(f"UnAV-100 tuning P@10: CLAP {100 * u['clap']['value']:.1f} (weight {u['clap']['sound_weight']:g}), "
          f"EmbeddingGemma 2 {100 * u['eg2']['value']:.1f} (weight {u['eg2']['sound_weight']:g}); YouCook2 tuning "
          f"R@5: transcript {100 * y['transcript']['value']:.1f}, EmbeddingGemma 2 {100 * y['eg2']['value']:.1f} "
          f"(weight {y['eg2']['heard_weight']:g}); higher with it: {res['higher']}")  # fmt: skip


# ---------------------------------------------------------------- part B's choices for the large model
PARTB = ROOT / "results" / "round14_partb.json"
HEARING = ROOT / "results" / "round14_hearing.json"  # what is heard, its cost measured one after the other
REPLACES = {"unav": "clap", "youcook2": "transcript"}  # what EmbeddingGemma 2 is measured in place of, for each set
EIGHT_SIGLIP = "siglip2-base"  # the tower stage 2 measured the large model with in 8 bits (PE core L/14's already is)


def earlier_hearing() -> dict:
    """CPU minutes per hour of video as the earlier rounds measured what the current model hears: CLAP (its sound
    decoded and its 5-second windows embedded: the fourth round, results/unav_test.json) and the transcription (the
    third round, results/youcook2_test.json)."""
    u = json.loads((ROOT / "results" / "unav_test.json").read_text())["cost"]
    y = json.loads((ROOT / "results" / "youcook2_test.json").read_text())["cost"]
    return {"clap": u["sound_cpu_min_per_hour"] + u["clap_cpu_5_min_per_hour"],
            "transcript": y["transcribe_cpu_min_per_hour"]}  # fmt: skip


def indexing(encoders: float, adapters: float, hearing: dict, heard_by_eg2: set) -> float:
    """CPU minutes per hour of video: the image towers (decoding included), whenframe's model, and what is heard:
    EmbeddingGemma 2 once if it is kept for either set (its windows serve both), CLAP and the transcription where it
    is not."""
    rest = sum(hearing[REPLACES[s]] for s in REPLACES if s not in heard_by_eg2)
    return encoders + adapters + rest + (hearing["eg2"] if heard_by_eg2 else 0.0)


def eight_for_large() -> None:
    import compare
    import round12

    round12.register_eight()
    compare.WORDS = compare.Words("text8", towers={EIGHT_SIGLIP: round12.EIGHT[EIGHT_SIGLIP]})


def hear_choose(args) -> None:
    """Part B's rule with its cost condition, for the large model (docs/PROTOCOL.md): results/round14_partb.json."""
    import compare
    import round12
    from compare import Benchmarks, adapter_cost, candidate

    kept()
    heard, s2, tuned, costs = (json.loads(p.read_text()) for p in (HEARD, STAGE2, TUNED, COST))
    higher = [s for s in REPLACES if heard["higher"][s]]
    if higher:
        assert HEARING.exists(), f"measure what is heard first: {rel(HEARING)}"
        hearing, source = json.loads(HEARING.read_text())["cpu_min_per_hour"], rel(HEARING)
    else:
        hearing, source = earlier_hearing(), "results/unav_test.json, results/youcook2_test.json"
    with_banks()
    b = Benchmarks(args)
    eight_for_large()
    large = candidate(tuned[s2["large"]]["spec"])
    current = round12.fusion()[0]
    # whenframe's model over DiDeMo's test frames, as the thirteenth round timed it (no description is searched)
    adapters = {"v3": adapter_cost(b, large), "v6": adapter_cost(b, large.fuse[0]),
                "v4": adapter_cost(b, current.fuse[0])}  # fmt: skip
    assert current.weights == large.weights, "v3 is in both models"
    a_large = adapters["v3"]["cpu_min_per_hour"] + adapters["v6"]["cpu_min_per_hour"]
    a_current = adapters["v3"]["cpu_min_per_hour"] + adapters["v4"]["cpu_min_per_hour"]
    current_cost = indexing(costs[CURRENT]["cpu_min_per_hour"], a_current, hearing, set())
    limit = MAX_COST * current_cost

    def cost_of(sets) -> float:
        return indexing(costs[LARGE]["cpu_min_per_hour"], a_large, hearing, set(sets))

    # its tuning gain on each set, in points of that set's metric (over the current model's frames)
    gains = {s: 100 * (heard[s]["eg2"]["value"] - heard[s][REPLACES[s]]["value"]) for s in higher}
    options = [higher]
    if len(higher) == 2:  # the set with the larger gain only (UnAV-100 on a tie)
        options.append([max(higher, key=lambda s: gains[s])])
    options.append([])
    chosen = next(o for o in options if cost_of(o) <= limit)
    # the large model's weight for EmbeddingGemma 2's scores, on each set where they were higher: the same grid
    found = {}
    if higher:
        fns, _ = eg2_heard()
        if "unav" in higher:
            u = b.unav_score(large, "tuning", heard=fns["unav"])
            found["unav"] = {"value": u["value"], "weight": u["sound_weight"]}
        if "youcook2" in higher:
            y = b.youcook2_score(large, "tuning", heard=fns["youcook2"])
            found["youcook2"] = {"value": y["value"], "weight": y["heard_weight"]}
    compare.WORDS = compare.Words()
    record = {
        "higher": higher, "gains_points": gains, "kept": {s: s in chosen for s in REPLACES},
        "weights": {s: found[s]["weight"] for s in chosen},
        "large_tuning": {"with_eg2": found, "without": {s: tuned[s2["large"]][s] for s in REPLACES}},
        "hearing": {"cpu_min_per_hour": hearing, "from": source},
        "adapters": adapters,
        "cost": {"large": cost_of(chosen), "current": current_cost, "limit": limit,
                 "ratio": cost_of(chosen) / current_cost,
                 "encoders": {LARGE: costs[LARGE]["cpu_min_per_hour"], CURRENT: costs[CURRENT]["cpu_min_per_hour"]},
                 "options": {"+".join(o) or "neither": cost_of(o) for o in options}},
    }  # fmt: skip
    PARTB.write_text(json.dumps(record, indent=1))
    log(f"EmbeddingGemma 2 higher for {higher or 'neither set'}, kept for {chosen or 'neither'}; the large model "
        f"indexes for {cost_of(chosen):.2f} CPU min per hour against {current_cost:.2f} (at most {limit:.2f}); "
        f"wrote {rel(PARTB)}")  # fmt: skip


# ---------------------------------------------------------------- the test, once
TEST = ROOT / "results" / "round14_test.json"
PARTIAL = TEST.with_name("round14_test.partial.json")  # the four tests' numbers, kept if a later step stops
BENCHES = ("didemo", "charades", "youcook2", "unav")
GAIN, LOSS, DEFAULT = 0.01, 0.01, 0.03  # criteria 49 and 50 (1 point each), and the default's margin (3 points)
EPS = 1e-12  # floating point's rounding only, in "at least"
LEFT_OUT = {"charades": "large-no-charades", "youcook2": "large-no-youcook2"}


def four(b, c, t: dict, heard: dict | None = None) -> dict:
    """A candidate's scores on the four tests, its weights as chosen on the tuning sets (`t`, its entry in
    results/round14_tuned.json), and EmbeddingGemma 2's scores in place of what they replace where part B kept them
    (`heard`: set -> (its scores, the large model's weight for them))."""
    import round13

    speech, sound = round13.chosen_for(t)
    heard = heard or {}
    if "youcook2" in heard:
        y = b.youcook2_score(c, "test", heard=heard["youcook2"][0], heard_weight=heard["youcook2"][1])
    else:
        y = b.youcook2_score(c, "test", speech)
    if "unav" in heard:
        u = b.unav_score(c, "test", heard["unav"][1], heard=heard["unav"][0])
    else:
        u = b.unav_score(c, "test", sound)
    return {"didemo": b.didemo_score(c, "test"), "charades": b.charades_score(c), "youcook2": y, "unav": u}


def test(args) -> None:
    import compare
    import round12
    import round13
    from compare import Benchmarks, Words, candidate, paired

    assert not TEST.exists(), f"{rel(TEST)} exists: the test is run once"
    kept()
    s2, partb, tuned = (json.loads(p.read_text()) for p in (STAGE2, PARTB, TUNED))
    large = s2["large"]
    missing = [n for n in (large, CANDIDATE, *LEFT_OUT.values()) if n not in tuned]
    assert not missing, f"not measured on the tuning sets: {missing}"
    need = [f"{d}_{CANDIDATE}_openvino.npz" for d in ("didemo_test", "charades_test", "youcook2", "unav")]
    absent = [f for f in need if not (CACHE / f).exists()]
    assert not absent, f"embed these first (scripts/compare.py extract): {absent}"
    by_eg2 = [s for s in REPLACES if partb["kept"][s]]
    with_banks()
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
        # the large model as stage 2 measured it on the tuning sets, with what part B kept
        eight_for_large()
        c = candidate(tuned[large]["spec"])
        if by_eg2:
            fns, _ = eg2_heard()
            items["large"] = four(b, c, tuned[large], {s: (fns[s], partb["weights"][s]) for s in by_eg2})
            items["large-without-b"] = four(b, c, tuned[large])
        else:
            items["large"] = four(b, c, tuned[large])
        plain = "large-without-b" if by_eg2 else "large"  # what the left-out runs hear: CLAP and the transcription
        left = {}
        for bench, n in LEFT_OUT.items():  # each left-out run on the test it left out
            run, (sp, _) = candidate(tuned[n]["spec"]), round13.chosen_for(tuned[n])
            s = b.charades_score(run) if bench == "charades" else b.youcook2_score(run, "test", sp)
            left[n] = {"test": bench, "value": s["value"], plain: items[plain][bench]["value"]}
        compare.WORDS = Words()
        items[CANDIDATE] = four(b, candidate(tuned[CANDIDATE]["spec"]), tuned[CANDIDATE])  # PE core L/14 alone
        res = {n: {k: {"value": v["value"], "full": v["full"]} for k, v in s.items()} for n, s in items.items()}
        for n in items:
            res[n]["mean"] = float(np.mean([res[n][k]["value"] for k in BENCHES]))
            log(f"{n}: " + ", ".join(f"{k} {100 * res[n][k]['value']:.1f}" for k in BENCHES)
                + f"; mean {100 * res[n]['mean']:.2f}")  # fmt: skip
        res["pairs"] = {"large vs current": paired(items["large"], items["current"])}
        if by_eg2:
            res["pairs"]["large vs large-without-b"] = paired(items["large"], items["large-without-b"])
        twelfth = json.loads(round12.TEST2.read_text())["runs"]["8bit"]
        res["twelfth_round_unchanged"] = all(res["current"][k]["value"] == twelfth[k] for k in BENCHES)
        res["left_out"] = left
        PARTIAL.write_text(json.dumps(res, indent=1))

    big, now = res["large"], res["current"]
    res |= {"part_b": {k: partb[k] for k in ("kept", "weights")}, "cost": partb["cost"]}
    res["criteria"] = {
        "48": partb["cost"]["large"] <= partb["cost"]["limit"],
        "49": big["mean"] - now["mean"] >= GAIN - EPS and res["pairs"]["large vs current"]["p"] < 0.05,
        "50": all(big[k]["value"] - now[k]["value"] >= -LOSS - EPS for k in BENCHES),
    }
    res["ships"] = all(res["criteria"].values())
    res["default"] = res["ships"] and big["mean"] - now["mean"] >= DEFAULT - EPS
    TEST.write_text(json.dumps(res, indent=1))
    PARTIAL.unlink()
    p = res["pairs"]["large vs current"]
    log(f"the large model: mean {100 * big['mean']:.2f} against {100 * now['mean']:.2f} (the twelfth round's again: "
        f"{res['twelfth_round_unchanged']}), {p['wins']} items better and {p['losses']} worse (p = {p['p']:.2g}); "
        f"indexing {partb['cost']['large']:.2f} CPU min per hour against {partb['cost']['current']:.2f}")  # fmt: skip
    log(f"criteria {res['criteria']}; ships as --model large: {res['ships']}, the default: {res['default']}; wrote "
        f"{rel(TEST)}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bank", "tune", "cost", "stage1", "texts", "stage2", "hear-texts", "hear-tune",
                                      "hear-choose", "test"])  # fmt: skip
    ap.add_argument("--annotations", help="DiDeMo's didemo_train.json")
    ap.add_argument("--test-annotations")
    ap.add_argument("--charades-annotations")
    ap.add_argument("--youcook2-annotations")
    ap.add_argument("--unav-annotations")
    ap.add_argument("--clap-dir")
    ap.add_argument("--model-dir")
    ap.add_argument("--videos", help="cost: the folder of DiDeMo's test videos")
    ap.add_argument("--parallel", type=int, default=2, help="stage2: runs trained at once")
    args = ap.parse_args()
    stages = {"bank": bank, "tune": tune, "cost": cost, "stage1": stage1, "texts": texts, "stage2": stage2,
              "hear-texts": hear_texts, "hear-tune": hear_tune, "hear-choose": hear_choose, "test": test}  # fmt: skip
    stages[args.stage](args)


if __name__ == "__main__":
    main()
