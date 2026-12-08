"""Trains whenframe's temporal model (whenframe/temporal.py): on DiDeMo's training videos (fifth round), with
MSR-VTT's (sixth), then with Charades-STA's, YouCook2's and TEMPO-HL's descriptions, taught by So400m (seventh).

    python scripts/train_data.py ...                  # DiDeMo's training frames, embedded
    python scripts/msrvtt.py ...                      # MSR-VTT's
    python scripts/moments_data.py ...                # Charades-STA's, YouCook2's, and the teacher's frames
    python scripts/temporal.py texts --annotations didemo_train.json --model-dir ...
    python scripts/temporal.py train --annotations didemo_train.json --name NAME --extra msrvtt,charades,...
                                                     # checked on the tuning videos as it goes
    python scripts/temporal.py soup --annotations ... --name soup --models a.npz,b.npz,c.npz
    python scripts/temporal.py export --annotations ... --model results/temporal/NAME.npz --alpha 0.5
    python scripts/temporal.py evaluate ...           # once, after docs/PROTOCOL.md says so

scripts/round7.py makes the seventh round's choices with these, one after the other.

The model reads the frames of a video together and adds to each frame's
SigLIP 2 embedding what its neighbours show (whenframe/temporal.py). It is
trained with these losses, each after a published idea:

- between videos, each description's own video among the batch's, by its best
  frame as the search scores it (InfoNCE, as CLIP4Clip's, Luo et al., 2022), or
  SigLIP's own sigmoid loss (Zhai et al., 2023; FLYP, Goyal et al., 2023);
- within a video, the share of the frames' softmax that falls inside the
  described moment, so that the best frame is in it (the saliency losses of
  Moment-DETR and QD-DETR, Lei et al. 2021, Moon et al. 2023; the other moments
  of the same video are the hard negatives of ReLoCLNet, Zhang et al. 2021);
- a leash, 1 - cos(new, old), that keeps each frame near its SigLIP 2 embedding,
  so that what the descriptions never mention is still found;
- with --distil, the teacher's: So400m's distributions over the batch's videos
  and over a video's frames, on the frames it saw, followed by the model's
  (knowledge distillation, Hinton et al., 2015; TeachCLIP, Tian et al., 2024);
  with --fusion-teacher as well (eleventh round), the teacher is v3 and v4
  together, their scores fused as the tenth round fused them, on every frame;
  it teaches a model of another encoder's frames too (thirteenth round).

Frames are dropped at random (the tool skips repeats); a DiDeMo or TEMPO-HL
description's moment is, half the time, one of its annotators' instead of the
most common one; a long video is cut to a window of frames around the moment,
as the tool reads it. With --mix sqrt, each collection is drawn by the square
root of its number of descriptions. `export --alpha` keeps that share of the
model's correction (WiSE-FT, Wortsman et al., 2022), as the package ships it.
Needs JAX (pip install jax); the tool runs the model with numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from whenframe import temporal  # noqa: E402

CACHE = ROOT / "results" / "cache"
TRAIN = CACHE / "didemo_all_openvino.npz"
TEXTS = CACHE / "didemo_all_text.npy"
QUERIES = CACHE / "didemo_all_queries.json"
OUT = ROOT / "results" / "temporal"
LICENCES = ROOT / "results" / "didemo_licences.json"  # each DiDeMo video's licence on Flickr (scripts/licences.py)
OPEN = ("by", "by-sa")  # licences that allow any use, commercial too, with credit (and, for by-sa, alike)
SEGMENT = 5.0  # DiDeMo's moments are counted in 5-second segments
FIXED = ("scale", "bias", "lam", "beta")  # SigLIP 2's logit scale and bias, the search's bank correction
# the training collections: their frames, their sets of descriptions (NAME_queries.json, NAME_text.npy and, as the
# teacher reads them, NAME_text_so400m.npy) and the teacher's frames (within the frames' file when None).
# DiDeMo's (fifth round), MSR-VTT's (sixth), Charades-STA's, YouCook2's and TEMPO-HL's (seventh, on DiDeMo's videos)
COLLECTIONS = {
    "didemo": ("didemo_all_openvino", ("didemo_all", "tempo"), "didemo_teacher"),
    "msrvtt": ("msrvtt_openvino", ("msrvtt",), "msrvtt_teacher"),
    "charades": ("charades_train_openvino", ("charades_train",), None),
    "youcook2": ("youcook2_train_openvino", ("youcook2_train",), None),
    # seventeenth round: ActivityNet Captions' videos (scripts/gpu.py), every frame at one a second
    "activitynet": ("activitynet_openvino", ("activitynet",), None),
    # the open models: FineVideo's YouTube videos under CC BY, every frame at one a second (scripts/finevideo.py)
    "finevideo": ("finevideo_openvino", ("finevideo",), None),
}
# the teacher (seventh round): SigLIP 2 So400m, its logit scale, query bank and the strength the tool gives it
TEACHER_SCALE, TEACHER_LAM, TEACHER_BETA = 109.8812, 1.0, 50.0
TEACHER_BANK = CACHE / "didemo_bank_text_siglip2-so400m_lower.npy"
# the eleventh round's teacher (scripts/round11.py teacher): each frame of a collection through v3 and through v4,
# NAME_teacher_TAG_a.npy and _b.npy beside the collection's frames, and _off.npy, each one's query-bank offset; the
# descriptions as PE core B/16's text tower embedded them; both banks' strength, as the tool gives it to either. With
# --fusion-encoder (sixteenth round), the second model reads another encoder's frames: PE core L/14's, through v6
FUSION_B = "pe-core-b16"
# the image encoder the model is trained for (--encoder): SigLIP 2 base, or the ninth round's PE core B/16, whose
# frames and descriptions scripts/compare.py and scripts/pe_core.py embedded again at the same instants, or one of
# the thirteenth round's small PE cores (scripts/round13.py), the fourteenth round's PE core L/14 or the fifteenth
# and sixteenth rounds' S/16 at 256 and 240 pixels, embedded the same way; each encoder's own logit scale and bias
# (CLIP's PE has none), which the losses use as the search does (whenframe/encoder.py's scales)
ENCODER = "siglip2-base"
# the caches of the frames, when another image tower of the encoder embedded them (seventeenth round: S/16's tower
# trained on a GPU, its text tower the same): NAME in NAME_openvino.npz's names; None, the encoder's own
FRAMES_OF: str | None = None
SCALES = {"siglip2-base": (112.6689, -16.7717), "pe-core-b16": (99.9263, 0.0), "pe-core-l14-224": (99.8857, 0.0),
          **{f"pe-core-{s}-{px}": (100.0, 0.0) for s in ("s16", "t16") for px in (224, 384)},
          **{f"pe-core-s16-{px}": (100.0, 0.0) for px in (240, 256)}}  # fmt: skip


def frames_of() -> str:
    """The name the frames' caches are kept under: the encoder's, or that of another tower of it (--frames-of)."""
    return FRAMES_OF or ENCODER


def frames_file(name: str) -> str:
    """A collection's frames as the encoder embedded them: the standard caches for SigLIP 2 base."""
    return name if frames_of() == "siglip2-base" else name.replace("_openvino", f"_{frames_of()}_openvino")


def text_file(name: str) -> str:
    """A set of descriptions as the encoder's text tower embedded them."""
    return f"{name}_text.npy" if ENCODER == "siglip2-base" else f"{name}_text_{ENCODER}.npy"


def stem(name: str) -> str:
    return Path(name).stem


def texts(args) -> None:
    """The descriptions of the training videos (the tuning videos' left out), embedded by SigLIP 2 base's text
    tower; those of videos that could not be read are left out when training."""
    from whenframe.encoder import Encoder

    tuning = {stem(n) for n in (ROOT / "results" / "didemo_train_videos.txt").read_text().split()}
    ann = [a for a in json.loads(Path(args.annotations).read_text()) if stem(a["video"]) not in tuning]
    queries = [{"video": stem(a["video"]), "text": a["description"], "times": a["times"]} for a in ann]
    enc = Encoder("siglip2-base", folder=args.model_dir)
    t0 = time.time()
    out = np.concatenate([enc.encode_texts([q["text"] for q in queries[i : i + 64]])
                          for i in range(0, len(queries), 64)]).astype(np.float16)  # fmt: skip
    np.save(TEXTS, out)
    QUERIES.write_text(json.dumps(queries))
    print(
        f"{len(queries)} descriptions of {len({q['video'] for q in queries})} videos embedded in "
        f"{time.time() - t0:.0f} s"
    )


# ---------------------------------------------------------------- the model, in JAX
def init(
    key,
    d: int = 256,
    layers: int = 2,
    heads: int = 4,
    dim: int = 768,
    lam: float = 1.0,
    beta: float = 50.0,
    scale: float = 112.6689,
    bias: float = -16.7717,
) -> dict:
    import jax

    keys = iter(jax.random.split(key, 8 + 6 * layers))

    def dense(n_in, n_out, scale=None):
        s = scale if scale is not None else 1.0 / math.sqrt(n_in)
        return np.asarray(jax.random.normal(next(keys), (n_in, n_out)) * s, dtype=np.float32)

    p = {"in_ln_g": np.ones(dim, np.float32), "in_ln_b": np.zeros(dim, np.float32), "in_w": dense(dim, d),
         "in_b": np.zeros(d, np.float32), "time_w": dense(2 * len(temporal.PERIODS), d, 0.1),
         "out_ln_g": np.ones(d, np.float32), "out_ln_b": np.zeros(d, np.float32),
         "out_w": np.zeros((d, dim), np.float32), "out_b": np.zeros(dim, np.float32)}  # fmt: skip
    for i in range(layers):
        p |= {f"l{i}_ln1_g": np.ones(d, np.float32), f"l{i}_ln1_b": np.zeros(d, np.float32),
              f"l{i}_qkv_w": dense(d, 3 * d), f"l{i}_qkv_b": np.zeros(3 * d, np.float32),
              f"l{i}_out_w": dense(d, d, 0.5 / math.sqrt(d)), f"l{i}_out_b": np.zeros(d, np.float32),
              f"l{i}_ln2_g": np.ones(d, np.float32), f"l{i}_ln2_b": np.zeros(d, np.float32),
              f"l{i}_fc1_w": dense(d, 2 * d), f"l{i}_fc1_b": np.zeros(2 * d, np.float32),
              f"l{i}_fc2_w": dense(2 * d, d, 0.5 / math.sqrt(2 * d)),
              f"l{i}_fc2_b": np.zeros(d, np.float32)}  # fmt: skip
    p["scale"], p["bias"] = np.float32(math.log(scale)), np.float32(bias)  # the encoder's own (SigLIP 2 base's)
    p["lam"], p["beta"] = np.float32(lam), np.float32(beta)  # the query bank's correction, as the search's
    # the head, run at search time on a description and the frames of a shortlisted video
    h = d // 2
    p |= {"h_f_ln_g": np.ones(dim, np.float32), "h_f_ln_b": np.zeros(dim, np.float32), "h_f_w": dense(dim, h),
          "h_q_w": dense(dim, h), "h_q_b": np.ones(h, np.float32), "h_m_w": dense(h, h),
          "h_m_b": np.zeros(h, np.float32),
          "h_time_w": dense(2 * len(temporal.PERIODS), h, 0.1), "h_ln1_g": np.ones(h, np.float32),
          "h_ln1_b": np.zeros(h, np.float32), "h_qkv_w": dense(h, 3 * h),
          "h_qkv_b": np.zeros(3 * h, np.float32),
          "h_out_w": dense(h, h, 0.5 / math.sqrt(h)), "h_out_b": np.zeros(h, np.float32),
          "h_ln2_g": np.ones(h, np.float32), "h_ln2_b": np.zeros(h, np.float32), "h_s_w": np.zeros(h, np.float32),
          "h_s_b": np.float32(0.0), "h_d_w": dense(h, 2, 0.01), "h_d_b": np.zeros(2, np.float32)}  # fmt: skip
    return p


def forward(p: dict, x, t, mask, layers: int, heads: int, key=None, dropout: float = 0.0):
    """(B, L, 768) unit embeddings, (B, L) times and valid frames -> (B, L, 768) unit embeddings."""
    import jax
    import jax.numpy as jnp

    def ln(v, g, b):
        mu = v.mean(-1, keepdims=True)
        return (v - mu) / jnp.sqrt(((v - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * g + b

    def drop(v, k):
        if key is None or dropout <= 0:
            return v
        return v * jax.random.bernoulli(k, 1 - dropout, v.shape) / (1 - dropout)

    keys = jax.random.split(key, 2 * layers) if key is not None else [None] * (2 * layers)
    rel = (t - t[:, :1])[..., None] * (2 * jnp.pi / jnp.array(temporal.PERIODS))
    h = ln(x, p["in_ln_g"], p["in_ln_b"]) @ p["in_w"] + p["in_b"]
    h = h + jnp.concatenate([jnp.sin(rel), jnp.cos(rel)], -1) @ p["time_w"]
    B, L, d = h.shape
    allowed = mask[:, None, None, :]  # attend to real frames only
    for i in range(layers):
        q = ln(h, p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"])
        qkv = q @ p[f"l{i}_qkv_w"] + p[f"l{i}_qkv_b"]
        qs, ks, vs = (qkv[..., j * d : (j + 1) * d].reshape(B, L, heads, d // heads).transpose(0, 2, 1, 3)
                      for j in range(3))  # fmt: skip
        att = jnp.where(allowed, qs @ ks.transpose(0, 1, 3, 2) / math.sqrt(d // heads), -1e9)
        att = jax.nn.softmax(att, axis=-1)
        h = h + drop((att @ vs).transpose(0, 2, 1, 3).reshape(B, L, d) @ p[f"l{i}_out_w"] + p[f"l{i}_out_b"],
                     keys[2 * i])  # fmt: skip
        m = ln(h, p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"])
        g = jax.nn.gelu(m @ p[f"l{i}_fc1_w"] + p[f"l{i}_fc1_b"], approximate=True)
        h = h + drop(g @ p[f"l{i}_fc2_w"] + p[f"l{i}_fc2_b"], keys[2 * i + 1])
    out = x + ln(h, p["out_ln_g"], p["out_ln_b"]) @ p["out_w"] + p["out_b"]
    # padded frames are zero: a norm with its square root at zero would make every gradient NaN
    return out / jnp.sqrt(jnp.sum(out**2, axis=-1, keepdims=True) + 1e-12)


def head(p, new, t, mask, q, off, heads: int, u=None):
    """(N, L, 768) adapted frames of N videos and their bank offsets (N, L), each with the description q (N, 768)
    it is searched for -> foreground logits (N, L) and the moment's reach before and after each frame's middle,
    in seconds (N, L, 2). u: the frames' projection, which does not depend on the description, when known."""
    import jax
    import jax.numpy as jnp

    def ln(v, g, b):
        mu = v.mean(-1, keepdims=True)
        return (v - mu) / jnp.sqrt(((v - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * g + b

    if u is None:
        u = frames_projection(p, new)
    c = q @ p["h_q_w"] + p["h_q_b"]
    rel = (t - t[:, :1])[..., None] * (2 * jnp.pi / jnp.array(temporal.PERIODS))
    e = jax.nn.gelu((u * c[:, None, :]) @ p["h_m_w"] + p["h_m_b"], approximate=True)
    e = e + jnp.concatenate([jnp.sin(rel), jnp.cos(rel)], -1) @ p["h_time_w"]
    N, L, h = e.shape
    k = ln(e, p["h_ln1_g"], p["h_ln1_b"]) @ p["h_qkv_w"] + p["h_qkv_b"]
    qs, ks, vs = (k[..., j * h : (j + 1) * h].reshape(N, L, heads, h // heads).transpose(0, 2, 1, 3) for j in range(3))
    att = jnp.where(mask[:, None, None, :], qs @ ks.transpose(0, 1, 3, 2) / math.sqrt(h // heads), -1e9)
    e = e + (jax.nn.softmax(att, -1) @ vs).transpose(0, 2, 1, 3).reshape(N, L, h) @ p["h_out_w"] + p["h_out_b"]
    e = ln(e, p["h_ln2_g"], p["h_ln2_b"])
    a, b = jnp.exp(p["scale"]), p["bias"]
    fg = a * (jnp.einsum("nld,nd->nl", new, q) - p["lam"] * off) + b + e @ p["h_s_w"] + p["h_s_b"]
    reach = jax.nn.softplus(e @ p["h_d_w"] + p["h_d_b"]) * 5.0
    return fg, reach


def frames_projection(p, new):
    import jax.numpy as jnp

    mu = new.mean(-1, keepdims=True)
    v = (new - mu) / jnp.sqrt(((new - mu) ** 2).mean(-1, keepdims=True) + 1e-5)
    return (v * p["h_f_ln_g"] + p["h_f_ln_b"]) @ p["h_f_w"]


def head_loss(p, new, t, mask, q, off, inside, start, end, heads: int, negatives: int, key):
    """Foreground of the description's frames, against the rest of its video and against other videos, and
    the reach of the frames inside the moment to its two ends (L1 and generalised IoU, as in Moment-DETR)."""
    import jax
    import jax.numpy as jnp

    n = q.shape[0]
    u = frames_projection(p, new)
    fg, reach = head(p, new, t, mask, q, off, heads, u)
    pos = jnp.where(inside, 1.0, 0.0)
    frames = jnp.sum(jnp.where(mask, jax.nn.softplus(fg) - pos * fg, 0.0)) / jnp.sum(mask)  # binary cross-entropy
    # other videos, as many per description: their frames are all background for it
    shift = jax.random.randint(key, (negatives,), 1, n)
    others = [(jnp.arange(n) + s) % n for s in shift]
    neg_fg = jnp.stack([head(p, new[o], t[o], mask[o], q, off[o], heads, u[o])[0] for o in others], 1)  # (n, K, L)
    neg_best = jax.nn.logsumexp(jnp.where(mask[jnp.stack(others, 1)], neg_fg, -1e9), -1)
    own_best = jax.nn.logsumexp(jnp.where(mask, fg, -1e9), -1)
    rank = jnp.mean(jax.nn.softplus(-own_best)) + jnp.mean(jax.nn.softplus(neg_best))
    mid = t + 0.5
    lo, hi = mid - reach[..., 0], mid + reach[..., 1]
    inter = jnp.maximum(0.0, jnp.minimum(hi, end[:, None]) - jnp.maximum(lo, start[:, None]))
    union = (hi - lo) + (end - start)[:, None] - inter
    hull = jnp.maximum(hi, end[:, None]) - jnp.minimum(lo, start[:, None])
    giou = 1 - inter / jnp.maximum(union, 1e-6) + (hull - union) / jnp.maximum(hull, 1e-6)  # 1 - GIoU
    l1 = (jnp.abs(lo - start[:, None]) + jnp.abs(hi - end[:, None])) / 10.0
    bounds = jnp.sum((giou + l1) * pos) / jnp.maximum(jnp.sum(pos), 1.0)
    return frames + rank + bounds, (frames, rank, bounds)


def bank_offsets(new, bank, beta):
    """(B, L, 768) frames, (K, 768) bank descriptions -> (B, L): whenframe.bank.offsets, in JAX."""
    import jax
    import jax.numpy as jnp

    return (jax.nn.logsumexp(beta * (new @ bank.T), axis=-1) - jnp.log(bank.shape[0])) / beta


def distillation(z, teacher):
    """The teacher's losses (seventh round): Kullback-Leibler divergences from So400m's distributions to the model's
    (knowledge distillation, Hinton et al., 2015; for text-video retrieval, TeachCLIP, Tian et al., CVPR 2024), both
    scored as the search scores, over the frames the teacher saw: each description's distribution over the batch's
    videos, by their smooth best frames, and over the frames of its own video. z: the model's (V, Q, L) logits."""
    import jax.numpy as jnp

    tx, seen, tq, valid, tbank = teacher
    off = bank_offsets(tx, tbank, TEACHER_BETA)
    zt = TEACHER_SCALE * (jnp.einsum("vld,qd->vql", tx, tq) - TEACHER_LAM * off[:, None, :])
    return taught_losses(z, zt, seen, valid)


def taught_losses(z, zt, seen, valid):
    """The two divergences, from the teacher's (V, Q, L) logits zt to the model's z, over the frames seen."""
    import jax
    import jax.numpy as jnp

    zt = jax.lax.stop_gradient(jnp.where(seen[:, None, :], zt, -1e9))
    zs = jnp.where(seen[:, None, :], z, -1e9)

    def kl(a, b, axis):  # from softmax(a) to softmax(b), along the axis
        return jnp.sum(jax.nn.softmax(a, axis) * (jax.nn.log_softmax(a, axis) - jax.nn.log_softmax(b, axis)), axis)

    only = valid[:, None]  # the videos the teacher saw, for every description
    best_t = jnp.where(only, jax.nn.logsumexp(zt, -1), -1e9)
    best_s = jnp.where(only, jax.nn.logsumexp(zs, -1), -1e9)
    between = kl(best_t, best_s, 0)  # (Q,)
    within = kl(jnp.diagonal(zt, axis1=0, axis2=1).T, jnp.diagonal(zs, axis1=0, axis2=1).T, -1)
    n = jnp.maximum(jnp.sum(valid), 1)
    return jnp.sum(jnp.where(valid, between, 0.0)) / n, jnp.sum(jnp.where(valid, within, 0.0)) / n


def loss(p, batch, layers, heads, key, cfg):
    import jax
    import jax.numpy as jnp

    x, t, mask, q, inside, start, end, bank = batch[:8]
    key, sub = jax.random.split(key)
    new = forward(p, x, t, mask, layers, heads, key, cfg["dropout"])
    off = bank_offsets(new, bank, p["beta"])  # (B, L), from a part of the bank drawn for the batch
    a = jnp.exp(p["scale"])
    # every video's frames against every description, as the search scores them: bank-corrected similarity
    z = a * (jnp.einsum("vld,qd->vql", new, q) - p["lam"] * off[:, None, :])
    z = jnp.where(mask[:, None, :], z, -1e9)
    best = jax.nn.logsumexp(z, axis=-1)  # (V, Q): a smooth best frame of each video, for each description
    if cfg["between_loss"] == "sigmoid":
        # SigLIP's own pretraining loss, every pair of the batch, on the raw best-frame logits with its scale and
        # bias: fine-tuned as it was pretrained (FLYP, Goyal et al., 2023)
        raw = jnp.where(mask[:, None, :], a * jnp.einsum("vld,qd->vql", new, q) + p["bias"], -1e9)
        y = 2 * jnp.eye(q.shape[0]) - 1
        between = jnp.sum(jax.nn.softplus(-y * jax.nn.logsumexp(raw, axis=-1))) / q.shape[0]
    else:
        # each description's own video, among the batch's (InfoNCE, as CLIP4Clip's): the corpus search's ranking
        between = jnp.mean(jax.nn.logsumexp(best, axis=0) - jnp.diagonal(best))
    own = jnp.diagonal(z, axis1=0, axis2=1).T  # (n, L): each description against its own video
    within = jnp.mean(jax.nn.logsumexp(own, axis=-1) - jax.nn.logsumexp(jnp.where(inside, own, -1e9), axis=-1))
    leash = jnp.sum((1 - jnp.sum(new * x, -1)) * mask) / jnp.sum(mask)
    total = cfg["between"] * between + cfg["within"] * within + cfg["leash"] * leash
    zero = jnp.float32(0.0)
    taught = (zero, zero)
    if cfg["distil"]:  # the teacher's frames and descriptions follow the batch's own; the fusion's, its logits
        taught = taught_losses(z, *batch[8:]) if cfg["fusion"] else distillation(z, batch[8:])
        total = total + cfg["distil"] * (taught[0] + taught[1])
    if not cfg["head"]:  # the adapter alone
        return total, (between, within, leash, zero, zero, zero, *taught)
    sg = jax.lax.stop_gradient  # the head learns from the adapter's output; its losses do not reshape it
    found, parts = head_loss(p, sg(new), t, mask, q, sg(off), inside, start, end, heads, cfg["negatives"], sub)
    return total + cfg["head"] * found, (between, within, leash, *parts, *taught)


# ---------------------------------------------------------------- data
def licensed(licences: tuple[str, ...]) -> set[str]:
    """The Flickr ids of DiDeMo's videos under one of these licences (scripts/licences.py)."""
    found = json.loads(LICENCES.read_text())
    return {i for i, v in found.items() if v["licence"] in licences}


class Videos:
    """Frames of the training videos and their descriptions, in batches.

    extra: the collections and sets of descriptions besides DiDeMo's (COLLECTIONS; "tempo" for TEMPO-HL's).
    mix: "videos", a batch's videos drawn alike (fifth and sixth rounds); "sqrt", each item's collection drawn with
    probability proportional to the square root of its number of descriptions, then one of them (seventh).
    teacher: the collections whose frames the teacher embedded, for the teacher's losses.
    share: with a library to learn (eighth round, COLLECTIONS["library"]), its share of each batch's items; 1, the
    library alone.
    licences: DiDeMo's videos under these Creative Commons licences only (results/didemo_licences.json), e.g.
    ("by", "by-sa") for the open models."""

    def __init__(self, seed: int, bank: np.ndarray, bank_sample: int, extra: tuple[str, ...] = (),
                 mix: str = "videos", teacher: tuple[str, ...] = (), share: float | None = None,
                 fusion: str = "", fusion_weight: float = 0.75, fusion_encoder: str = FUSION_B,
                 licences: tuple[str, ...] = ()):  # fmt: skip
        self.bank, self.bank_sample, self.mix = bank.astype(np.float32), bank_sample, mix
        names = ["didemo"] + [c for c in COLLECTIONS if c in extra and c not in ("didemo", "library")]
        if share is not None:
            names = ["library"] if share >= 1.0 else names + ["library"]
        zs = [np.load(CACHE / f"{frames_file(COLLECTIONS[c][0])}.npz") for c in names]
        self.names = [n for z in zs for n in z["names"].tolist()]
        self.emb = np.concatenate([z["emb"] for z in zs])
        self.times, self.keep = np.concatenate([z["times"] for z in zs]), np.concatenate([z["keep"] for z in zs])
        self.counts = np.concatenate([z["counts"] for z in zs])
        self.starts = np.concatenate([[0], np.cumsum(self.counts)[:-1]])
        self.durations = np.concatenate([z["durations"] for z in zs])
        sets = [(i, s) for i, c in enumerate(names) for j, s in enumerate(COLLECTIONS[c][1]) if j == 0 or s in extra]
        first_video = np.cumsum([0] + [len(z["names"]) for z in zs])
        index = [{n: first_video[i] + k for k, n in enumerate(z["names"].tolist())} for i, z in enumerate(zs)]
        if licences and names[0] == "didemo":  # DiDeMo's and TEMPO-HL's descriptions of the videos so licensed only
            allowed = licensed(licences)
            index[0] = {n: v for n, v in index[0].items() if n.split("_")[1] in allowed}
        self.text = np.concatenate([np.load(CACHE / text_file(s)) for _, s in sets])
        self.queries, self.collection = [], []
        for i, s in sets:
            qs = json.loads((CACHE / f"{s}_queries.json").read_text())
            self.queries += qs
            self.collection += [i] * len(qs)
        self.by_video: dict[int, list[int]] = {}
        for qi, q in enumerate(self.queries):
            v = index[self.collection[qi]].get(q["video"])
            if v is not None:  # the others' videos were not embedded (yet, or could not be read)
                self.by_video.setdefault(int(v), []).append(qi)
        self.videos = sorted(self.by_video)
        self.video_of = {qi: v for v, qis in self.by_video.items() for qi in qis}
        found = [qi for qis in self.by_video.values() for qi in qis]
        self.of_collection = [[qi for qi in found if self.collection[qi] == i] for i in range(len(names))]
        size = np.array([len(c) for c in self.of_collection], dtype=np.float64)
        self.weights = list(np.sqrt(size) / np.sqrt(size).sum())
        if share is not None and share < 1.0:  # the library's share, the others' as they were mixed, scaled
            others = np.sqrt(size[:-1]) / np.sqrt(size[:-1]).sum()
            self.weights = [*(float(w) * (1.0 - share) for w in others), share]
        self.mixed = {c: (int(n), float(w)) for c, n, w in zip(names, size, self.weights, strict=True)}
        self.teacher_emb = None
        if teacher:
            self.load_teacher(names, zs, sets, first_frame=np.cumsum([0] + [len(z["times"]) for z in zs]),
                              teacher=teacher)  # fmt: skip
        self.fusion = None
        if fusion:
            self.load_fusion(names, sets, fusion, fusion_weight, fusion_encoder)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

    def load_fusion(self, names, sets, tag: str, weight: float, encoder: str = FUSION_B) -> None:
        """The eleventh round's teacher, read from disk as batches need it: each frame through v3 and through v4,
        each one's bank offset, and the descriptions as PE core B/16's text tower embedded them. For a model of
        another encoder's frames (thirteenth round), the teacher read SigLIP 2 base's frames at the same instants,
        and the descriptions as SigLIP 2 base's text tower embedded them, which v3 reads. With another second
        encoder (sixteenth round: PE core L/14, through v6), the descriptions as its text tower embedded them, and
        its bank's strength as the tool gives it to that encoder."""
        from whenframe.encoder import MODELS

        parts, first = [], 0
        for c in names:
            stem_ = CACHE / f"{COLLECTIONS[c][0]}_teacher_{tag}"  # named after SigLIP 2 base's frames, which v3 read
            a, b = (np.load(f"{stem_}_{x}.npy", mmap_mode="r") for x in ("a", "b"))
            off = np.load(f"{stem_}_off.npy")
            assert len(a) == len(b) == len(off), stem_
            parts.append((first, a, b, off))
            first += len(a)
        assert first == len(self.times), "the teacher's frames are the collections' frames, in their order"
        own = ENCODER == "siglip2-base"
        if own:
            assert parts[0][1].shape[1] == self.emb.shape[1], "the teacher's first model reads the model's own frames"
        else:
            base = [np.load(CACHE / f"{COLLECTIONS[c][0]}.npz") for c in names]
            assert np.array_equal(np.concatenate([z["times"] for z in base]), self.times), "the same instants"
            assert np.array_equal(np.concatenate([z["counts"] for z in base]), self.counts), "the same videos"
        self.fusion_parts, self.fusion_first = parts, np.array([p[0] for p in parts])
        self.fusion_text = np.concatenate([np.load(CACHE / f"{s}_text_{encoder}.npy") for _, s in sets])
        assert len(self.fusion_text) == len(self.text), "PE's embeddings of the same descriptions"
        self.fusion_text_a = None if own else np.concatenate([np.load(CACHE / f"{s}_text.npy") for _, s in sets])
        assert own or len(self.fusion_text_a) == len(self.text), "SigLIP 2's embeddings of the same descriptions"
        self.fusion, self.fusion_weight = tag, weight
        self.fusion_lam = (MODELS["siglip2-base"].bank_lambda, MODELS[encoder].bank_lambda)  # (1, 1) for v3 and v4

    def fusion_logits(self, ta, tb, off, q, qb, mask) -> np.ndarray:
        """(V, Q, L): the fusion's scores of the batch's frames for its descriptions, as the tenth round fused them
        (scripts/compare.py, fused): each model's scores corrected by its bank, standardised per description over the
        batch's frames, added with PE's weight, put back on v3's spread, times SigLIP 2's logit scale: the teacher's
        own, whichever encoder's frames the model is trained on."""
        m = mask[:, None, :]
        n = float(m.sum())

        def standardised(c):
            mean = (c * m).sum(axis=(0, 2)) / n
            spread = np.sqrt(np.maximum((((c - mean[None, :, None]) ** 2) * m).sum(axis=(0, 2)) / n, 1e-12))
            return (c - mean[None, :, None]) / spread[None, :, None], spread

        za, spread = standardised(np.einsum("vld,qd->vql", ta, q) - self.fusion_lam[0] * off[:, None, :, 0])
        zb, _ = standardised(np.einsum("vld,qd->vql", tb, qb) - self.fusion_lam[1] * off[:, None, :, 1])
        z, _ = standardised(za + self.fusion_weight * zb)
        return (SCALES["siglip2-base"][0] * spread[None, :, None] * z).astype(np.float32)

    def load_teacher(self, names, zs, sets, first_frame, teacher) -> None:
        """So400m's embeddings of the frames it saw, each frame's row among them (-1: unseen), and of the
        descriptions (zero, and not counted, where the teacher did not read them)."""
        self.teacher_index = np.full(len(self.times), -1, np.int64)
        chunks, n = [], 0
        for i, c in enumerate(names):
            if c not in teacher:
                continue
            z = zs[i] if COLLECTIONS[c][2] is None else np.load(CACHE / f"{COLLECTIONS[c][2]}.npz")
            rows = first_frame[i] + z["teacher_rows"]
            self.teacher_index[rows] = n + np.arange(len(rows))
            chunks.append(z["teacher"])
            n += len(rows)
        self.teacher_emb = np.concatenate(chunks)
        texts, ok = [], []
        for i, s in sets:
            path = CACHE / f"{s}_text_so400m.npy"
            count = len(json.loads((CACHE / f"{s}_queries.json").read_text()))
            if names[i] in teacher and path.exists():
                texts.append(np.load(path))
                ok.append(np.ones(count, bool))
            else:
                texts.append(np.zeros((count, self.teacher_emb.shape[1]), np.float16))
                ok.append(np.zeros(count, bool))
        self.teacher_text, self.teacher_read = np.concatenate(texts), np.concatenate(ok)
        self.teacher_bank = np.load(TEACHER_BANK).astype(np.float32)
        assert len(self.teacher_bank) == len(self.bank), "the teacher's bank holds the same descriptions"

    def draw(self, n: int) -> list[tuple[int, int]]:
        """n (video, description) pairs, by the mixing weights, no video twice."""
        out, seen = [], set()
        while len(out) < n:
            c = self.rng.choices(range(len(self.weights)), weights=self.weights)[0]
            qi = self.rng.choice(self.of_collection[c])
            v = self.video_of[qi]
            if v not in seen:
                seen.add(v)
                out.append((v, qi))
        return out

    def moment(self, qi: int, v: int) -> tuple[float, float]:
        q = self.queries[qi]
        if "seconds" in q:  # Charades-STA, YouCook2: the moment's start and end, in seconds
            a, b = q["seconds"]
            return float(a), min(float(b), max(float(self.durations[v]), float(a) + 1.0))
        times = q["times"]
        if times is None:  # a description of the whole clip
            return 0.0, max(float(self.durations[v]), 1.0)
        if self.rng.random() < 0.5:
            a, b = self.rng.choice(times)  # one annotator's
        else:
            (a, b), _ = Counter(map(tuple, times)).most_common(1)[0]
        return a * SEGMENT, min((b + 1) * SEGMENT, max(float(self.durations[v]), a * SEGMENT + 1.0))

    def batch(self, n: int, length: int = temporal.WINDOW):
        pairs = self.draw(n) if self.mix == "sqrt" else None
        vids = self.rng.sample(self.videos, n) if pairs is None else [v for v, _ in pairs]
        dim = self.emb.shape[1]
        x = np.zeros((n, length, dim), np.float32)
        t = np.zeros((n, length), np.float32)
        mask = np.zeros((n, length), bool)
        inside = np.zeros((n, length), bool)
        q = np.zeros((n, dim), np.float32)
        ends = np.zeros((n, 2), np.float32)
        taught = self.teacher_emb is not None
        if taught:
            width = self.teacher_emb.shape[1]
            tx, seen = np.zeros((n, length, width), np.float32), np.zeros((n, length), bool)
            tq, valid = np.zeros((n, width), np.float32), np.zeros(n, bool)
        fused = self.fusion is not None
        if fused:  # v3's width, which is the model's own unless it reads another encoder's frames, and v4's
            wa, wb = self.fusion_parts[0][1].shape[1], self.fusion_parts[0][2].shape[1]
            ta, tb = np.zeros((n, length, wa), np.float32), np.zeros((n, length, wb), np.float32)
            toff, tqb = np.zeros((n, length, 2), np.float32), np.zeros((n, wb), np.float32)
            tqa = np.zeros((n, wa), np.float32)
        for i, v in enumerate(vids):
            s, c = int(self.starts[v]), int(self.counts[v])
            rows = np.arange(s, s + c)
            if self.rng.random() < 0.5:  # as the tool indexes: repeats skipped
                rows = rows[self.keep[s : s + c]]
            if self.rng.random() < 0.3:  # and fewer frames still, sometimes
                rows = rows[np.sort(self.rng.sample(range(len(rows)), max(1, int(len(rows) * 0.7))))]
            qi = self.rng.choice(self.by_video[v]) if pairs is None else pairs[i][1]
            a, b = self.moment(qi, v)
            tt = self.times[rows].astype(np.float32)
            inn = (tt + 0.5 >= a) & (tt + 0.5 < b)
            if len(rows) > length and "seconds" in self.queries[qi]:
                # a long video (YouCook2): `length` frames around one frame of the moment, placed at random
                anchor = int(self.rng.choice(np.flatnonzero(inn))) if inn.any() else self.rng.randrange(len(rows))
                lo = self.rng.randint(max(0, anchor - length + 1), min(anchor, len(rows) - length))
                rows, tt, inn = rows[lo : lo + length], tt[lo : lo + length], inn[lo : lo + length]
            elif inn.any() and self.rng.random() < 0.5:
                # a window that starts or ends elsewhere than the video, as in a long video: no frame of the
                # moment is cut, so what is learnt of a moment's ends is not where DiDeMo's videos start
                first, last = np.flatnonzero(inn)[[0, -1]]
                lo = self.rng.randint(0, min(int(first), 8))
                hi = len(rows) - self.rng.randint(0, min(len(rows) - 1 - int(last), 8))
                rows, tt, inn = rows[lo:hi], tt[lo:hi], inn[lo:hi]
            rows, tt, inn = rows[:length], tt[:length], inn[:length]
            if not inn.any():  # the moment's frames were all dropped: keep the nearest one
                inn[np.argmin(np.abs(tt + 0.5 - (a + b) / 2))] = True
            k = len(rows)
            x[i, :k], t[i, :k], mask[i, :k], inside[i, :k] = self.emb[rows], tt, True, inn
            q[i] = self.text[qi]
            ends[i] = a, b
            if taught and self.teacher_read[qi]:
                row = self.teacher_index[rows]
                if (row >= 0).any():
                    tx[i, :k][row >= 0] = self.teacher_emb[row[row >= 0]]
                    seen[i, :k], tq[i], valid[i] = row >= 0, self.teacher_text[qi], True
            if fused:  # a video's frames are all in one collection's files
                first, a, b, off = self.fusion_parts[int(np.searchsorted(self.fusion_first, rows[0], "right")) - 1]
                local = rows - first
                ta[i, :k], tb[i, :k], toff[i, :k], tqb[i] = a[local], b[local], off[local], self.fusion_text[qi]
                tqa[i] = q[i] if self.fusion_text_a is None else self.fusion_text_a[qi]
        drawn = self.np_rng.choice(len(self.bank), self.bank_sample, replace=False)
        out = (x, t, mask, q, inside, ends[:, 0], ends[:, 1], self.bank[drawn])
        if fused:  # the teacher's logits, every frame seen, every description taught
            return out + (self.fusion_logits(ta, tb, toff, tqa, tqb, mask), mask.copy(), np.ones(n, bool))
        return out + ((tx, seen, tq, valid, self.teacher_bank[drawn]) if taught else ())


# ---------------------------------------------------------------- checking on the tuning videos
class DiDeMo:
    """DiDeMo's videos of one split as the tool indexes them (OpenVINO, repeats skipped), and the default search:
    the 500 tuning videos ("train"), or the test videos."""

    def __init__(self, args, split: str = "train"):
        import didemo

        frozen, self.queries, _ = didemo.load(split, args.annotations if split == "train" else args.test_annotations)
        tuned = json.loads((ROOT / "results" / "didemo_tuned.json").read_text())
        self.method = tuned["default"]
        self.params = tuned[self.method]["params"]
        if ENCODER == "siglip2-base":
            frozen.bank = didemo.bank(args)
            self.text = didemo.text_embeddings(self.queries, split, args.model_dir)
            ov = np.load(didemo.CACHE / f"didemo_{split}{didemo.suffix(didemo.MAIN, 'openvino')}.npz")
        else:  # the same frames and descriptions as scripts/compare.py searches them with the encoder
            from whenframe.encoder import MODELS

            frozen.bank = np.load(CACHE / f"didemo_bank_text_{ENCODER}.npy").astype(np.float32)
            self.text = np.load(CACHE / f"didemo_{split}_text_compare_{ENCODER}.npy").astype(np.float32)
            ov = np.load(CACHE / f"didemo_{split}_{frames_of()}_openvino.npz")
            self.params = {**self.params, "beta": MODELS[ENCODER].bank_beta, "lam": MODELS[ENCODER].bank_lambda}
        base = replace(frozen, emb=ov["emb"][ov["times"] < didemo.SECONDS].astype(np.float32), _offsets={})
        self.kept = base.only_kept()

    def adapted(self, p: dict) -> np.ndarray:
        return adapt(p, self.kept.emb, self.kept.times, self.kept.starts, self.kept.counts)

    def score(self, p: dict | None, with_head: bool = True) -> dict:
        from benchmark import run

        emb = None if p is None else self.adapted(p)
        f = self.kept if p is None else replace(self.kept, emb=emb, _offsets={})
        r = run(f, self.queries, self.text, self.method, self.params)
        out = {"R@5": r["corpus"]["R@5 IoU>=0.5"], "R@1": r["corpus"]["R@1 IoU>=0.5"], "video_R@5": r["video"]["R@5"],
               "single_R1@0.5": r["single"]["R1 IoU>=0.5"]}  # fmt: skip
        if p is not None and with_head:
            h = search_with_head(p, self.kept, self.queries, self.text, self.kept.bank, emb=emb)
            w = search_with_head(p, self.kept, self.queries, self.text, self.kept.bank, emb=emb, place="windows")
            out |= {"head_R@5": h["corpus"]["R@5 IoU>=0.5"], "head_R@1": h["corpus"]["R@1 IoU>=0.5"],
                    "head_single_R1@0.5": h["single"]["R1 IoU>=0.5"], "rescored_R@5": w["corpus"]["R@5 IoU>=0.5"],
                    "rescored_single_R1@0.5": w["single"]["R1 IoU>=0.5"]}  # fmt: skip
        return out


class Charades:
    """Charades-STA's 500 held-out training videos (seventh round), searched as its test: every frame, the moment
    placed in the given video with DiDeMo's parameters; R1 at IoU >= 0.5."""

    def __init__(self, bank: np.ndarray, method: str, params: dict):
        from benchmark import Frozen

        z = np.load(CACHE / "charades_tuning_openvino.npz")
        names = z["names"].tolist()
        self.f = Frozen(names=names, emb=z["emb"].astype(np.float32), times=z["times"], starts=z["starts"],
                        counts=z["counts"], durations=z["durations"].astype(np.float64), keep=z["keep"],
                        cuts=[[] for _ in names])  # fmt: skip
        self.f.bank = bank
        index = {n: i for i, n in enumerate(names)}
        found = [(i, q) for i, q in enumerate(json.loads((CACHE / "charades_tuning_queries.json").read_text()))
                 if q["video"] in index]  # fmt: skip
        durations = {n: float(d) for n, d in zip(names, z["durations"], strict=True)}
        self.queries = [{"text": q["text"], "video": index[q["video"]],
                         "moment": (max(0.0, q["seconds"][0]), min(q["seconds"][1], durations[q["video"]]))}
                        for _, q in found]  # fmt: skip
        self.text = np.load(CACHE / "charades_tuning_text.npy").astype(np.float32)[[i for i, _ in found]]
        if ENCODER != "siglip2-base":  # the same frames and descriptions, as scripts/compare.py embedded them
            e = np.load(CACHE / f"charades_tuning_{frames_of()}_openvino.npz")
            assert np.array_equal(e["times"], self.f.times), "not the same frames"
            self.f.emb = e["emb"].astype(np.float32)
            self.text = np.load(CACHE / f"charades_tuning_text_compare_{ENCODER}.npy").astype(np.float32)
            assert len(self.text) == len(self.queries), "not the same descriptions"
        self.method, self.params = method, params

    def score(self, p: dict | None) -> float:
        from benchmark import run

        f = self.f
        if p is not None:
            f = replace(f, emb=adapt(p, f.emb, f.times, f.starts, f.counts), _offsets={})
        return run(f, self.queries, self.text, self.method, self.params)["single"]["R1 IoU>=0.5"]


# ---------------------------------------------------------------- the head in numpy, as the search would run it
# Tried in the fifth round and not kept (docs/PROTOCOL.md): neither its moments nor its scores did better on the
# tuning videos than the default search's windows on the adapter's frames.
def numpy_head(p: dict, x: np.ndarray, t: np.ndarray, q: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """At search time, for one description q and the adapted frames of one video (one window), with their
    query-bank offsets: each frame's foreground logit (SigLIP 2's logit of the bank-corrected similarity, as the
    search scores frames, plus the head's correction) and how far the moment reaches before and after the
    frame's middle, in seconds."""
    n = len(x)
    fg, reach = numpy_head_batch(p, x[None], np.asarray(t, dtype=np.float64)[None], np.ones((1, n), bool), q, off[None])
    return fg[0], reach[0]


def numpy_frames_projection(p: dict, x: np.ndarray) -> np.ndarray:
    """The part of the head that does not depend on the description: computed once for a library's frames."""
    return temporal.layer_norm(x, p["h_f_ln_g"], p["h_f_ln_b"]) @ p["h_f_w"]


def numpy_head_batch(p: dict, x: np.ndarray, t: np.ndarray, mask: np.ndarray, q: np.ndarray, off: np.ndarray,
               u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """numpy_head() for N windows of at most WINDOW frames at once: (N, L, D) frames, (N, L) times and which frames
    are real, (D,) the description, (N, L) offsets; u: frames_projection(x), when already known."""
    u = numpy_frames_projection(p, x) if u is None else u
    c = q @ p["h_q_w"] + p["h_q_b"]
    rel = (t - t[:, :1])[..., None] * (2 * np.pi / np.array(temporal.PERIODS))
    tf = np.concatenate([np.sin(rel), np.cos(rel)], axis=-1).astype(np.float32)
    e = temporal.gelu((u * c) @ p["h_m_w"] + p["h_m_b"]) + tf @ p["h_time_w"]
    n, length, h = e.shape
    heads = p["heads"]
    k = temporal.layer_norm(e, p["h_ln1_g"], p["h_ln1_b"]) @ p["h_qkv_w"] + p["h_qkv_b"]
    qs, ks, vs = (k[..., j * h : (j + 1) * h].reshape(n, length, heads, h // heads).transpose(0, 2, 1, 3)
                  for j in range(3))  # fmt: skip
    att = np.where(mask[:, None, None, :], qs @ ks.transpose(0, 1, 3, 2) / np.sqrt(h // heads), -np.inf)
    att = np.exp(att - att.max(-1, keepdims=True))
    att /= att.sum(-1, keepdims=True)
    e = e + (att @ vs).transpose(0, 2, 1, 3).reshape(n, length, h) @ p["h_out_w"] + p["h_out_b"]
    e = temporal.layer_norm(e, p["h_ln2_g"], p["h_ln2_b"])
    fg = np.exp(p["scale"]) * (np.einsum("nld,d->nl", x, q) - p["lam"] * off) + p["bias"] + e @ p["h_s_w"] + p["h_s_b"]
    reach = np.logaddexp(0.0, e @ p["h_d_w"] + p["h_d_b"]) * 5.0
    return fg.astype(np.float32), reach.astype(np.float32)


def numpy_head_video(p: dict, x: np.ndarray, t: np.ndarray, q: np.ndarray, off: np.ndarray):
    """numpy_head() over a whole video, window by window as apply(), the windows' outputs blended."""
    n = len(x)
    fg, reach, weight = np.zeros(n, np.float32), np.zeros((n, 2), np.float32), np.zeros(n, np.float32)
    for s, e, w in temporal.windows(n):
        f, r = numpy_head(p, x[s:e], np.asarray(t[s:e], dtype=np.float64), q, off[s:e])
        fg[s:e] += w * f
        reach[s:e] += w[:, None] * r
        weight[s:e] += w
    return fg / weight, reach / weight[:, None]


def numpy_moments(fg: np.ndarray, reach: np.ndarray, t: np.ndarray, duration: float, count: int = 3):
    """Up to `count` moments (start, end, frame index), best foreground first; a frame inside a moment
    already taken starts no other."""
    out = []
    mid = np.asarray(t, dtype=np.float64) + 0.5
    for i in np.argsort(-fg):
        if any(a <= mid[i] <= b for a, b, _ in out):
            continue
        a = max(0.0, mid[i] - float(reach[i, 0]))
        b = min(float(duration), mid[i] + float(reach[i, 1])) if duration else mid[i] + float(reach[i, 1])
        out.append((a, max(b, a + 0.5), int(i)))
        if len(out) == count:
            break
    return out


def search_with_head(
    p: dict,
    f,
    queries: list,
    text: np.ndarray,
    bank: np.ndarray,
    emb: np.ndarray | None = None,
    count: int = 3,
    per_query: bool = False,
    place: str = "reach",
) -> dict:
    """The whole search with the model, as the tool runs it: adapted frames, the query bank, the 64 best
    videos shortlisted, the head scoring their frames for the description (whenframe.temporal, numpy), up to
    `count` moments in each, all moments ranked by the head's logit. Moments as the head places them
    (place="reach"), or 10-second windows around its best frames, as the default search places them
    (place="windows"). Metrics as benchmark.run's."""
    from benchmark import CORPUS_KS, SHORTLIST, iou

    from whenframe.bank import offsets as numpy_offsets
    from whenframe.moments import windows

    if emb is None:
        emb = adapt(p, f.emb, f.times, f.starts, f.counts)
    off = numpy_offsets(emb, bank, float(p["beta"]))
    lam = float(p["lam"])
    hits = {(k, th): 0 for k in CORPUS_KS for th in (0.5, 0.7)}
    video_hits = dict.fromkeys(CORPUS_KS, 0)
    single, found = [], []
    # videos of one window, padded together, so that a description's shortlist goes through the head at once
    nv, w = len(f.starts), temporal.WINDOW
    short = f.counts <= w
    X, T = np.zeros((nv, w, emb.shape[1]), np.float32), np.zeros((nv, w))
    M, OFF = np.zeros((nv, w), bool), np.zeros((nv, w), np.float32)
    for v in np.flatnonzero(short):
        s, c = int(f.starts[v]), int(f.counts[v])
        X[v, :c], T[v, :c], M[v, :c], OFF[v, :c] = emb[s : s + c], f.times[s : s + c], True, off[s : s + c]
    U = numpy_frames_projection(p, X)

    def scored(vids: np.ndarray, q: np.ndarray) -> dict:
        out = {}
        one = vids[short[vids]]
        if len(one):
            fg, reach = numpy_head_batch(p, X[one], T[one], M[one], q, OFF[one], U[one])
            for j, v in enumerate(one):
                c = int(f.counts[v])
                out[int(v)] = fg[j, :c], reach[j, :c]
        for v in vids[~short[vids]]:
            s, c = int(f.starts[v]), int(f.counts[v])
            out[int(v)] = numpy_head_video(p, emb[s : s + c], f.times[s : s + c], q, off[s : s + c])
        return out

    def placed(v: int, fg: np.ndarray, reach: np.ndarray, n: int):
        t = f.times[int(f.starts[v]) : int(f.starts[v]) + int(f.counts[v])]
        if place == "windows":
            ws = windows(t.astype(np.float64), fg.astype(np.float64), float(f.durations[v]), 10.0, n)
            return [(x.start, x.end, x.peak) for x in ws]
        return [(lo, hi, float(fg[i])) for lo, hi, i in numpy_moments(fg, reach, t, float(f.durations[v]), n)]

    for qi, query in enumerate(queries):
        q = text[qi]
        best = np.maximum.reduceat(emb @ q - lam * off, f.starts)
        shortlist = np.argsort(-best)[:SHORTLIST]
        heads = scored(np.unique(np.concatenate([shortlist, [query["video"]]])), q)
        ranked = [(int(v), *m) for v in shortlist for m in placed(int(v), *heads[int(v)], count)]
        ranked.sort(key=lambda m: -m[3])
        ranked = ranked[: max(CORPUS_KS)]
        first_ok = {th: None for th in (0.5, 0.7)}
        for r, (v, lo, hi, _) in enumerate(ranked):
            if v == query["video"]:
                o = iou((lo, hi), query["moment"])
                for th in (0.5, 0.7):
                    if first_ok[th] is None and o >= th:
                        first_ok[th] = r
        for th, r in first_ok.items():
            for k in CORPUS_KS:
                hits[(k, th)] += r is not None and r < k
        found.append(first_ok[0.5] is not None and first_ok[0.5] < 5)
        order = list(dict.fromkeys(v for v, *_ in ranked))
        rank_v = order.index(query["video"]) if query["video"] in order else None
        for k in CORPUS_KS:
            video_hits[k] += rank_v is not None and rank_v < k
        top = placed(query["video"], *heads[int(query["video"])], 1)
        single.append(iou(top[0][:2], query["moment"]) if top else 0.0)
    n, single = len(queries), np.array(single)
    out = {"corpus": {f"R@{k} IoU>={th}": hits[(k, th)] / n for k in CORPUS_KS for th in (0.5, 0.7)},
           "video": {f"R@{k}": video_hits[k] / n for k in CORPUS_KS},
           "single": {"R1 IoU>=0.5": float((single >= 0.5).mean()), "R1 IoU>=0.7": float((single >= 0.7).mean()),
                      "mIoU": float(single.mean())}}  # fmt: skip
    return out | ({"found": found} if per_query else {})


def adapt(p: dict, emb: np.ndarray, times: np.ndarray, starts, counts) -> np.ndarray:
    """Every video's frames through the adapter."""
    out = np.empty(emb.shape, np.float32)
    for s, c in zip(starts, counts, strict=True):
        out[s : s + c] = temporal.apply(p, emb[s : s + c], times[s : s + c])
    return out


def numpy_params(p: dict, layers: int, heads: int) -> dict:
    out = {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}
    out["layers"], out["heads"] = layers, heads
    return out


def calibrated_bias(p: dict, batch) -> float:
    """The head's bias before training: halfway between the logits of the frames inside the described moments
    and those of other videos' frames, rather than SigLIP 2's own bias, far below both."""
    from whenframe.bank import offsets

    x, _, mask, q, inside, _, _, bank = batch[:8]
    a, lam, beta = float(np.exp(p["scale"])), float(p["lam"]), float(p["beta"])
    off = offsets(x.reshape(-1, x.shape[-1]), bank, beta).reshape(mask.shape)
    own = a * (np.einsum("nld,nd->nl", x, q) - lam * off) + float(p["bias"])
    other = a * (np.einsum("nld,nd->nl", np.roll(x, 1, 0), q) - lam * np.roll(off, 1, 0)) + float(p["bias"])
    return -0.5 * (float(own[inside].mean()) + float(other[np.roll(mask, 1, 0)].mean()))


def train(args) -> None:
    import jax
    import jax.numpy as jnp

    cfg = {"between": args.between, "within": args.within, "leash": args.leash, "dropout": args.dropout,
           "head": args.head, "negatives": args.negatives, "between_loss": args.between_loss,
           "distil": args.distil, "fusion": bool(args.fusion_teacher)}  # fmt: skip
    assert not args.fusion_teacher or args.distil, "--fusion-teacher is the teacher of --distil's losses"
    tuning = DiDeMo(args)
    extra = tuple(e for e in (args.extra or "").split(",") if e)
    teacher = tuple(e for e in (args.teacher or "").split(",") if e) if args.distil and not args.fusion_teacher else ()
    licences = tuple(x for x in (args.licences or "").split(",") if x)
    if licences:  # an open model: nothing learnt from videos or teachers under other terms
        assert set(extra) <= {"tempo", "finevideo"}, f"--licences: not {extra}, under other terms"
        assert not args.distil and not args.library, "--licences: no teacher, no library"
    share = None
    if args.library:  # the eighth round: a library learnt from automatic descriptions (scripts/learn.py prepare)
        COLLECTIONS["library"] = (f"learn_{args.library}_frames", (f"learn_{args.library}",), None)
        share = args.library_share
    data = Videos(args.seed, tuning.kept.bank, args.bank_sample, extra, args.mix, teacher, share,
                  args.fusion_teacher, args.fusion_weight, args.fusion_encoder, licences)  # fmt: skip
    if args.library:  # no check (a library has nothing to check against): the steps from the passes, the last kept
        args.batch = min(args.batch, len(data.videos))  # at most one description of a video in a batch
        args.steps = max(1, math.ceil(args.passes * len(data.of_collection[-1]) / (args.batch * share)))
        args.warmup, args.every = max(1, min(200, args.steps // 10)), 0
    check = args.check_charades and not args.library
    charades = Charades(tuning.kept.bank, tuning.method, tuning.params) if check else None
    key = jax.random.PRNGKey(args.seed)  # the fifth round's runs: one key for the weights and the training
    if args.init:  # going on from trained weights (results/temporal/NAME.npz)
        z = np.load(args.init)
        args.layers, args.heads, args.width = int(z["layers"]), int(z["heads"]), int(z["in_w"].shape[1])
        params = {k: jnp.asarray(z[k]) for k in z.files if k not in ("layers", "heads")}
    else:
        init_key = key if args.init_seed is None else jax.random.PRNGKey(args.init_seed)
        scale, bias = SCALES[ENCODER]
        params = jax.tree.map(jnp.asarray, init(init_key, args.width, args.layers, args.heads, dim=data.emb.shape[1],
                                                lam=tuning.params["lam"], beta=tuning.params["beta"], scale=scale,
                                                bias=bias))  # fmt: skip
        params["h_s_b"] = jnp.float32(calibrated_bias(params, data.batch(args.batch)))
    adam_m = jax.tree.map(jnp.zeros_like, params)
    adam_v = jax.tree.map(jnp.zeros_like, params)
    decayed = {k: k.endswith("_w") for k in params}
    rate = {k: 0.0 if k in FIXED else args.head_lr if k.startswith("h_") else args.lr for k in params}

    @jax.jit
    def step(params, adam_m, adam_v, batch, key, warm, i):
        (value, parts), grads = jax.value_and_grad(loss, has_aux=True)(params, batch, args.layers, args.heads, key,
                                                                         cfg)  # fmt: skip
        norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree.leaves(grads)))
        grads = jax.tree.map(lambda g: g * jnp.minimum(1.0, 1.0 / (norm + 1e-9)), grads)
        adam_m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, adam_m, grads)
        adam_v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g**2, adam_v, grads)
        c1, c2 = 1 - 0.9 ** (i + 1), 1 - 0.999 ** (i + 1)

        def update(k, p, m, v):
            lr = rate[k] * warm
            p = p - lr * (m / c1) / (jnp.sqrt(v / c2) + 1e-8)
            return p * (1 - lr * args.decay) if decayed[k] else p

        params = {k: update(k, params[k], adam_m[k], adam_v[k]) for k in params}
        return params, adam_m, adam_v, value, parts

    base = tuning.score(None) if args.every else {}
    if charades is not None:
        base["charades_R1@0.5"] = charades.score(None)
    where = (
        "annotations",
        "train_annotations",
        "model_dir",
        "test_annotations",
        "charades_annotations",
        "youcook2_annotations",
        "unav_annotations",
        "clap_dir",
        "out",
        "model",
    )  # local paths: not logged
    log = {"config": {k: v for k, v in vars(args).items() if k not in where}, "tuning_without": base, "checks": [],
           "collections": data.mixed}  # fmt: skip
    if base:
        print(f"tuning videos without the model: R@5 {100 * base['R@5']:.1f}", flush=True)
    best, best_params, best_step = -1.0, None, 0
    t0, c0 = time.time(), time.process_time()
    for i in range(args.steps):
        warm = min(1.0, (i + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * i / args.steps))
        key, sub = jax.random.split(key)
        batch = tuple(jnp.asarray(b) for b in data.batch(args.batch))
        params, adam_m, adam_v, value, parts = step(params, adam_m, adam_v, batch, sub, warm, i)
        if args.every and ((i + 1) % args.every == 0 or i + 1 == args.steps):
            p = numpy_params(jax.device_get(params), args.layers, args.heads)
            s = tuning.score(p, with_head=args.head > 0)
            if charades is not None:
                s["charades_R1@0.5"] = charades.score(p)
            names = ("between", "within", "leash", "frames", "rank", "bounds", "taught_between", "taught_within")
            losses = {k: float(v) for k, v in zip(names, parts, strict=True)}
            log["checks"].append({"step": i + 1, "loss": float(value), **losses, **s, "seconds": time.time() - t0})
            shown = ", ".join(f"{k} {100 * v:.1f}" for k, v in s.items())
            print(f"step {i + 1}: loss {float(value):.3f} ({', '.join(f'{k} {v:.3f}' for k, v in losses.items())}); "
                  f"tuning {shown}; {time.time() - t0:.0f} s", flush=True)  # fmt: skip
            score = max(s[k] for k in ("R@5", "head_R@5", "rescored_R@5") if k in s)
            if charades is not None:  # the seventh round's check: DiDeMo's and Charades-STA's tuning videos alike
                score = (s["R@5"] + s["charades_R1@0.5"]) / 2
            if score > best:
                best, best_params, best_step = score, p, i + 1
    log["seconds"], log["cpu_seconds"] = time.time() - t0, time.process_time() - c0  # every thread's CPU time
    if not args.every:  # no check: the last weights
        best_params, best_step = numpy_params(jax.device_get(params), args.layers, args.heads), args.steps
        log["final_loss"] = float(value)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{args.name}.npz", **best_params)
    log["best"] = best
    log["best_step"] = best_step
    (OUT / f"{args.name}.json").write_text(json.dumps(log, indent=1))
    if not args.every:
        print(f"{args.steps} steps of {args.batch} on {len(data.videos)} videos, {log['seconds']:.0f} s; "
              f"wrote {OUT / args.name}.npz", flush=True)  # fmt: skip
        return
    print(f"best check {100 * best:.1f} at step {best_step} (without the model: R@5 {100 * base['R@5']:.1f}); "
          f"wrote {OUT / args.name}.npz")  # fmt: skip


def versus(a, b) -> dict:
    """Descriptions found (R@5, IoU >= 0.5) by a and not by b, and the reverse, with the sign test's p."""
    from explore import sign_test

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    win, loss = int((a & ~b).sum()), int((~a & b).sum())
    return {"wins": win, "losses": loss, "p": sign_test(win, loss)}


def evaluate(args) -> None:
    """Fifth round, run once (docs/PROTOCOL.md): the model against SigLIP 2 as it is, on DiDeMo's test videos,
    then on Charades-STA's, YouCook2's and UnAV-100's, each searched as in its own round."""
    from argparse import Namespace

    import charades
    import unav
    import youcook2
    from benchmark import frame_scores, run

    p = temporal.load(Path(args.model))
    res = {"model": str(Path(args.model).relative_to(ROOT)) if Path(args.model).is_relative_to(ROOT) else args.model}

    def two(f, queries, text, method, params):
        """The default search on SigLIP 2's frames and on the adapter's, and which descriptions each finds (R@5)."""
        emb = adapt(p, f.emb, f.times, f.starts, f.counts)
        out = {
            "without": run(f, queries, text, method, params, per_query=True),
            "adapter": run(replace(f, emb=emb, _offsets={}), queries, text, method, params, per_query=True),
        }
        found = {k: v.pop("found") for k, v in out.items()}
        for v in out.values():
            v.pop("params", None)
        out["adapter_vs_without"] = versus(found["adapter"], found["without"])
        return out

    def show(name, r):
        print(f"{name}: R@5 {100 * r['without']['corpus']['R@5 IoU>=0.5']:.1f} without the model, "
              f"{100 * r['adapter']['corpus']['R@5 IoU>=0.5']:.1f} with it; single R1 "
              f"{100 * r['without']['single']['R1 IoU>=0.5']:.1f} / {100 * r['adapter']['single']['R1 IoU>=0.5']:.1f}",
              flush=True)  # fmt: skip

    test = DiDeMo(args, "test")
    res["didemo"] = {"videos": len(test.kept.starts), "queries": len(test.queries), "method": test.method,
                     **two(test.kept, test.queries, test.text, test.method, test.params)}  # fmt: skip
    show("DiDeMo test", res["didemo"])
    t0, video = time.process_time(), test.kept
    adapt(p, video.emb, video.times, video.starts, video.counts)
    cpu = time.process_time() - t0  # every thread's CPU time
    hours = float(video.durations.sum() / 3600)
    res["didemo"]["adapter_cost"] = {"cpu_ms_per_frame": 1000 * cpu / len(video.times),
                                     "cpu_min_per_hour": cpu / 60 / hours, "frames": len(video.times),
                                     "hours": hours}  # fmt: skip

    shared = {"model_dir": args.model_dir, "train_annotations": args.annotations}
    f, queries, text = charades.load(Namespace(annotations=args.charades_annotations, **shared))
    res["charades"] = {"videos": len(f.names), "queries": len(queries),
                       **two(f, queries, text, test.method, test.params)}  # fmt: skip
    show("Charades-STA", res["charades"])

    f, queries, text, db, params, _ = youcook2.load(Namespace(annotations=args.youcook2_annotations, **shared))
    which = [i for i, q in enumerate(queries) if q["name"] not in youcook2.split(f.names)]
    adapted = replace(f, emb=adapt(p, f.emb, f.times, f.starts, f.counts), _offsets={})
    best = json.loads((ROOT / "results" / "youcook2_tuned_spans.json").read_text())["best"]
    cfg = youcook2.speech.SpeechConfig(best["weight"], best["pad"], best["normalise"])
    yc = {"test_steps": len(which)}
    for label, g in (("without", f), ("adapter", adapted)):
        for name, method, spoken in (("windows", "frame_window_bank", False), ("speech_spans", "whenframe_bank", True)):
            visual = frame_scores(g, text, method, params[method])
            scores = youcook2.with_speech(g, queries, visual, db, cfg, which) if spoken else visual
            yc[f"{label}_{name}"] = youcook2.measure(g, queries, scores, method, params[method], which)
    for name in ("windows", "speech_spans"):
        yc[f"adapter_vs_without_{name}"] = versus(
            yc[f"adapter_{name}"].pop("found"), yc[f"without_{name}"].pop("found")
        )
    res["youcook2"] = yc
    print("YouCook2: R@5 " + ", ".join(f"{k} {100 * yc[k]['corpus']['R@5 IoU>=0.5']:.1f}" for k in yc
                                       if isinstance(yc[k], dict) and "corpus" in yc[k]), flush=True)  # fmt: skip

    z, labels, events, siglip, clap, bank = unav.prepare(
        Namespace(annotations=args.unav_annotations, model_dir=args.model_dir, clap_dir=args.clap_dir)
    )
    names = z["names"].tolist()
    lib = unav.Library(z, set(names) - unav.tuning_videos(names))
    tuned = json.loads((ROOT / "results" / "unav_tuned.json").read_text())["best"]
    heard = unav.standardise(lib.sound(clap, tuned["length"]))
    ua = {"videos": len(lib.names)}
    for label in ("without", "adapter"):
        if label == "adapter":
            starts = np.array([r for r, _ in lib.ranges])
            counts = np.array([c for _, c in lib.ranges])
            lib.emb = adapt(p, lib.emb, lib.times, starts, counts)
        frames = unav.standardise(lib.frames(siglip, bank))
        ua[f"{label}_frames"] = unav.evaluate_scores(lib, events, labels, frames)
        ua[f"{label}_both"] = unav.evaluate_scores(lib, events, labels, frames + tuned["weight"] * heard)
    for name in ("frames", "both"):
        ua[f"adapter_vs_without_{name}"] = unav.compare(ua[f"adapter_{name}"], ua[f"without_{name}"])
    print("UnAV-100: P@10 " + ", ".join(f"{k} {100 * ua[k]['p_at_k']:.1f}" for k in ua
                                         if isinstance(ua[k], dict) and "p_at_k" in ua[k]), flush=True)  # fmt: skip
    for k in list(ua):
        if isinstance(ua[k], dict) and "labels" in ua[k]:
            ua[k] = {"p_at_k": ua[k]["p_at_k"], "map": ua[k]["map"]}
    res["unav"] = ua
    out = Path(args.out or ROOT / "results" / "temporal_test.json")
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}")


def soup(args) -> None:
    """The average of several runs' weights, from the same initialisation (Wortsman et al., 2022)."""
    runs = [np.load(m) for m in args.models.split(",")]
    keys = runs[0].files
    out = {k: np.mean([r[k] for r in runs], axis=0).astype(runs[0][k].dtype) if runs[0][k].ndim else runs[0][k]
           for k in keys}  # fmt: skip
    for r in runs[1:]:
        assert int(r["layers"]) == int(out["layers"]) and int(r["heads"]) == int(out["heads"])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{args.name}.npz", **out)
    print(f"wrote {OUT / args.name}.npz: the average of {len(runs)} runs")


def export(args) -> None:
    """The adapter's weights, as the package ships them (float16; the head's, never trained here, left out), alpha's
    share of its correction (WiSE-FT, as compare.py's candidates) folded into its last layer."""
    z = np.load(args.model)
    keep = [k for k in z.files if not k.startswith("h_") and k not in FIXED]
    w = {k: z[k] for k in keep}
    if args.alpha != 1.0:
        w["out_w"], w["out_b"] = args.alpha * w["out_w"].astype(np.float32), args.alpha * w["out_b"].astype(np.float32)
    if args.settings:  # FILE:NAME, the speech settings and sound weight chosen for it on the tuning sets
        path, _, name = args.settings.rpartition(":")
        t = json.loads(Path(path).read_text())[name]
        w["search"] = np.array(json.dumps({"speech": t["speech"], "sound_weight": t["sound_weight"]}))
    name = temporal.MODELS.get(ENCODER, f"temporal-{ENCODER}")  # the file the package ships for the encoder
    out = Path(args.out or ROOT / "whenframe" / "data" / f"{name}.npz")
    np.savez(out, **{k: v.astype(np.float16) if v.ndim else v for k, v in w.items()})
    print(f"wrote {out}: {sum(v.size for v in w.values() if v.ndim)} weights, alpha {args.alpha:g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["texts", "train", "soup", "export", "evaluate"])
    ap.add_argument("--annotations", required=True, help="DiDeMo's didemo_train.json")
    ap.add_argument("--train-annotations", help="the same, for the query bank (default: --annotations)")
    ap.add_argument("--model-dir", help="folder of SigLIP 2 base's files (default: the usual download cache)")
    ap.add_argument("--name", default="temporal")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4, help="the adapter's learning rate (0: SigLIP 2 as it is)")
    ap.add_argument("--head-lr", type=float, default=3e-4, help="the head's")
    ap.add_argument("--bank-sample", type=int, default=1024, help="bank descriptions drawn for each batch")
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--decay", type=float, default=0.01)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--between", type=float, default=1.0, help="weight of the loss between videos")
    ap.add_argument("--within", type=float, default=1.0, help="weight of the loss within a video")
    ap.add_argument("--leash", type=float, default=1.0, help="weight of the leash to SigLIP 2's embeddings")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--head", type=float, default=1.0, help="weight of the head's losses")
    ap.add_argument("--negatives", type=int, default=4, help="other videos per description, for the head")
    ap.add_argument("--every", type=int, default=500, help="steps between two checks on the tuning videos")
    ap.add_argument("--seed", type=int, default=0, help="the data's order and draws")
    ap.add_argument("--init-seed", type=int, help="the initial weights' (default: --seed); a soup's runs share it")
    ap.add_argument(
        "--extra",
        help="other training collections besides DiDeMo's, comma-separated: msrvtt, charades, "
        "youcook2, tempo (TEMPO-HL's sentences on DiDeMo's videos)",
    )
    ap.add_argument("--licences", help="train: DiDeMo's videos under these licences only, comma-separated "
                    f"(results/didemo_licences.json; the open models: {','.join(OPEN)})")  # fmt: skip
    ap.add_argument(
        "--mix",
        choices=["videos", "sqrt"],
        default="videos",
        help="a batch's videos drawn alike, or each collection by the square root of its descriptions",
    )
    ap.add_argument("--distil", type=float, default=0.0, help="weight of the teacher's losses (So400m)")
    ap.add_argument("--teacher", default="charades", help="the collections whose frames the teacher saw")
    ap.add_argument(
        "--fusion-teacher",
        default="",
        help="train: the eleventh round's teacher instead, v3 and v4 "
        "fused, as scripts/round11.py teacher prepared it under this tag (fusion, fusion-no-charades...)",
    )
    ap.add_argument("--fusion-weight", type=float, default=0.75, help="train: PE's weight in the teacher's fusion")
    ap.add_argument("--fusion-encoder", default=FUSION_B, choices=sorted(SCALES),
                    help="train: the encoder whose frames the teacher's second model reads (v4's or v6's)")  # fmt: skip
    ap.add_argument(
        "--check-charades",
        action="store_true",
        help="check on Charades-STA's held-out videos too, the best mean with DiDeMo's kept",
    )
    ap.add_argument(
        "--between-loss",
        choices=["infonce", "sigmoid"],
        default="infonce",
        help="between videos: InfoNCE on the search's scores, or SigLIP's own sigmoid loss (FLYP)",
    )
    ap.add_argument("--init", help="train: go on from these weights (results/temporal/NAME.npz)")
    ap.add_argument("--encoder", default="siglip2-base", choices=sorted(SCALES),
                    help="train: the image encoder whose frames the model is trained on")  # fmt: skip
    ap.add_argument("--frames-of", help="train: the frames as another image tower of the encoder embedded them "
                    "(NAME of its caches; seventeenth round: S/16's tower trained on a GPU)")  # fmt: skip
    ap.add_argument("--library", help="train: a library to learn, as scripts/learn.py prepared it (eighth round)")
    ap.add_argument("--library-share", type=float, default=1.0, help="train: the library's share of a batch")
    ap.add_argument("--passes", type=float, default=10.0, help="train: passes over the library's descriptions")
    ap.add_argument("--models", help="soup: the runs' weights to average, comma-separated")
    ap.add_argument("--model", help="export, evaluate: the trained weights (results/temporal/NAME.npz)")
    ap.add_argument("--alpha", type=float, default=1.0, help="export: the share of the model's correction kept")
    ap.add_argument("--settings", help="export: FILE:NAME, the search settings compare.py tune chose for NAME")
    ap.add_argument("--test-annotations", help="evaluate: DiDeMo's didemo_test.json")
    ap.add_argument("--charades-annotations", help="evaluate: Charades-STA's test parquet")
    ap.add_argument("--youcook2-annotations", help="evaluate: YouCook2's validation parquet")
    ap.add_argument("--unav-annotations", help="evaluate: UnAV-100's unav100_all.json")
    ap.add_argument("--clap-dir", help="evaluate: folder of CLAP's files")
    ap.add_argument(
        "--out",
        help="export: where to write the weights (default: the package's); evaluate: the "
        "results (default: results/temporal_test.json)",
    )
    args = ap.parse_args()
    global ENCODER, FRAMES_OF
    ENCODER, FRAMES_OF = args.encoder, args.frames_of
    assert not FRAMES_OF or ENCODER != "siglip2-base", "--frames-of: another tower of an encoder other than SigLIP 2"
    args.train_annotations = args.train_annotations or args.annotations
    args.split = "train"
    {"texts": texts, "train": train, "soup": soup, "export": export, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
