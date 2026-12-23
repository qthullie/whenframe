"""Descriptions of two events in order ("a dog jumps, then shakes itself"), placed by reading their clauses in order.

A text tower reads "A, then B" and "B, then A" alike (their cosine is about 0.99), so a search that matches one vector
per description cannot tell them apart. The order head reads the video's frames with each clause embedded alone: the
frames of a moment's first part must match A, those of its second part B. It was trained on DiDeMo's videos under CC
BY or CC BY-SA and on clips described by Qwen3-VL-2B (Apache 2.0), so it is free to use; it runs here with numpy, on
frames at one a second.
"""

from __future__ import annotations

import functools
import math
import re
from pathlib import Path

import numpy as np

from .encoder import MODELS, RELEASE5, download, model_folder, normalize

HEADS = 4  # attention heads of the head's transformer
LAYERS = 2
ORDER_SHA256 = "34a0413528fd30cdc31375b8bcffaa9e9cfd73cbc31e80550d3e08d2802729a6"  # models-5
RATIOS = np.linspace(0.15, 0.85, 8, dtype=np.float32)  # where the first clause may end inside a moment
# seconds of a long video the head reads, where both clauses are seen: the length of its training clips
SPAN = 96
GRID = 48  # a longer video's windows are first tried on a grid of this many points, then refined
# "A, then B", "A and then B", "A. Then B", "A; after that B", ...
SPLIT = re.compile(r"\s*(?:[,;.]\s*)?(?:and\s+)?\b(?:then|after that|afterwards|puis|ensuite)\b[,]?\s+", re.IGNORECASE)
# the same after a comma (or ; or .): where a description with more than one is split
AFTER_COMMA = re.compile(r"\s*[,;.]\s*(?:and\s+)?\b(?:then|after that|afterwards|puis|ensuite)\b[,]?\s+", re.IGNORECASE)


def clauses(query: str) -> list[str] | None:
    """The two clauses of a description of two events in order, or None when it is not one. A description with more
    than one connective is split at the one after a comma, when only one is ("he talks then plays, then he bows")."""
    query = query.strip()
    parts = [p.strip().rstrip(".,;!") for p in SPLIT.split(query)]
    if len(parts) > 2:
        found = list(AFTER_COMMA.finditer(query))
        if len(found) != 1:
            return None
        cut = found[0]
        parts = [query[: cut.start()].strip().rstrip(".,;!"), query[cut.end() :].strip().rstrip(".,;!")]
    if len(parts) != 2 or not all(parts):
        return None
    return parts


def windows(t: int) -> np.ndarray:
    """Every span [start, end) of whole frames of a video of t frames: (W, 2)."""
    s, e = np.triu_indices(t + 1, k=1)
    return np.stack([s, e], -1)


def sinusoid(t: int, width: int) -> np.ndarray:
    """The frames' positions, as the head learnt them: (t, width)."""
    pos = np.arange(t, dtype=np.float32)[:, None]
    freq = np.exp(np.arange(0, width, 2, dtype=np.float32) * (-np.log(1000.0) / width))
    return np.concatenate([np.sin(pos * freq), np.cos(pos * freq)], -1).astype(np.float32)


def window_scores(o: np.ndarray, prior: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """The score of each window w (W, 2), every window when None, from the head's per-frame outputs o (t, 2 + K:
    start, end, K phases) and the length prior of each length 1..t: (W,)."""
    t, k = o.shape[0], o.shape[1] - 2
    start, end, phase = o[:, 0], o[:, 1], o[:, 2:]
    cum = np.concatenate([np.zeros((1, k), np.float32), np.cumsum(phase, 0, dtype=np.float32)])
    w = windows(t) if w is None else w
    s, e = w[:, 0].astype(np.float32), w[:, 1].astype(np.float32)

    def at(x: np.ndarray, j: int) -> np.ndarray:
        i = np.minimum(np.floor(x).astype(np.int64), t - 1)
        total: np.ndarray = cum[i, j] + (x - i) * phase[i, j]
        return total

    if k == 1:
        inside = (at(e, 0) - at(s, 0)) / (e - s)
    else:
        inside = np.full(len(w), -np.inf, np.float32)
        for r in RATIOS:
            m = s + (e - s) * r
            one = (at(m, 0) - at(s, 0)) / (m - s)
            two = (at(e, 1) - at(m, 1)) / (e - m)
            inside = np.maximum(inside, (one + two) / 2)
    scores: np.ndarray = start[w[:, 0]] + end[w[:, 1] - 1] + inside + prior[w[:, 1] - w[:, 0] - 1]
    return scores


def best_window(o: np.ndarray, prior: np.ndarray, grid: int = GRID) -> tuple[int, int, float]:
    """The best window [start, end) and its score. A video of more than `grid` frames has its windows tried on a
    grid first, then every window whose ends lie within one step of the best one's: a few thousand windows at most,
    instead of t^2 / 2."""
    t = len(o)
    if t <= grid:
        w = windows(t)
    else:
        step = math.ceil(t / grid)
        points = np.unique(np.r_[np.arange(0, t, step), t])
        i, j = np.triu_indices(len(points), k=1)
        coarse = np.stack([points[i], points[j]], -1)
        s0, e0 = coarse[int(np.argmax(window_scores(o, prior, coarse)))]
        starts = np.arange(max(0, s0 - step), min(t - 1, s0 + step) + 1)
        ends = np.arange(max(1, e0 - step), min(t, e0 + step) + 1)
        s, e = np.meshgrid(starts, ends, indexing="ij")
        keep = e > s
        w = np.stack([s[keep], e[keep]], -1)
    sc = window_scores(o, prior, w)
    best = int(np.argmax(sc))
    return int(w[best, 0]), int(w[best, 1]), float(sc[best])


def focus(frames: np.ndarray, texts: np.ndarray, span: int = SPAN) -> slice:
    """The stretch of at most `span` frames the head reads: the whole of a short video; in a longer one, where the
    clauses are each seen best (the sum of each clause's best cosine inside the stretch), centred on those frames."""
    t = len(frames)
    if t <= span:
        return slice(0, t)
    sims = normalize(frames.astype(np.float32)) @ normalize(texts.astype(np.float32)).T
    best = np.lib.stride_tricks.sliding_window_view(sims, span, axis=0).max(-1).sum(-1)
    lo = int(np.argmax(best))
    seen = lo + np.argmax(sims[lo : lo + span], axis=0)  # each clause's best frame
    lo = min(max(0, int(seen.min() + seen.max()) // 2 - span // 2), t - span)
    return slice(lo, lo + span)


def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    out: np.ndarray = (x - mu) / np.sqrt(var + 1e-5) * g + b
    return out


def _gelu(x: np.ndarray) -> np.ndarray:
    erf: np.ndarray = np.vectorize(math.erf, otypes=[np.float32])(x / math.sqrt(2.0))
    out: np.ndarray = 0.5 * x * (1.0 + erf)
    return out


class Head:
    """The order head's weights, by their names in PyTorch, and its reading of videos."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {n: np.asarray(v, np.float32) for n, v in weights.items()}
        self.k = self.w["slot"].shape[0]

    @classmethod
    def load(cls, path: Path) -> Head:
        with np.load(path) as z:
            return cls({n: z[n] for n in z.files})

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        # as one 2-D product: numpy's stacked matmul with a transposed matrix runs far slower than BLAS
        w = self.w[f"{name}.weight"]
        out: np.ndarray = (x.reshape(-1, x.shape[-1]) @ w.T + self.w[f"{name}.bias"]).reshape(*x.shape[:-1], w.shape[0])
        return out

    def _attention(self, p: str, x: np.ndarray, pad: np.ndarray) -> np.ndarray:
        """x (B, n, width); pad (B, n), True where a video has no frame: no token attends to those."""
        b, n, width = x.shape
        qkv = (x.reshape(b * n, width) @ self.w[p + "in_proj_weight"].T + self.w[p + "in_proj_bias"]).reshape(b, n, -1)
        q, k, v = (
            qkv[..., i * width : (i + 1) * width].reshape(b, n, HEADS, -1).transpose(0, 2, 1, 3) for i in range(3)
        )
        a = q @ k.transpose(0, 1, 3, 2) / math.sqrt(width // HEADS)
        a = np.where(pad[:, None, None, :], -np.inf, a)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        out = (a @ v).transpose(0, 2, 1, 3).reshape(b, n, width)
        return self._linear(p + "out_proj", out)

    def _encoder(self, x: np.ndarray, pad: np.ndarray) -> np.ndarray:
        for i in range(LAYERS):
            p = f"encoder.layers.{i}."
            h = _layer_norm(x, self.w[p + "norm1.weight"], self.w[p + "norm1.bias"])
            x = x + self._attention(p + "self_attn.", h, pad)
            h = _layer_norm(x, self.w[p + "norm2.weight"], self.w[p + "norm2.bias"])
            x = x + self._linear(p + "linear2", np.maximum(self._linear(p + "linear1", h), 0.0))
        return x

    def outputs(self, videos: list[np.ndarray], texts: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each video's frames (t, d) at one a second, read together with the clauses' embeddings (K, d): the
        per-frame outputs (t, 2 + K) and the length prior of each length 1..t."""
        q = normalize(texts.astype(np.float32))
        n = max(len(f) for f in videos)
        width = self.w["slot"].shape[1]
        tokens = np.zeros((len(videos), self.k + n, width), np.float32)
        pad = np.ones((len(videos), self.k + n), bool)
        tokens[:, : self.k] = self._linear("text", q) + self.w["slot"]
        pad[:, : self.k] = False
        for i, frames in enumerate(videos):
            f = normalize(frames.astype(np.float32))
            t, d = f.shape
            x = self._linear("frame", f) + self._linear("mix", f * q.mean(0) * d**0.5)
            x = x + self._linear("sims", 10 * (f @ q.T)) + sinusoid(t, width)
            tokens[i, self.k : self.k + t], pad[i, self.k : self.k + t] = x, False
        o = self._linear("head", self._encoder(tokens, pad)[:, self.k :])
        out = []
        for i, frames in enumerate(videos):
            t = len(frames)
            lengths = np.arange(1, t + 1, dtype=np.float32)
            feats = np.stack([lengths / t, np.log(lengths)], -1)
            out.append((o[i, :t], self._linear("length.2", _gelu(self._linear("length.0", feats)))[:, 0]))
        return out

    def place_many(
        self, videos: list[tuple[np.ndarray, np.ndarray]], texts: np.ndarray
    ) -> list[tuple[float, float, float]]:
        """For each video's (frames, times), one a second: the best moment in seconds and its score, the videos read
        at once, each in the stretch of it where the clauses are seen (`focus`)."""
        parts = [focus(f, texts) for f, _ in videos]
        read = self.outputs([f[p] for (f, _), p in zip(videos, parts, strict=True)], texts)
        out = []
        for (_, times), p, (o, prior) in zip(videos, parts, read, strict=True):
            s, e, score = best_window(o, prior)
            out.append((float(times[p.start + s]), float(times[p.start + e - 1] + 1.0), score))
        return out


def each_second(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The head reads one frame a second: for each whole second, the row of the last frame kept by then (a library
    keeps a frame only when the picture changes), and the seconds."""
    seconds = np.arange(np.floor(times[0]), np.floor(times[-1]) + 1.0)
    rows = np.maximum(np.searchsorted(times, seconds + 1e-6, side="right") - 1, 0)
    return rows.astype(np.int64), seconds


# the order head of each model it was trained on: its file in the model's folder, where it is served, its SHA-256
HEADS_OF = {
    "pe-core-s16-240-open": ("order.npz", f"{RELEASE5}/pe-core-s16-240-open-order.npz", ORDER_SHA256),
}


@functools.cache
def head_for(model: str) -> Head | None:
    """The order head trained on this model's frames, downloaded once; None when the model has none."""
    if model not in HEADS_OF:
        return None
    name, url, sha = HEADS_OF[model]
    path = model_folder(MODELS[model].repo) / name
    download(url, path, sha)
    return Head.load(path)
