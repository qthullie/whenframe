"""Descriptions of two events in order ("a dog jumps, then shakes itself"), placed by reading their clauses in order.

A text tower reads "A, then B" and "B, then A" alike (their cosine is about 0.99), so a search that matches one vector
per description cannot tell them apart. The order head reads the video's frames with each clause embedded alone: the
frames of a moment's first part must match A, those of its second part B. It was trained on DiDeMo's videos under CC
BY or CC BY-SA and on clips the data engine described (Qwen3-VL-2B, Apache 2.0), so it is free to use; it runs here
with numpy, on frames at one a second.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .encoder import MODELS, RELEASE5, download, model_folder

HEADS = 4  # attention heads of the head's transformer
LAYERS = 2
ORDER_SHA256 = "34a0413528fd30cdc31375b8bcffaa9e9cfd73cbc31e80550d3e08d2802729a6"  # models-5
RATIOS = np.linspace(0.15, 0.85, 8, dtype=np.float32)  # where the first clause may end inside a moment
# "A, then B", "A and then B", "A. Then B", "A; after that B", ...
SPLIT = re.compile(r"\s*(?:[,;.]\s*)?(?:and\s+)?\b(?:then|after that|afterwards|puis|ensuite)\b[,]?\s+", re.I)


def clauses(query: str) -> list[str] | None:
    """The two clauses of a description of two events in order, or None when it is not one."""
    parts = [p.strip().rstrip(".,;!") for p in SPLIT.split(query.strip())]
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


def window_scores(o: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Each window's score from the head's per-frame outputs o (t, 2 + K: start, end, K phases) and the length prior
    of each length 1..t: (W,)."""
    t, k = o.shape[0], o.shape[1] - 2
    start, end, phase = o[:, 0], o[:, 1], o[:, 2:]
    cum = np.concatenate([np.zeros((1, k), np.float32), np.cumsum(phase, 0, dtype=np.float32)])
    w = windows(t)
    s, e = w[:, 0].astype(np.float32), w[:, 1].astype(np.float32)

    def at(x: np.ndarray, j: int) -> np.ndarray:
        i = np.minimum(np.floor(x).astype(np.int64), t - 1)
        return cum[i, j] + (x - i) * phase[i, j]

    if k == 1:
        inside = (at(e, 0) - at(s, 0)) / (e - s)
    else:
        inside = np.full(len(w), -np.inf, np.float32)
        for r in RATIOS:
            m = s + (e - s) * r
            one = (at(m, 0) - at(s, 0)) / (m - s)
            two = (at(e, 1) - at(m, 1)) / (e - m)
            inside = np.maximum(inside, (one + two) / 2)
    return start[w[:, 0]] + end[w[:, 1] - 1] + inside + prior[w[:, 1] - w[:, 0] - 1]


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * g + b


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.vectorize(math.erf, otypes=[np.float32])(x / math.sqrt(2.0)))


class Head:
    """The order head's weights (as lab/compose.py's state dict names them) and its reading of one video."""

    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = {n: np.asarray(v, np.float32) for n, v in weights.items()}
        self.k = self.w["slot"].shape[0]

    @classmethod
    def load(cls, path: Path) -> Head:
        with np.load(path) as z:
            return cls({n: z[n] for n in z.files})

    def _linear(self, name: str, x: np.ndarray) -> np.ndarray:
        return x @ self.w[f"{name}.weight"].T + self.w[f"{name}.bias"]

    def _attention(self, p: str, x: np.ndarray) -> np.ndarray:
        n, width = x.shape
        qkv = x @ self.w[p + "in_proj_weight"].T + self.w[p + "in_proj_bias"]
        q, k, v = (qkv[:, i * width : (i + 1) * width].reshape(n, HEADS, -1).transpose(1, 0, 2) for i in range(3))
        a = q @ k.transpose(0, 2, 1) / math.sqrt(width // HEADS)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        out = (a @ v).transpose(1, 0, 2).reshape(n, width)
        return self._linear(p + "out_proj", out)

    def _encoder(self, x: np.ndarray) -> np.ndarray:
        for i in range(LAYERS):
            p = f"encoder.layers.{i}."
            h = _layer_norm(x, self.w[p + "norm1.weight"], self.w[p + "norm1.bias"])
            x = x + self._attention(p + "self_attn.", h)
            h = _layer_norm(x, self.w[p + "norm2.weight"], self.w[p + "norm2.bias"])
            x = x + self._linear(p + "linear2", np.maximum(self._linear(p + "linear1", h), 0.0))
        return x

    def scores(self, frames: np.ndarray, texts: np.ndarray) -> np.ndarray:
        """Every window's score (windows(t)), for frames (t, d) at one a second and the clauses' embeddings (K, d)."""
        f, q = _normalise(frames.astype(np.float32)), _normalise(texts.astype(np.float32))
        t, d = f.shape
        sims = f @ q.T
        x = self._linear("frame", f) + self._linear("mix", f * q.mean(0) * d**0.5) + self._linear("sims", 10 * sims)
        x = x + sinusoid(t, x.shape[-1])
        tokens = np.concatenate([self._linear("text", q) + self.w["slot"], x])
        o = self._linear("head", self._encoder(tokens)[self.k :])
        lengths = np.arange(1, t + 1, dtype=np.float32)
        feats = np.stack([lengths / t, np.log(lengths)], -1)
        prior = self._linear("length.2", _gelu(self._linear("length.0", feats)))[:, 0]
        return window_scores(o, prior)

    def place(self, frames: np.ndarray, texts: np.ndarray, times: np.ndarray) -> tuple[float, float, float]:
        """The best moment, in seconds (frames at `times`, one a second), and its score."""
        sc = self.scores(frames, texts)
        best = int(np.argmax(sc))
        s, e = windows(len(frames))[best]
        return float(times[s]), float(times[e - 1] + 1.0), float(sc[best])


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
_loaded: dict[str, Head] = {}


def head_for(model: str) -> Head | None:
    """The order head trained on this model's frames, downloaded once; None when the model has none."""
    if model not in HEADS_OF:
        return None
    if model not in _loaded:
        name, url, sha = HEADS_OF[model]
        path = model_folder(MODELS[model].repo) / name
        download(url, path, sha)
        _loaded[model] = Head.load(path)
    return _loaded[model]
