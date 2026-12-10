"""The clips around each frame, whose scores the search mixes with the frame's own.

A frame seen alone can match a description by chance: a face, a sky, a blurred
instant. The few seconds around it say more. After the temporal fusion of
"Matching in Context" (arXiv 2609.08850), the search scores clips of WIDTH
seconds every WIDTH / 2 seconds as well as frames, and adds each clip's score
to the frames inside it, weighted by a triangle that peaks at the clip's
middle. Unlike the paper, no score is rescaled video by video: the scores of
different videos are ranked together.

A clip is scored as one picture: the cosine of the mean of its frames, a unit
vector once divided by its length, less the mean of its frames' query-bank
corrections. A library keeps a frame only when the picture changes, so each of
a clip's seconds is shown by the last frame kept by then: a still shot counts
for as long as it lasted.

On the four tuning sets (DiDeMo, Charades-STA, YouCook2, UnAV-100), clips of
4 s mixed half and half with the frames raised the open model's mean from 32.46
to 33.51, each set as high or higher.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

WIDTH = 4  # seconds
BLOCK = 1 << 14  # rows of embeddings read at once


@dataclass(frozen=True)
class Clips:
    """The clips of a library's videos, as two lists of (to, from, weight): a clip's mean over its seconds of the
    frames' values (sorted by clip), and a frame's triangle-weighted mean of the clips around it."""

    count: int
    a_clip: np.ndarray
    a_row: np.ndarray
    a_weight: np.ndarray
    w_row: np.ndarray
    w_clip: np.ndarray
    w_weight: np.ndarray

    def mean(self, values: np.ndarray) -> np.ndarray:
        """Each clip's mean over its seconds of the frames' values, (rows,) -> (clips,)."""
        return np.bincount(self.a_clip, self.a_weight * values[self.a_row], minlength=self.count)

    def spread(self, clip_values: np.ndarray, rows: int) -> np.ndarray:
        """The clips' values on the frames, (clips,) -> (rows,): each frame's mean of the clips around it (0 for a row
        of no video)."""
        return np.bincount(self.w_row, self.w_weight * clip_values[self.w_clip], minlength=rows)

    def lengths(self, emb: np.ndarray, block: int = BLOCK) -> np.ndarray:
        """The length of each clip's mean embedding, (rows, d) -> (clips,).

        |sum_i w_i e_i|^2 = sum_ij w_i w_j <e_i, e_j>, and a clip's frames are a few consecutive rows: so only the
        dot products of rows a few apart are needed, read along the frame file rather than gathered clip by clip."""
        n = len(self.a_clip)
        if not n:
            return np.zeros(self.count, np.float32)
        clips, rows, gaps, weights = [], [], [], []
        for o in range(int(np.bincount(self.a_clip).max())):  # the pairs of a clip's seconds o apart
            i = np.flatnonzero(self.a_clip[: n - o] == self.a_clip[o:])
            clips.append(self.a_clip[i])
            rows.append(self.a_row[i])
            gaps.append(self.a_row[i + o] - self.a_row[i])
            weights.append((1 if o == 0 else 2) * self.a_weight[i] * self.a_weight[i + o])
        row, gap = np.concatenate(rows), np.concatenate(gaps)
        dots = near_dots(emb, int(gap.max()) + 1, block)
        square = np.bincount(np.concatenate(clips), np.concatenate(weights) * dots[gap, row], minlength=self.count)
        return np.sqrt(np.maximum(square, 0)).astype(np.float32)


def near_dots(emb: np.ndarray, gaps: int, block: int = BLOCK) -> np.ndarray:
    """<e_r, e_r+g> for every row r and gap g < gaps, (rows, d) -> (gaps, rows); 0 past the last row. Float16
    embeddings are converted a block of rows at a time."""
    rows = len(emb)
    out = np.zeros((gaps, rows), np.float32)
    for r0 in range(0, rows, block):
        r1 = min(rows, r0 + block)
        x = np.asarray(emb[r0 : min(rows, r1 + gaps - 1)], dtype=np.float32)
        for g in range(gaps):
            m = min(r1, rows - g) - r0
            if m > 0:
                out[g, r0 : r0 + m] = np.einsum("ij,ij->i", x[:m], x[g : g + m])
    return out


def fuse(
    clips: Clips,
    cos: np.ndarray,
    ranking: np.ndarray,
    lengths: np.ndarray,
    alpha: float,
    shift: np.ndarray | None = None,
) -> np.ndarray:
    """(1 - alpha) * each frame's ranking score + alpha * the scores of the clips around it, (rows,) -> (rows,).

    A clip's score: the cosine of its mean picture (`cos` averaged, over `lengths`), less the mean of its frames'
    corrections (cos - ranking), so a clip is corrected as its frames are. `shift`, the corrections' share of the
    clips around each frame (clips_shift(clips, cos - ranking)), can be given: the query bank's corrections are the
    same for every description."""
    if shift is None:
        shift = clips_shift(clips, cos - ranking)
    out = clips.spread(clips.mean(cos) / np.maximum(lengths, 1e-12), len(ranking))
    out -= shift
    out *= alpha
    out += (1 - alpha) * ranking
    return out.astype(np.float32)


def clips_shift(clips: Clips, corrections: np.ndarray) -> np.ndarray:
    """The frames' corrections, averaged over each clip and spread back on the frames, (rows,) -> (rows,)."""
    return clips.spread(clips.mean(corrections), len(corrections))


def layout(times: np.ndarray, starts: npt.ArrayLike, counts: npt.ArrayLike, width: int = WIDTH) -> Clips:
    """The clips of the videos whose frames are rows starts[i] .. starts[i] + counts[i] of `times` (seconds,
    increasing within a video), in one pass over the library (no loop over the videos)."""
    starts, counts = np.asarray(starts, np.int64), np.asarray(counts, np.int64)
    starts, counts = starts[counts > 0], counts[counts > 0]
    if not len(starts):
        none = np.zeros(0, np.int64)
        return Clips(0, none, none, np.zeros(0), none, none, np.zeros(0))
    stride, videos = max(1, width // 2), np.arange(len(starts))
    vid = np.repeat(videos, counts)  # the frames, video after video
    first = np.cumsum(counts) - counts
    rows = starts[vid] + np.arange(len(vid)) - first[vid]
    t = np.asarray(times, dtype=np.float64)[rows]
    rel = t - t[first][vid]
    seconds = np.floor(rel[first + counts - 1]).astype(np.int64) + 1
    # one time axis for all the videos, each a second clear of the next: no search crosses from one to another
    base = np.cumsum(seconds + 1) - seconds - 1
    at = base[vid] + rel
    # the frame shown at each second: the last one kept by then
    svid, dense = np.repeat(videos, seconds), np.cumsum(seconds) - seconds
    shown = np.searchsorted(at, base[svid] + np.arange(len(svid)) - dense[svid] + 1e-6, side="right") - 1
    # the clips: every `stride` seconds, and one more ending with the video
    regular = (np.maximum(1, seconds - width + 1) + stride - 1) // stride
    per = regular + ((regular - 1) * stride + width < seconds)
    cvid, cfirst = np.repeat(videos, per), np.cumsum(per) - per
    index = np.arange(len(cvid)) - cfirst[cvid]
    begin = np.where(index == regular[cvid], np.maximum(0, seconds[cvid] - width), index * stride)
    end = np.minimum(seconds[cvid], begin + width)
    length = end - begin
    # A: each of a clip's seconds counts for 1 / its length; a frame shown for several, once for them all
    a_clip = np.repeat(np.arange(len(begin)), length)
    within = np.arange(len(a_clip)) - (np.cumsum(length) - length)[a_clip]
    a_frame = shown[dense[cvid][a_clip] + begin[a_clip] + within]
    first_of = np.flatnonzero(np.r_[True, (np.diff(a_clip) != 0) | (np.diff(a_frame) != 0)])
    a_clip, a_frame = a_clip[first_of], a_frame[first_of]
    a_weight = np.diff(np.r_[first_of, len(within)]) / length[a_clip]
    # W: the frames whose middle lies inside a clip, by its triangle; a frame stands for the second it starts
    middle = at + 0.5
    lo = np.searchsorted(middle, base[cvid] + begin, side="right")
    n = np.searchsorted(middle, base[cvid] + end, side="left") - lo
    w_clip = np.repeat(np.arange(len(begin)), n)
    w_frame = lo[w_clip] + np.arange(len(w_clip)) - (np.cumsum(n) - n)[w_clip]
    centre, half = (begin + end) / 2, np.maximum(length / 2, 0.5)
    tri = 1 - np.abs(rel[w_frame] + 0.5 - centre[w_clip]) / half[w_clip]
    total = np.bincount(w_frame, tri, minlength=len(rows))
    alone = np.flatnonzero(total <= 0)  # past the last clip (times off whole seconds): the nearest clip
    if len(alone):
        v, g = vid[alone], base[cvid] + centre
        near = np.searchsorted(g, middle[alone])
        lo_c, hi_c = cfirst[v], cfirst[v] + per[v] - 1
        before, after = np.clip(near - 1, lo_c, hi_c), np.clip(near, lo_c, hi_c)
        nearest = np.where(np.abs(g[after] - middle[alone]) < np.abs(g[before] - middle[alone]), after, before)
        w_clip, w_frame = np.r_[w_clip, nearest], np.r_[w_frame, alone]
        tri, total[alone] = np.r_[tri, np.ones(len(alone))], 1.0
    return Clips(len(begin), a_clip, rows[a_frame], a_weight, rows[w_frame], w_clip, tri / total[w_frame])
