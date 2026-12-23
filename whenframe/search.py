"""Ranking moments across a whole library for one text query; a photo is a moment of its own.

1. One matrix-vector product scores every indexed frame against the query.
2. Frames that match almost any description are marked down (query-bank
   normalisation, see bank.py), and each frame's score is mixed with the
   scores of the clips of a few seconds around it (context.py).
3. When the videos were transcribed, the words of the query that are said
   around a frame add to its score (speech.py); when their sound tracks were
   embedded, so does CLAP's score of what is heard around it (sounds.py); with
   the weights chosen with the library's model (chosen, below).
4. Each video's best frame shortlists the videos worth a closer look.
5. In each shortlisted video, moments are placed around its best frames: fixed
   windows by default, or spans grown around the peaks of its curve. A
   description of two events in order ("A, then B") is placed by the order
   head instead (order.py).
6. All moments are ranked together.

The defaults were chosen on DiDeMo training videos; the weight of the clips
around each frame on the tuning sets of Charades-STA, YouCook2 and UnAV-100
too.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import bank as qbank
from . import context, order, sounds, translate
from .encoder import MODELS
from .half import BLOCK, to_float32
from .library import Library, Snapshot, Video
from .moments import Span, flat, on_grid, smooth, spans, windows
from .sounds import SoundConfig
from .speech import Segment, SpeechConfig
from .speech import frame_scores as frame_speech


@dataclass
class SearchConfig:
    # "windows": a fixed length around the best frames; "spans": grown around peaks; "auto": spans when the
    # library's videos last more than AUTO_SPANS seconds (median), windows otherwise
    moments: str = "auto"
    window: float = 10.0  # seconds, for "windows"
    per_video: int = 3
    bank: float = 1.0  # strength of the query-bank correction, times each model's tuned strength; 0 turns it off
    beta: float | None = None  # replaces each model's tuned beta when set
    shortlist: int = 64  # videos examined in detail
    context: float | None = None  # replaces the model's tuned weight of the clips around each frame when set; 0: off
    # for "spans"
    step: float = 0.5  # seconds per grid cell
    sigma: float = 8.0  # smoothing of a video's curve before its spans are placed, in grid cells (4 s)
    alpha: float = 0.6  # where a span stops, between the video's floor (0) and the peak (1)
    contrast: float = 0.0  # weight of (peak - floor) in the ranking score
    min_length: float = 10.0
    # a video whose smoothed curve peaks less than this many standard deviations above its median gets one moment,
    # the whole video: nothing in it stands out (0: never)
    flat: float = 1.2
    # used when the library is transcribed, and when its sound tracks are embedded; None: as chosen with the
    # library's model on the tuning sets (chosen, below)
    speech: SpeechConfig | None = None
    sound: SoundConfig | None = None
    translate: bool = True  # a description taken for French is translated into English on the computer first


def chosen(library: Library) -> tuple[SpeechConfig, SoundConfig]:
    """The speech and sound settings chosen for the library's model (on YouCook2 and UnAV-100); the defaults for a
    model never tuned."""
    spec = MODELS.get(library.settings.model)
    if spec is None:
        return SpeechConfig(), SoundConfig()
    return SpeechConfig(pad=spec.speech_pad), SoundConfig(weight=spec.sound_weight)


# windows did better on DiDeMo's clips of at most 30 seconds, spans on YouCook2's videos of 289 seconds (median);
# any threshold between the two gives each benchmark its best
AUTO_SPANS = 60.0


@dataclass(frozen=True)
class Hit:
    path: str
    start: float
    end: float
    score: float  # ranking score
    confidence: float  # the first model's probability that the best frame of the moment matches the query
    video_id: int
    at: float = 0.0  # the instant of the moment's best frame
    said: str = ""  # what is said there that matches the query, when the library is transcribed
    photo: bool = False  # a photo: start and end are 0, the moment is the photo itself
    heard: float = 0.0  # how well the sound around the best frame matches, in standard deviations (--sounds)


HIDDEN_BELOW = 0.005  # shown as 0 %: rarely right (0.8 % of the right moments on DiDeMo) when only frames count
HEARD = 1.0  # a sound this many standard deviations above the library's usual match is worth showing


def worth_showing(hit: Hit) -> bool:
    """Whether a moment is shown by default: the frames match, or what is said or heard there does."""
    return hit.confidence >= HIDDEN_BELOW or bool(hit.said) or hit.heard >= HEARD


def scores(emb: np.ndarray, q: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """emb @ q; float16 embeddings are converted a block of rows at a time, never all at once."""
    if emb.dtype == np.float32:
        out: np.ndarray = emb @ q
        return out
    out = np.empty(len(emb), dtype=np.float32)
    for i in range(0, len(emb), block):
        out[i : i + block] = to_float32(emb[i : i + block]) @ q
    return out


def video_best(scores: np.ndarray, videos: list[Video]) -> np.ndarray:
    """Each video's highest score among its own rows, in one pass over the frame files (no loop over the videos)."""
    if not videos:
        return np.zeros(0, scores.dtype)
    starts = np.fromiter((v.start for v in videos), np.int64, len(videos))
    ends = starts + np.fromiter((v.count for v in videos), np.int64, len(videos))
    order = np.argsort(starts, kind="stable")
    bounds = np.empty(2 * len(videos), np.int64)
    bounds[0::2], bounds[1::2] = starts[order], ends[order]
    # every other slice is a video's rows; the one after the last video may start at the end, hence the row added
    best = np.maximum.reduceat(np.append(scores, scores[:1]), bounds)[0::2]
    out = np.empty(len(videos), scores.dtype)
    out[order] = best
    return out


def _rows_of(videos: list[Video]) -> dict[int, tuple[int, int]]:
    """Each video's rows in the frame files, as (first row, count), by video id."""
    return {v.id: (v.start, v.count) for v in videos}


class Searcher:
    def __init__(
        self, library: Library, config: SearchConfig | None = None, banks: dict[str, np.ndarray] | None = None
    ):
        self.library = library
        self.config = config or SearchConfig()
        speech, sound = chosen(library)
        self.speech = self.config.speech or speech
        self.sound = self.config.sound or sound
        self.models = library.settings.models
        banks = banks or {}
        self.banks = {m: banks[m] if m in banks else qbank.load(m) for m in self.models}
        self._offsets: dict[str, tuple[int, np.ndarray]] = {}  # by model: (library generation, offsets)
        # the clips of a state of the library: (its times, clips, their lengths, {strength: shift})
        self._clips: tuple[np.ndarray, context.Clips, np.ndarray, dict[float, np.ndarray]] | None = None
        self._english: dict[str, str] = {}
        self._moments: tuple[tuple[int, int], str] | None = None  # (state of the library, kind of moments)

    def searched_as(self, query: str) -> str:
        """The description as it is searched: translated into English if it is taken for French (and the search
        translates), as typed otherwise."""
        if not self.config.translate:
            return query
        if query not in self._english:
            self._english[query] = translate.to_english(query)
        return self._english[query]

    @property
    def moments(self) -> str:
        """The kind of moments placed: as configured, or for "auto" as the library's videos suit."""
        if self.config.moments != "auto":
            return self.config.moments
        videos, _, _ = self.library.snapshot()
        # read for every moment placed: worked out once for each state of the library
        key = (self.library.generation, len(videos))
        if self._moments is None or self._moments[0] != key:
            lengths = [v.duration for v in videos if v.duration > 0]  # photos have none
            kind = "spans" if lengths and float(np.median(lengths)) > AUTO_SPANS else "windows"
            self._moments = (key, kind)
        return self._moments[1]

    def _tuned(self, model: str) -> tuple[float, float]:
        """The query bank's beta and strength for this model, as tuned for the kind of moments placed."""
        spec = MODELS.get(model)
        beta = self.config.beta if self.config.beta is not None else qbank.beta(model)
        if spec is None:
            return beta, 1.0
        if self.moments == "spans" and spec.spans_lambda is not None:
            return beta, spec.spans_lambda
        return beta, spec.bank_lambda

    def offsets(self, model: str) -> np.ndarray | None:
        bank = self.banks.get(model)
        if self.config.bank <= 0 or bank is None:
            return None
        generation = self.library.generation
        if self._offsets.get(model, (None,))[0] != generation:
            self._offsets[model] = (generation, self.library.offsets(model, bank, self._tuned(model)[0]))
        return self._offsets[model][1]

    def frame_scores(self, query: str) -> dict[str, np.ndarray]:
        """Cosine similarity of every indexed frame with the query, for each model."""
        _, embs, _ = self.library.snapshot()
        out = {}
        for model in self.models:
            q = self.library.encoder_for(model).encode_texts([query])[0].astype(np.float32)
            out[model] = scores(embs[model], q)
        return out

    def ranking_scores(self, raw: dict[str, np.ndarray]) -> np.ndarray:
        """What moments are ranked by: the frames' scores, corrected by the query bank."""
        model = self.models[0]
        off = self.offsets(model)
        strength = self.config.bank * self._tuned(model)[1]
        return raw[model] if off is None else raw[model] - strength * off

    def context_weight(self) -> float:
        """The weight of the clips around each frame in its score: as configured, or as tuned for the model."""
        if self.config.context is not None:
            return self.config.context
        spec = MODELS.get(self.models[0])
        return spec.context if spec is not None else 0.0

    def in_context(self, ranking: np.ndarray, raw: dict[str, np.ndarray], snapshot: Snapshot) -> np.ndarray:
        """The ranking scores mixed with those of the clips around each frame (context.py). The clips of a state of
        the library are laid out once, when it is first searched."""
        alpha = self.context_weight()
        if alpha <= 0:
            return ranking
        videos, embs, times = snapshot
        model = self.models[0]
        if self._clips is None or self._clips[0] is not times:
            clips = context.layout(times, [v.start for v in videos], [v.count for v in videos])
            self._clips = (times, clips, clips.lengths(embs[model]), {})
        _, clips, lengths, shifts = self._clips
        off = self.offsets(model)
        if off is None:
            return context.fuse(clips, raw[model], ranking, lengths, alpha)
        # the query bank's corrections are the same for every description: their share is worked out once
        strength = self.config.bank * self._tuned(model)[1]
        if strength not in shifts:
            shifts[strength] = context.clips_shift(clips, strength * off)
        return context.fuse(clips, raw[model], ranking, lengths, alpha, shifts[strength])

    def video_moments(self, video: Video, scores: np.ndarray, times: np.ndarray) -> list[Span]:
        c = self.config
        sl = slice(video.start, video.start + video.count)
        t, v = times[sl].astype(np.float64), scores[sl].astype(np.float64)
        if video.duration == 0:  # a photo
            return [Span(0.0, 0.0, float(v.max()), float(v.max()))]
        if self.moments == "windows":
            return windows(t, v, video.duration, c.window, c.per_video, 1.0 / self.library.settings.fps)
        grid, values = on_grid(t, v, video.duration, c.step)
        curve = smooth(values, c.sigma)
        if flat(curve, c.flat):  # nothing stands out: the whole video, scored as its first span would be
            return [Span(0.0, float(video.duration), float(curve.max()), float(np.median(curve)))]
        return spans(grid, curve, c.step, c.alpha, c.per_video, c.min_length)

    def rank_score(self, span: Span) -> float:
        if self.moments == "windows":
            return span.peak
        return span.peak + self.config.contrast * (span.peak - span.floor)

    def speech_scores(
        self, query: str, ranking: np.ndarray, videos: list[Video], times: np.ndarray
    ) -> tuple[np.ndarray, list[Segment]]:
        """What speech adds to each frame's ranking score, and the matching segments."""
        if not self.library.has_speech():
            return np.zeros_like(ranking), []
        hits = self.library.speech_hits(query)
        said = frame_speech(times, _rows_of(videos), hits, self.speech)
        return self.speech.weight * said, hits

    def sound_scores(
        self, query: str, videos: list[Video], times: np.ndarray, heard: np.ndarray | None = None
    ) -> np.ndarray:
        """For each frame, CLAP's score of the window around it, standardised over the library (0 without sound).
        `heard` gives CLAP's cosine of every window instead of embedding the query (tests)."""
        if not self.library.has_sounds():
            return np.zeros(len(times), dtype=np.float32)
        ids, starts, emb = self.library.sound_windows()
        if heard is None:
            heard = emb @ self.library.listener.clap.encode_texts([query])[0]
        length = self.sound.length
        cos = sounds.frame_scores(times, _rows_of(videos), ids, starts, heard, length)
        return sounds.standardised(cos)

    def search(
        self, query: str, k: int = 10, scores: dict[str, np.ndarray] | None = None, heard: np.ndarray | None = None
    ) -> list[Hit]:
        snapshot = self.library.snapshot()
        videos, embs, times = snapshot
        if not videos:
            return []
        query = self.searched_as(query)
        parts = order.clauses(query)
        head = order.head_for(self.models[0]) if parts else None
        clause_emb = self.library.encoder_for(self.models[0]).encode_texts(parts) if parts and head else None
        raw = self.frame_scores(query) if scores is None else scores
        ranking = self.in_context(self.ranking_scores(raw), raw, snapshot)
        extra, segments = self.speech_scores(query, ranking, videos, times)
        # what is heard and what is seen are added as standardised scores, with the tuned weight
        loud = self.sound_scores(query, videos, times, heard)
        ranking = ranking + extra + self.sound.weight * float(ranking.std()) * loud
        first = raw[self.models[0]]
        prob = self.library.encoder.probability
        best_of = video_best(ranking, videos)
        shortlist = np.argsort(-best_of)[: self.config.shortlist]
        # two events in order: the head places them, one moment per video. Each such video's hit scores its
        # best score, so only the first k videos can be returned: the head reads those, all at once.
        placed = {}
        if head is not None and clause_emb is not None:
            to_place = [i for i in shortlist if videos[i].duration > 0][:k]
            reads = []
            for i in to_place:
                v = videos[i]
                rows, seconds = order.each_second(times[v.start : v.start + v.count])
                reads.append((to_float32(embs[self.models[0]][v.start : v.start + v.count])[rows], seconds))
            placed = dict(zip(to_place, head.place_many(reads, clause_emb), strict=True)) if to_place else {}
        hits = []
        for i in shortlist:
            v = videos[i]
            t, r = times[v.start : v.start + v.count], first[v.start : v.start + v.count]
            g = ranking[v.start : v.start + v.count]
            if head is not None and v.duration > 0:
                if i not in placed:
                    continue
                start, end, _ = placed[i]
                inside = np.flatnonzero((t >= start) & (t < end))
                inside = inside if len(inside) else np.arange(len(t))
                frame = inside[np.argmax(g[inside])]
                hits.append(
                    Hit(
                        v.path,
                        start,
                        end,
                        score=float(best_of[i]),
                        confidence=prob(float(r[inside].max())),
                        video_id=v.id,
                        at=float(t[frame]),
                        heard=float(loud[v.start + frame]),
                    )
                )
                continue
            for s in self.video_moments(v, ranking, times):
                inside = np.flatnonzero((t >= s.start) & (t < s.end))
                inside = inside if len(inside) else np.arange(len(t))
                top = r[inside].max()
                frame = inside[np.argmax(g[inside])]
                hit = Hit(
                    v.path,
                    s.start,
                    s.end,
                    score=self.rank_score(s),
                    confidence=prob(float(top)),
                    video_id=v.id,
                    at=float(t[frame]),
                    photo=v.duration == 0,
                    heard=float(loud[v.start + frame]),
                )
                hits.append(hit)
        hits.sort(key=lambda h: -h.score)
        return [self._with_quote(h, segments) for h in hits[:k]]

    def _with_quote(self, hit: Hit, segments: list[Segment]) -> Hit:
        """The best matching segment said during the moment, if any."""
        pad = self.speech.pad
        near = [s for s in segments if s[0] == hit.video_id and s[1] <= hit.end + pad and s[2] >= hit.start - pad]
        return replace(hit, said=max(near, key=lambda s: s[3])[4]) if near else hit
