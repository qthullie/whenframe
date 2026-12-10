"""A video library on disk: which videos were indexed, and their frame embeddings.

Layout of a library folder:

    library.sqlite        one row per video (path, size, mtime, duration, where its frames are)
    frames.MODEL.f16      the frame embeddings of each model, float16, appended in indexing order
    times.f32             the instant (seconds) each row stands for, shared by the models
    offsets.MODEL.f32     each frame's query-bank offset (see bank.py), filled in at the first search
    config.json           the model and sampling settings the library was built with

Embeddings are only ever appended. A re-indexed or deleted video leaves dead
rows behind, which `compact()` removes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import bank as qbank
from . import sounds, speech
from .encoder import MODEL, Encoder
from .half import float32_copy, memory_budget
from .video import RepeatFilter, VideoError, is_photo, iter_frames, probe, read_photo, thumbnails

# what transcribes a video, given its path and duration: (start, end, text) of each stretch of speech
Transcribe = Callable[[str, float], list[tuple[float, float, str]]]


@dataclass
class Settings:
    model: str = MODEL
    fps: float = 1.0
    dedup: float = 4.0  # 0 encodes every sampled frame
    max_gap: int = 4
    speech: str = ""  # Whisper model transcribing the videos ("base", "small"), or "" for none
    photos: bool = True  # photos are indexed with the videos, each as a single frame
    sounds: bool = False  # CLAP embeds windows of the sound tracks, to search what is heard

    @property
    def models(self) -> tuple[str, ...]:
        return (self.model,)


class EarlierLibrary(ValueError):
    """A library indexed by a version of whenframe before 0.2, with models it no longer ships."""


@dataclass(frozen=True)
class Video:
    id: int
    path: str
    duration: float
    start: int  # first row in the frame files
    count: int


Snapshot = tuple[list[Video], dict[str, np.ndarray], np.ndarray]  # videos, {model: embeddings}, times


# the models of whenframe before 0.2; a library indexed with them must be indexed again
RETIRED = (
    "siglip2-base",
    "siglip2-b32",
    "siglip2-so400m",
    "mobileclip-s2",
    "pe-core-b16",
    "pe-core-l14-224",
    "pe-core-s16-240",
)
COMPACT_ABOVE = 0.25  # share of dead rows in the frame files that is worth a compaction
MTIME_TOLERANCE = 1e-6  # seconds: a file whose time moved more than this has changed

SCHEMA = """
create table if not exists videos (
    id integer primary key,
    path text unique not null,
    size integer not null,
    mtime real not null,
    duration real not null,
    start integer not null,
    count integer not null,
    indexed_at real not null
);
"""


class Library:
    def __init__(
        self,
        folder: str | Path,
        settings: Settings | None = None,
        encoder: Encoder | None = None,
        encoders: dict[str, Encoder] | None = None,
        transcriber: Transcribe | None = None,
        listener: sounds.Listener | None = None,
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        cfg = self.folder / "config.json"
        if cfg.exists():
            found = json.loads(cfg.read_text(encoding="utf-8"))
            if "+" in found.get("model", "") or found.get("temporal") or found.get("model") in RETIRED:
                raise EarlierLibrary(
                    f"{self.folder} was indexed by an earlier whenframe, with {found['model']}; "
                    "whenframe now has one model, free to use: index the videos again into a new "
                    "library (whenframe --library NEW_FOLDER index ...)"
                )
            stored = Settings(**found)
            if settings and settings != stored:
                raise ValueError(f"{self.folder} was built with {stored}; use a new folder for other settings")
            self.settings = stored
        else:
            self._save_settings(settings or Settings())
        # `whenframe serve` reads the library from several threads; writes come from one indexer
        self.db = sqlite3.connect(self.folder / "library.sqlite", check_same_thread=False)
        self.db.executescript(SCHEMA + speech.SCHEMA + sounds.SCHEMA)
        self._transcriber = transcriber  # speech.Transcriber, made when first needed
        self._listener = listener  # sounds.Listener, made when first needed
        # (video ids, window starts, embeddings) of every window heard, loaded at the first search
        self._heard: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._lock = threading.RLock()
        self._encoders = dict(encoders or {})
        if encoder is not None:
            self._encoders[self.settings.models[0]] = encoder
        self._cache: Snapshot | None = None
        self.generation = 0  # counts the changes to the frame files: a search's cached corrections follow it

    def enable_speech(self, size: str) -> None:
        """Transcribe this library's videos with Whisper `size` from now on (and those not transcribed yet)."""
        if size not in speech.WHISPER:
            raise ValueError(f"unknown Whisper model {size!r}; one of {', '.join(speech.WHISPER)}")
        if self.settings.speech != size:
            self._save_settings(replace(self.settings, speech=size))

    def enable_sounds(self) -> None:
        """Embed the sound tracks of this library's videos with CLAP from now on (and of those not done yet)."""
        if not self.settings.sounds:
            self._save_settings(replace(self.settings, sounds=True))

    def _save_settings(self, settings: Settings) -> None:
        self.settings = settings
        (self.folder / "config.json").write_text(json.dumps(asdict(settings), indent=1), encoding="utf-8")

    @property
    def listener(self) -> sounds.Listener:
        if self._listener is None:
            self._listener = sounds.Listener()
        return self._listener

    @property
    def transcriber(self) -> Transcribe:
        if self._transcriber is None:
            self._transcriber = speech.Transcriber(self.settings.speech)
        return self._transcriber

    def encoder_for(self, model: str) -> Encoder:
        with self._lock:  # `serve --watch` indexes and searches from two threads: one encoder each model
            if model not in self._encoders:
                self._encoders[model] = Encoder(model)
            return self._encoders[model]

    @property
    def encoder(self) -> Encoder:
        """The first model's encoder."""
        return self.encoder_for(self.settings.models[0])

    def _rows(self) -> int:
        f = self.folder / "times.f32"
        return f.stat().st_size // 4 if f.exists() else 0

    def needs_work(self, path: Path) -> bool:
        """Whether the file is new or changed, or still to be transcribed or heard."""
        return self.needs_indexing(path) or self.needs_transcript(path) or self.needs_sounds(path)

    def needs_indexing(self, path: Path) -> bool:
        st = path.stat()
        with self._lock:
            row = self.db.execute("select size, mtime from videos where path = ?", (str(path),)).fetchone()
        return row is None or row[0] != st.st_size or abs(row[1] - st.st_mtime) > MTIME_TOLERANCE

    def needs_transcript(self, path: Path) -> bool:
        if not self.settings.speech or is_photo(path):
            return False
        with self._lock:
            row = self.db.execute(
                "select t.model from videos v left join transcribed t on t.video_id = v.id where v.path = ?",
                (str(path),),
            ).fetchone()
        return row is None or row[0] != self.settings.speech

    @property
    def sound_config(self) -> sounds.SoundConfig:
        return self._listener.config if self._listener is not None else sounds.SoundConfig()

    def needs_sounds(self, path: Path) -> bool:
        if not self.settings.sounds or is_photo(path):
            return False
        with self._lock:
            row = self.db.execute(
                "select h.length from videos v left join heard h on h.video_id = v.id where v.path = ?", (str(path),)
            ).fetchone()
        return row is None or row[0] != self.sound_config.length

    def add(self, path: str | Path) -> Video | None:
        """Index one video, unless it is already indexed and unchanged; transcribe it and embed its sound track
        too if the library does."""
        path = Path(path).resolve()
        video = None
        if self.needs_indexing(path):
            st = path.stat()  # before reading it: a file changed while it is read is read again next time
            with self._lock:
                before = self.db.execute("select id from videos where path = ?", (str(path),)).fetchone()
            video = self._add_frames(path, st)
            if before:  # a changed file: what was heard and said in the old one goes
                with self._lock:
                    for table in ("heard", "transcribed"):
                        self.db.execute(f"delete from {table} where video_id = ?", before)
                    self.db.commit()
        if self.needs_sounds(path):
            video = video or self._video(path)
            heard = self.listener(str(path), video.duration)
            with self._lock:
                self.db.execute("delete from sound where video_id = ?", (video.id,))
                self.db.executemany(
                    "insert into sound (video_id, start, emb) values (?, ?, ?)",
                    [(video.id, s, e.astype(np.float16).tobytes()) for s, e in heard],
                )
                self.db.execute(
                    "insert or replace into heard (video_id, length, at) values (?, ?, ?)",
                    (video.id, self.sound_config.length, time.time()),
                )
                self.db.commit()
                self._heard = None
        if self.needs_transcript(path):
            video = video or self._video(path)
            said = self.transcriber(str(path), video.duration)
            with self._lock:
                self.db.execute("delete from speech where video_id = ?", (video.id,))
                self.db.executemany(
                    "insert into speech (video_id, start, end, text) values (?, ?, ?, ?)",
                    [(video.id, a, b, text) for a, b, text in said],
                )
                self.db.execute(
                    "insert or replace into transcribed (video_id, model, at) values (?, ?, ?)",
                    (video.id, self.settings.speech, time.time()),
                )
                self.db.commit()
        return video

    def _video(self, path: Path) -> Video:
        with self._lock:
            row = self.db.execute(
                "select id, path, duration, start, count from videos where path = ?", (str(path),)
            ).fetchone()
        return Video(*row)

    def speech_hits(self, query: str) -> list[speech.Segment]:
        """Segments of speech matching the query (speech.segment_scores)."""
        with self._lock:
            return speech.segment_scores(self.db, query)

    def has_speech(self) -> bool:
        with self._lock:
            return self.db.execute("select 1 from speech limit 1").fetchone() is not None

    def sound_windows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(video ids, starts, CLAP embeddings) of every window heard, loaded once until the library changes."""
        with self._lock:
            if self._heard is None:
                rows = self.db.execute("select video_id, start, emb from sound order by id").fetchall()
                emb = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float16).reshape(len(rows), -1)
                self._heard = (
                    np.array([r[0] for r in rows], dtype=np.int64),
                    np.array([r[1] for r in rows], dtype=np.float64),
                    emb.astype(np.float32),
                )
            return self._heard

    def has_sounds(self) -> bool:
        with self._lock:
            return self.db.execute("select 1 from sound limit 1").fetchone() is not None

    def _add_frames(self, path: Path, st: os.stat_result) -> Video:
        if is_photo(path):
            return self._add_photo(path, st)
        info = probe(path)
        s = self.settings
        encoders = [self.encoder_for(m) for m in s.models]
        sizes = list(dict.fromkeys(e.size for e in encoders))  # one decode per input size
        streams = [iter_frames(path, s.fps, size) for size in sizes]
        repeats = RepeatFilter(s.dedup, s.max_gap) if s.dedup > 0 else None
        kept_embs: dict[str, list[np.ndarray]] = {m: [] for m in s.models}
        kept_times: list[np.ndarray] = []
        seen = 0
        try:
            for chunks in zip(*streams, strict=False):
                n = min(len(frames) for _, frames in chunks)
                by_size = {size: frames[:n] for size, (_, frames) in zip(sizes, chunks, strict=True)}
                times = chunks[0][0][:n]
                seen += n
                # the first model's frames decide what is kept, for every model, so the rows stay aligned
                keep = repeats(thumbnails(by_size[encoders[0].size])) if repeats else np.arange(n)
                if len(keep):
                    for model, enc in zip(s.models, encoders, strict=True):
                        kept_embs[model].append(enc.encode_images(by_size[enc.size][keep]).astype(np.float16))
                    kept_times.append(times[keep].astype(np.float32))
        finally:
            for stream in streams:
                stream.close()
        if not seen:
            raise VideoError(f"{path}: no frame decoded")
        embs = {m: np.concatenate(e) for m, e in kept_embs.items()}
        times = np.concatenate(kept_times)
        return self._store(path, st, embs, times, info.duration or float(seen / s.fps))

    def _add_photo(self, path: Path, st: os.stat_result) -> Video:
        """A photo is a video of one frame and no duration: its moment is the photo itself."""
        embs = {}
        for model in self.settings.models:
            enc = self.encoder_for(model)
            embs[model] = enc.encode_images(read_photo(path, enc.size)).astype(np.float16)
        return self._store(path, st, embs, np.zeros(1, dtype=np.float32), 0.0)

    def _store(
        self, path: Path, st: os.stat_result, embs: dict[str, np.ndarray], times: np.ndarray, duration: float
    ) -> Video:
        s = self.settings
        with self._lock:  # readers see the video with all its rows, or not at all
            start = self._rows()
            for model in s.models:
                with open(self.folder / f"frames.{model}.f16", "ab") as f:
                    f.write(embs[model].astype(np.float16).tobytes())
            with open(self.folder / "times.f32", "ab") as f:
                f.write(times.tobytes())
            self.db.execute(
                "insert into videos (path, size, mtime, duration, start, count, indexed_at)"
                " values (?, ?, ?, ?, ?, ?, ?)"
                " on conflict(path) do update set size=excluded.size, mtime=excluded.mtime,"
                " duration=excluded.duration, start=excluded.start, count=excluded.count,"
                " indexed_at=excluded.indexed_at",
                (str(path), st.st_size, st.st_mtime, duration, start, len(times), time.time()),
            )
            self.db.commit()
            self._cache = None
            self.generation += 1
            vid = self.db.execute("select id from videos where path = ?", (str(path),)).fetchone()[0]
            for model in s.models:  # the query bank's correction of the new frames, now rather than at a search
                bank = qbank.load(model)
                if bank is not None:
                    self._offsets(model, bank, qbank.beta(model))
        return Video(vid, str(path), duration, start, len(times))

    def add_many(
        self, paths: Iterable[str | Path], on_done: Callable[[Path, Video | None, Exception | None], None] | None = None
    ) -> None:
        for p in paths:
            try:
                v = self.add(p)
                err = None
            except (VideoError, OSError) as e:
                v, err = None, e
            if on_done:
                on_done(Path(p), v, err)

    def remove(self, path: str | Path) -> None:
        with self._lock:
            row = self.db.execute("select id from videos where path = ?", (str(Path(path).resolve()),)).fetchone()
            if row:
                for table in ("speech", "transcribed", "sound", "heard"):
                    self.db.execute(f"delete from {table} where video_id = ?", row)
                self.db.execute("delete from videos where id = ?", row)
            self.db.commit()
            self._cache = None
            self.generation += 1
            self._heard = None

    def dead_rows(self) -> int:
        """Rows left behind by re-indexed or removed videos."""
        with self._lock:
            return self._rows() - sum(v.count for v in self.videos())

    def compact(self) -> None:
        """Rewrite the embedding files without rows that no video points to any more."""
        with self._lock:
            self._compact()

    def compact_if_needed(self, share: float = COMPACT_ABOVE) -> bool:
        """Compact when more than `share` of the rows are dead; True if it did."""
        with self._lock:
            rows = self._rows()
            if not rows or self.dead_rows() <= share * rows:
                return False
            self._compact()
            return True

    def _compact(self) -> None:
        """Every file is written anew beside the old one first, then each is put in its place."""
        videos = self.videos()
        rows = [np.arange(v.start, v.start + v.count) for v in videos]
        keep = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        times = np.fromfile(self.folder / "times.f32", dtype=np.float32)
        new: dict[str, np.ndarray | None] = {}  # by file: the rows it keeps, or None to delete it
        for model in self.settings.models:
            emb, _ = self._arrays(model)
            new[f"frames.{model}.f16"] = np.ascontiguousarray(emb[keep])
            path = self.folder / f"offsets.{model}.f32"
            if path.exists():  # the corrections move with their rows; an incomplete file is recomputed
                done = np.fromfile(path, dtype=np.float32)
                new[path.name] = done[keep] if len(done) == len(times) else None
        new["times.f32"] = times[keep]  # last: its length is the number of rows
        for name, kept in new.items():
            if kept is not None:
                kept.tofile(self.folder / f"{name}.tmp")
        del emb  # Windows refuses to replace a file while it is mapped in memory
        self._cache = None
        for name, kept in new.items():
            if kept is None:
                (self.folder / name).unlink()
            else:
                (self.folder / f"{name}.tmp").replace(self.folder / name)
        starts = np.cumsum([0, *(v.count for v in videos)])[:-1]  # each video's first row in the new files
        self.db.executemany(
            "update videos set start = ? where id = ?", [(int(s), v.id) for s, v in zip(starts, videos, strict=True)]
        )
        self.db.commit()
        self._cache = None
        self.generation += 1

    def videos(self) -> list[Video]:
        with self._lock:
            rows = self.db.execute("select id, path, duration, start, count from videos order by start").fetchall()
        return [Video(*r) for r in rows]

    def _arrays(self, model: str) -> tuple[np.ndarray, np.ndarray]:
        n = self._rows()
        if n == 0:
            return np.zeros((0, 0), np.float16), np.zeros(0, np.float32)
        path = self.folder / f"frames.{model}.f16"
        dim = path.stat().st_size // (2 * n)
        emb = np.memmap(path, dtype=np.float16, mode="r", shape=(n, dim))
        times = np.fromfile(self.folder / "times.f32", dtype=np.float32)
        return emb, times

    def snapshot(self) -> Snapshot:
        """(videos, {model: embeddings}, times), loaded once and reused until the library changes.

        The embeddings are copied into memory as float32 when they fit in half.memory_budget(),
        so a search is one product per model. A larger library stays float16 and mapped from its
        files: the system keeps in memory what it can, and a search converts a block at a time
        (search.scores), slower but within the memory.
        """
        with self._lock:
            if self._cache is None:
                arrays = {model: self._arrays(model)[0] for model in self.settings.models}
                fits = sum(a.shape[0] * a.shape[1] * 4 for a in arrays.values()) <= memory_budget()
                embs = {model: float32_copy(a) if fits else a for model, a in arrays.items()}
                _, times = self._arrays(self.settings.models[0])
                self._cache = (self.videos(), embs, times)
            return self._cache

    def offsets(self, model: str, bank: np.ndarray, beta: float) -> np.ndarray:
        """The query-bank offset of every row for one model, computed once for rows that lack one."""
        with self._lock:
            return self._offsets(model, bank, beta)

    def _offsets(self, model: str, bank: np.ndarray, beta: float) -> np.ndarray:
        emb, _ = self._arrays(model)
        path, meta = self.folder / f"offsets.{model}.f32", self.folder / f"offsets.{model}.json"
        key = {"bank": qbank.digest(bank), "beta": beta}
        done = np.zeros(0, dtype=np.float32)
        if path.exists() and meta.exists() and json.loads(meta.read_text()) == key:
            done = np.fromfile(path, dtype=np.float32)
        if len(done) > len(emb):
            done = done[:0]
        if len(done) < len(emb):
            new = qbank.offsets(emb[len(done) :], bank, beta)
            if len(done):  # only the new rows are written
                with open(path, "ab") as f:
                    f.write(new.tobytes())
            else:
                new.tofile(path)
                meta.write_text(json.dumps(key))
            done = np.concatenate([done, new])
        return done

    def stats(self) -> dict[str, Any]:
        """What the library holds, as `whenframe stats` and the page's /api/stats report it (JSON values)."""
        videos = self.videos()
        files = [*self.folder.glob("frames.*.f16"), self.folder / "times.f32"]
        return {
            "videos": sum(not is_photo(v.path) for v in videos),
            "photos": sum(is_photo(v.path) for v in videos),
            "hours": sum(v.duration for v in videos) / 3600,
            "embeddings": sum(v.count for v in videos),
            "index_bytes": sum(f.stat().st_size for f in files if f.exists()),
            "speech_segments": self.db.execute("select count(*) from speech").fetchone()[0],
            "sound_windows": self.db.execute("select count(*) from sound").fetchone()[0],
            "settings": asdict(self.settings),
        }
