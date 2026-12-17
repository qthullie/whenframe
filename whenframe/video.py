"""Reading frames and sound out of video files with ffmpeg.

Frames are decoded, resampled in time and resized by ffmpeg itself and arrive
as raw RGB bytes, so nothing else in the package touches a codec.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp", ".mts", ".m2ts", ".mpg", ".mpeg", ".wmv"}
# read by ffmpeg as well; HEIC and HEIF only where ffmpeg was built to read them
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".tif", ".tiff", ".bmp"}
# In its media folder, next to the originals in upload/ and library/, Immich keeps thumbnails, transcoded
# videos, profile pictures and database backups, each folder marked by an .immich file: not worth indexing
IMMICH_COPIES = frozenset({"thumbs", "encoded-video", "profile", "backups"})
QUIET = ("-v", "error", "-nostdin")  # report errors only, and leave stdin alone
RAW_RGB = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-")  # frames as RGB bytes on stdout


class VideoError(RuntimeError):
    pass


@dataclass(frozen=True)
class VideoInfo:
    duration: float


def probe(path: str | Path) -> VideoInfo:
    entries = "stream=duration:format=duration"
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, check=False, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise VideoError(f"{path}: {out.stderr.strip() or 'ffprobe failed'}")
    meta = json.loads(out.stdout)
    streams = meta.get("streams") or []
    if not streams:
        raise VideoError(f"{path}: no video stream")
    s = streams[0]
    duration = float(s.get("duration") or meta.get("format", {}).get("duration") or 0.0)
    return VideoInfo(duration)


def iter_frames(
    path: str | Path, fps: float = 1.0, size: int = 224, chunk: int = 256, seconds: float | None = None
) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
    """Frames at a fixed rate, squashed to size x size as the encoder expects, `chunk` at a time.

    Yields (times, frames): times in seconds, frames as uint8 (n, size, size, 3).
    The fps filter takes the frame nearest to each tick of the new clock, so the
    i-th output frame stands for the instant i / fps. Memory stays bounded by
    the chunk, whatever the length of the video. `seconds` stops reading there.
    """
    limit = ["-t", f"{seconds:g}"] if seconds else []
    resample = f"fps={fps},scale={size}:{size}:flags=bilinear"
    cmd = ["ffmpeg", *QUIET, *limit, "-i", str(path), "-an", "-sn", "-vf", resample, *RAW_RGB]
    frame_bytes = size * size * 3
    done = 0
    with tempfile.TemporaryFile() as err, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err) as proc:
        assert proc.stdout is not None  # stdout=PIPE
        while True:
            buf = proc.stdout.read(frame_bytes * chunk)
            n = len(buf) // frame_bytes
            if n:
                frames = np.frombuffer(buf[: n * frame_bytes], dtype=np.uint8).reshape(n, size, size, 3)
                yield np.arange(done, done + n) / fps, frames
                done += n
            if n < chunk:
                break
        if proc.wait() != 0:
            err.seek(0)
            raise VideoError(f"{path}: {err.read().decode(errors='replace').strip() or 'ffmpeg failed'}")


def thumbnails(frames: np.ndarray) -> np.ndarray:
    """16x16 grey versions of the frames, float32 on the 0-255 scale."""
    n, h, w, _ = frames.shape
    kh, kw = h // 16, w // 16
    grey = frames[:, : kh * 16, : kw * 16].mean(axis=3, dtype=np.float32)
    return grey.reshape(n, 16, kh, 16, kw).mean(axis=(2, 4))


class RepeatFilter:
    """Decides which frames are worth encoding, chunk after chunk of one video.

    A frame is kept when it differs from the last kept one (mean absolute
    difference of the thumbnails above `threshold`), or when `max_gap` frames
    in a row were skipped. Still shots, which are common in home videos, then
    cost one embedding instead of one per second.
    """

    def __init__(self, threshold: float = 4.0, max_gap: int = 4):
        self.threshold = threshold
        self.max_gap = max_gap
        self._last = None
        self._skipped = 0

    def __call__(self, thumbs: np.ndarray) -> np.ndarray:
        keep = []
        for i, t in enumerate(thumbs):
            if self._last is None or self._skipped >= self.max_gap or np.abs(t - self._last).mean() > self.threshold:
                keep.append(i)
                self._last = t
                self._skipped = 0
            else:
                self._skipped += 1
        return np.asarray(keep, dtype=np.int64)


def read_audio(path: str | Path, rate: int, start: float = 0.0, seconds: float | None = None) -> np.ndarray:
    """The sound track from `start`, mono at `rate` Hz, float32; empty when there is none."""
    limit = ["-t", f"{seconds:.3f}"] if seconds is not None else []
    mono = ["-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]  # one channel of float32 on stdout
    cmd = ["ffmpeg", *QUIET, "-ss", f"{start:.3f}", *limit, "-i", str(path), *mono]
    run = subprocess.run(cmd, capture_output=True, check=False)
    if run.returncode == 0:
        return np.frombuffer(run.stdout, dtype=np.float32)
    err = run.stderr.decode(errors="replace").strip()
    if "does not contain any stream" in err:  # no sound track
        return np.zeros(0, np.float32)
    raise VideoError(f"{path}: {err or 'ffmpeg failed'}")


def is_photo(path: str | Path) -> bool:
    return Path(path).suffix.lower() in PHOTO_EXTENSIONS


def read_photo(path: str | Path, size: int = 224) -> np.ndarray:
    """A photo as a single frame (1, size, size, 3), squashed like video frames and turned as its EXIF says."""
    scale = f"scale={size}:{size}:flags=bilinear"
    cmd = ["ffmpeg", *QUIET, "-i", str(path), "-frames:v", "1", "-vf", scale, *RAW_RGB]
    run = subprocess.run(cmd, capture_output=True, check=False)
    n = size * size * 3
    if run.returncode != 0 or len(run.stdout) < n:
        raise VideoError(f"{path}: {run.stderr.decode(errors='replace').strip() or 'not a photo ffmpeg can read'}")
    return np.frombuffer(run.stdout[:n], dtype=np.uint8).reshape(1, size, size, 3)


def _files(folder: Path) -> Iterator[Path]:
    """The files under a folder, except in the folders where Immich keeps its own copies."""
    for here, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if not (d in IMMICH_COPIES and os.path.isfile(os.path.join(here, d, ".immich")))]
        yield from (Path(here, name) for name in files)


def find_media(paths: list[str | Path], photos: bool = True) -> list[Path]:
    """The videos under these folders or among these files, and the photos too unless photos=False."""
    kinds = VIDEO_EXTENSIONS | PHOTO_EXTENSIONS if photos else VIDEO_EXTENSIONS
    found: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found.extend(sorted(f for f in _files(p) if f.suffix.lower() in kinds and f.is_file()))
        elif p.is_file() and p.suffix.lower() in kinds:
            found.append(p)
    return found
