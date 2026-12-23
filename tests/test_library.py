"""The indexing and search path end to end, on tiny generated videos and a toy encoder."""

import math
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from whenframe import Library, SearchConfig, Searcher, Settings
from whenframe.video import RepeatFilter, iter_frames, thumbnails

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

COLORS = {"red": (255, 0, 0), "green": (0, 255, 0), "blue": (0, 0, 255), "grey": (128, 128, 128)}


class ToyEncoder:
    """Embeds a frame as its mean colour and a word as the colour it names."""

    name = "toy"
    size = 32
    dim = 3

    def __init__(self, size=32):
        self.size = size

    def encode_images(self, frames):
        x = frames.reshape(len(frames), -1, 3).mean(axis=1) - 100.0
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def encode_texts(self, texts):
        x = np.array([COLORS[t] for t in texts], dtype=np.float64) - 100.0
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    def probability(self, cos):
        return 1 / (1 + math.exp(-10 * (cos - 0.5)))


def make_video(path, segments):
    """segments: [(colour, seconds), ...] -> a 10 fps mp4 of solid colour blocks."""
    parts, inputs = [], []
    for i, (name, secs) in enumerate(segments):
        r, g, b = COLORS[name]
        inputs += ["-f", "lavfi", "-i", f"color=c=0x{r:02x}{g:02x}{b:02x}:s=64x64:r=10:d={secs}"]
        parts.append(f"[{i}:v]")
    filt = "".join(parts) + f"concat=n={len(segments)}:v=1:a=0[v]"
    cmd = ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", filt, "-map", "[v]", "-pix_fmt", "yuv420p", path]
    subprocess.run(cmd, check=True)


@pytest.fixture
def videos(tmp_path):
    make_video(str(tmp_path / "a.mp4"), [("grey", 6), ("red", 3), ("grey", 6)])
    make_video(str(tmp_path / "b.mp4"), [("green", 4), ("grey", 8)])
    make_video(str(tmp_path / "c.mp4"), [("grey", 5), ("blue", 5)])
    return tmp_path


def read_all(path, **options):
    """Every frame `iter_frames` reads, at once: (times, frames)."""
    parts = list(iter_frames(path, **options))
    return np.concatenate([t for t, _ in parts]), np.concatenate([f for _, f in parts])


def kept_rows(frames, threshold, max_gap):
    """The frames of a whole video that a RepeatFilter keeps."""
    return RepeatFilter(threshold, max_gap)(thumbnails(frames))


def test_sampling_and_repeats(videos):
    times, frames = read_all(videos / "a.mp4", fps=1.0, size=32)
    assert len(frames) == 15 and times[3] == 3.0
    keep = kept_rows(frames, threshold=4.0, max_gap=100)
    assert keep.tolist() == [0, 6, 9]  # grey, then red, then grey again


def test_onnx_runtime_telemetry_is_off_unless_asked_for():
    import os
    import sys

    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    code = "import os, whenframe; print(os.environ.get('ORT_DISABLE_TELEMETRY'))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"


def test_reading_can_stop_early(videos):
    times, frames = read_all(videos / "a.mp4", fps=1.0, size=32, seconds=5)
    assert len(frames) == 5 and times[-1] == 4.0


def test_frames_read_in_chunks_give_the_same_frames_and_choices(videos):
    times, frames = read_all(videos / "a.mp4", fps=1.0, size=32)
    repeats = RepeatFilter(threshold=4.0, max_gap=2)
    chunks = list(iter_frames(videos / "a.mp4", fps=1.0, size=32, chunk=4))
    assert [len(f) for _, f in chunks] == [4, 4, 4, 3]
    assert np.array_equal(np.concatenate([f for _, f in chunks]), frames)
    kept = np.concatenate([t[repeats(thumbnails(f))] for t, f in chunks])
    assert kept.tolist() == times[kept_rows(frames, threshold=4.0, max_gap=2)].tolist()


def test_search_finds_the_right_video_and_moment(videos, tmp_path):
    lib = Library(tmp_path / "lib", Settings(model="toy", dedup=4.0), encoder=ToyEncoder())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    spans = SearchConfig(moments="spans", step=0.5, sigma=0.0, alpha=0.5, min_length=1.0)
    top = Searcher(lib, spans).search("red", k=3)[0]
    assert top.path.endswith("a.mp4")
    assert 5.0 <= top.start <= 6.5 and 8.5 <= top.end <= 10.0
    top = Searcher(lib, SearchConfig(window=4.0)).search("red", k=3)[0]
    assert top.path.endswith("a.mp4") and (top.start, top.end) == (4.5, 8.5)  # 4 s around the first red frame
    assert Searcher(lib).search("blue", k=1)[0].path.endswith("c.mp4")


def test_a_video_where_the_description_holds_almost_throughout_is_one_moment(tmp_path):
    make_video(str(tmp_path / "red.mp4"), [("grey", 2), ("red", 10)])
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    lib.add(tmp_path / "red.mp4")
    config = SearchConfig(moments="spans", step=0.5, sigma=0.0, alpha=0.5, min_length=1.0)
    hits = Searcher(lib, config).search("red", k=3)
    assert [(h.start, h.end) for h in hits] == [(0.0, lib.videos()[0].duration)]
    hits = Searcher(lib, replace(config, flat=0.0)).search("red", k=3)
    assert hits[0].start >= 1.0 and len(hits) > 1  # without the rule: spans around the red part


def test_the_query_bank_marks_down_frames_that_match_everything(videos, tmp_path):
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    bank = ToyEncoder().encode_texts(["grey"] * 4)  # descriptions of a grey scene: grey frames are hubs
    plain = Searcher(lib, SearchConfig(bank=0.0), banks={"toy": bank})
    corrected = Searcher(lib, SearchConfig(bank=1.0, beta=10.0), banks={"toy": bank})
    assert plain.offsets("toy") is None
    off = corrected.offsets("toy")
    _, _, times = lib.snapshot()
    assert len(off) == len(times)
    a = lib.videos()[0]
    t = times[a.start : a.start + a.count]
    grey, red = off[a.start + np.flatnonzero(t == 0)[0]], off[a.start + np.flatnonzero(t == 6)[0]]
    assert grey > red  # a.mp4 is grey, then red from 6 s
    assert np.array_equal(lib.offsets("toy", bank, 10.0), off)  # kept on disk, not recomputed


def test_a_frame_shown_for_seconds_ranks_above_the_same_frame_flashed(tmp_path):
    make_video(str(tmp_path / "flash.mp4"), [("grey", 4), ("red", 1), ("grey", 4)])
    make_video(str(tmp_path / "held.mp4"), [("grey", 4), ("red", 4), ("grey", 4)])
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    lib.add(tmp_path / "flash.mp4")
    config = SearchConfig(window=4.0, per_video=1)
    searcher = Searcher(lib, replace(config, context=0.5))
    assert Searcher(lib, config).context_weight() == 0.0  # off for a model never tuned
    assert searcher.search("red", k=1)[0].path.endswith("flash.mp4")
    lib.add(tmp_path / "held.mp4")  # the clips are laid out again for the new state of the library
    plain = {Path(h.path).stem: h.score for h in Searcher(lib, config).search("red", k=2)}
    mixed = {Path(h.path).stem: h.score for h in searcher.search("red", k=2)}
    # the one red frame of each video is kept and matches as well; around it, red lasts 4 s in one and 1 s in the other
    assert abs(plain["held"] - plain["flash"]) < 0.05
    assert mixed["held"] - mixed["flash"] > 0.2


def test_unchanged_videos_are_not_indexed_twice_and_compaction_keeps_results(videos, tmp_path):
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    assert lib.add(videos / "a.mp4") is not None
    assert lib.add(videos / "a.mp4") is None
    lib.add(videos / "b.mp4")
    lib.remove(videos / "a.mp4")
    lib.compact()
    assert [Path(v.path).name for v in lib.videos()] == ["b.mp4"]
    assert Searcher(lib).search("green", k=1)[0].path.endswith("b.mp4")


def test_a_library_refuses_other_settings(tmp_path):
    Library(tmp_path / "lib", Settings(model="toy", fps=1.0), encoder=ToyEncoder())
    with pytest.raises(ValueError):
        Library(tmp_path / "lib", Settings(model="toy", fps=2.0), encoder=ToyEncoder())


def test_the_correction_is_computed_when_indexing_and_moves_with_its_rows(videos, tmp_path, monkeypatch):
    from whenframe import bank as qbank

    bank = ToyEncoder().encode_texts(["grey", "red", "grey"]).astype(np.float32)
    monkeypatch.setattr(qbank, "load", lambda model: bank if model == "toy" else None)
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    path = tmp_path / "lib" / "offsets.toy.f32"
    _, embs, _ = lib.snapshot()
    assert embs["toy"].dtype == np.float32  # small enough to be copied into memory
    want = qbank.offsets(embs["toy"], bank, qbank.beta("toy"))
    np.testing.assert_allclose(np.fromfile(path, dtype=np.float32), want, atol=1e-6)  # before any search
    lib.remove(videos / "a.mp4")
    lib.compact()
    _, embs, _ = lib.snapshot()
    np.testing.assert_allclose(np.fromfile(path, dtype=np.float32), qbank.offsets(embs["toy"], bank, 50.0), atol=1e-6)
    assert Searcher(lib).search("green", k=1)[0].path.endswith("b.mp4")


def test_scores_by_blocks_equal_the_whole_product():
    from whenframe.search import scores

    emb = np.random.default_rng(0).normal(size=(1000, 8)).astype(np.float16)
    q = np.random.default_rng(1).normal(size=8).astype(np.float32)
    np.testing.assert_allclose(scores(emb, q, block=64), emb.astype(np.float32) @ q, rtol=1e-6)


def test_a_library_larger_than_the_memory_budget_is_searched_from_its_files(videos, tmp_path, monkeypatch):
    lib = Library(tmp_path / "lib", Settings(model="toy"), encoder=ToyEncoder())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    found = [(h.path, h.start) for h in Searcher(lib, SearchConfig(window=4.0)).search("blue", k=3)]
    monkeypatch.setenv("WHENFRAME_MEMORY", "0")
    small = Library(tmp_path / "lib", encoder=ToyEncoder())
    _, embs, _ = small.snapshot()
    assert embs["toy"].dtype == np.float16  # mapped from the file, converted a block at a time
    assert [(h.path, h.start) for h in Searcher(small, SearchConfig(window=4.0)).search("blue", k=3)] == found


class SentenceToy(ToyEncoder):
    """The toy encoder, reading a sentence as the mean of the colours it names."""

    def encode_texts(self, texts):
        means = [np.mean([COLORS[w] for w in t.replace(",", " ").split() if w in COLORS], axis=0) for t in texts]
        x = np.array(means, dtype=np.float64) - 100.0
        return x / np.linalg.norm(x, axis=1, keepdims=True)


class PlacingHead:
    """An order head that places every moment at 1-3 s and records what it read."""

    def __init__(self):
        self.read = []

    def place_many(self, videos, texts):
        self.read += [(frames, texts, times) for frames, times in videos]
        return [(1.0, 3.0, 0.0)] * len(videos)


def test_two_events_in_order_are_placed_by_the_order_head(videos, tmp_path, monkeypatch):
    from whenframe import order

    lib = Library(tmp_path / "lib", Settings(model="toy", dedup=4.0), encoder=SentenceToy())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    head = PlacingHead()
    monkeypatch.setattr(order, "head_for", lambda model: head)
    hits = Searcher(lib, SearchConfig(translate=False)).search("grey, then blue", k=3)
    assert hits[0].path.endswith("c.mp4") and (hits[0].start, hits[0].end) == (1.0, 3.0)
    assert len({h.path for h in hits}) == len(hits)  # one moment per video
    frames, texts, times = head.read[0]
    assert len(texts) == 2 and len(frames) == len(times) and np.all(np.diff(times) == 1.0)
    plain = Searcher(lib, SearchConfig(translate=False)).search("blue", k=1)[0]
    assert (plain.start, plain.end) != (1.0, 3.0)  # one event: the usual search


def test_the_order_head_reads_only_the_videos_that_can_be_returned(videos, tmp_path, monkeypatch):
    from whenframe import order

    lib = Library(tmp_path / "lib", Settings(model="toy", dedup=4.0), encoder=SentenceToy())
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    head = PlacingHead()
    monkeypatch.setattr(order, "head_for", lambda model: head)
    hits = Searcher(lib, SearchConfig(translate=False)).search("grey, then blue", k=2)
    assert len(head.read) == 2 and len(hits) == 2
