"""The indexing and search path end to end, on tiny generated videos and a toy encoder."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from whenframe import Library, SearchConfig, Searcher, Settings
from whenframe.video import RepeatFilter, drop_repeats, iter_frames, sample_frames, thumbnails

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
        return 1 / (1 + np.exp(-10 * (cos - 0.5)))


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


def test_sampling_and_repeats(videos):
    times, frames = sample_frames(videos / "a.mp4", fps=1.0, size=32)
    assert len(frames) == 15 and times[3] == 3.0
    keep = drop_repeats(frames, threshold=4.0, max_gap=100)
    assert keep.tolist() == [0, 6, 9]  # grey, then red, then grey again


def test_onnx_runtime_telemetry_is_off_unless_asked_for():
    import os
    import sys

    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    code = "import os, whenframe; print(os.environ.get('ORT_DISABLE_TELEMETRY'))"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "1"


def test_reading_can_stop_early(videos):
    times, frames = sample_frames(videos / "a.mp4", fps=1.0, size=32, seconds=5)
    assert len(frames) == 5 and times[-1] == 4.0


def test_frames_read_in_chunks_give_the_same_frames_and_choices(videos):
    times, frames = sample_frames(videos / "a.mp4", fps=1.0, size=32)
    repeats = RepeatFilter(threshold=4.0, max_gap=2)
    chunks = list(iter_frames(videos / "a.mp4", fps=1.0, size=32, chunk=4))
    assert [len(f) for _, f in chunks] == [4, 4, 4, 3]
    assert np.array_equal(np.concatenate([f for _, f in chunks]), frames)
    kept = np.concatenate([t[repeats(thumbnails(f))] for t, f in chunks])
    assert kept.tolist() == times[drop_repeats(frames, threshold=4.0, max_gap=2)].tolist()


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


def test_two_models_index_the_same_frames_and_are_searched_together(videos, tmp_path):
    lib = Library(tmp_path / "lib", Settings(model="toy+toy2"),
                  encoders={"toy": ToyEncoder(32), "toy2": ToyEncoder(48)})  # fmt: skip
    for name in ("a", "b", "c"):
        lib.add(videos / f"{name}.mp4")
    _, embs, times = lib.snapshot()
    assert set(embs) == {"toy", "toy2"} and len(embs["toy"]) == len(embs["toy2"]) == len(times)
    hit = Searcher(lib, SearchConfig(window=4.0)).search("blue", k=1)[0]
    assert hit.path.endswith("c.mp4") and hit.start >= 3.0
    lib.remove(videos / "a.mp4")
    lib.compact()
    _, embs, times = lib.snapshot()
    assert len(embs["toy"]) == len(embs["toy2"]) == len(times) == sum(v.count for v in lib.videos())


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
    np.testing.assert_allclose(np.fromfile(path, dtype=np.float32), qbank.offsets(embs["toy"], bank, 50.0),
                               atol=1e-6)  # fmt: skip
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


def test_a_temporal_model_rewrites_the_frames_of_videos_not_photos(videos, tmp_path):
    from test_temporal import params

    from whenframe import temporal

    make_photo = videos / "d.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x00ff00:s=64x64:d=1",
                    "-frames:v", "1", str(make_photo)], check=True)  # fmt: skip
    plain = Library(tmp_path / "plain", Settings(model="toy"), encoder=ToyEncoder())
    lib = Library(tmp_path / "lib", Settings(model="toy", temporal="toy-temporal"), encoder=ToyEncoder())
    lib._temporal = params(np.random.default_rng(0), dim=3)  # no such model is installed: a toy one
    for name in ("a.mp4", "d.jpg"):
        plain.add(videos / name)
        lib.add(videos / name)
    (video, photo), raw, times = plain.videos(), plain.snapshot()[1]["toy"], plain.snapshot()[2]
    new = lib.snapshot()[1]["toy"]
    rows = slice(video.start, video.start + video.count)
    expected = temporal.apply(lib._temporal, raw[rows], times[rows])
    assert np.allclose(new[rows], expected, atol=2e-3)  # stored as float16
    assert not np.allclose(new[rows], raw[rows], atol=1e-2)
    assert np.array_equal(new[photo.start], raw[photo.start])
    with pytest.raises(ValueError, match="not installed"):
        Library(tmp_path / "lib", encoder=ToyEncoder()).temporal_model  # noqa: B018


def test_each_model_goes_through_its_own_temporal_model(videos, tmp_path):
    from test_temporal import params

    from whenframe import temporal

    assert Settings(model="a+b", temporal="t").temporal_models == {"a": "t"}  # one name: the first model's
    assert Settings(model="a+b", temporal="t+u").temporal_models == {"a": "t", "b": "u"}
    encoders = {"toy": ToyEncoder(32), "toy2": ToyEncoder(48)}
    plain = Library(tmp_path / "plain", Settings(model="toy+toy2"), encoders=dict(encoders))
    lib = Library(tmp_path / "lib", Settings(model="toy+toy2", temporal="t-toy+t-toy2"), encoders=dict(encoders))
    lib._temporal = params(np.random.default_rng(0), dim=3)  # no such models are installed: toy ones
    lib._temporals["toy2"] = params(np.random.default_rng(1), dim=3)
    plain.add(videos / "a.mp4")
    lib.add(videos / "a.mp4")
    ((video,), (_, raw, times), (_, new, _)) = plain.videos(), plain.snapshot(), lib.snapshot()
    rows = slice(video.start, video.start + video.count)
    for model, p in (("toy", lib._temporal), ("toy2", lib._temporals["toy2"])):
        assert np.allclose(new[model][rows], temporal.apply(p, raw[model][rows], times[rows]), atol=2e-3)
    assert not np.allclose(new["toy"][rows], new["toy2"][rows], atol=1e-2)


class SentenceToy(ToyEncoder):
    """The toy encoder, reading a sentence as the mean of the colours it names."""

    def encode_texts(self, texts):
        x = np.array([np.mean([COLORS[w] for w in t.replace(",", " ").split() if w in COLORS], axis=0)
                      for t in texts], dtype=np.float64) - 100.0  # fmt: skip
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
