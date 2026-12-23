import numpy as np

from whenframe.encoder import MODEL
from whenframe.moments import flat, on_grid, smooth, spans, windows


def test_on_grid_holds_each_value_until_the_next_sample():
    times = np.array([0.0, 2.0, 5.0])
    values = np.array([1.0, 2.0, 3.0])
    grid, held = on_grid(times, values, duration=6.0, step=1.0)
    assert grid.tolist() == [0, 1, 2, 3, 4, 5]
    assert held.tolist() == [1, 1, 2, 2, 2, 3]


def test_smooth_keeps_a_constant_curve():
    assert np.allclose(smooth(np.full(20, 0.3), sigma=2.0), 0.3)


def test_a_moment_grows_around_its_peak_and_stops_at_the_background():
    grid = np.arange(0, 30, 1.0)
    curve = np.full(30, 0.1)
    curve[10:15] = [0.3, 0.6, 0.8, 0.6, 0.3]
    (s,) = spans(grid, curve, step=1.0, alpha=0.5, count=1)
    assert (s.start, s.end) == (11.0, 14.0)
    assert s.peak == 0.8 and s.floor == 0.1


def test_further_moments_do_not_overlap():
    grid = np.arange(0, 40, 1.0)
    curve = np.full(40, 0.0)
    curve[5:8] = 1.0
    curve[25:30] = 0.7
    found = spans(grid, curve, step=1.0, alpha=0.5, count=3)
    assert [(s.start, s.end) for s in found[:2]] == [(5.0, 8.0), (25.0, 30.0)]
    for a in found:
        for b in found:
            if a is not b:
                assert a.end <= b.start or b.end <= a.start


def test_short_moments_are_widened_to_the_minimum_length():
    grid = np.arange(0, 10, 0.5)
    curve = np.zeros(20)
    curve[8] = 1.0
    (s,) = spans(grid, curve, step=0.5, alpha=0.9, count=1, min_length=2.0)
    assert s.end - s.start == 2.0 and s.start <= 4.0 < s.end


def test_windows_are_centred_on_the_best_frames_and_do_not_repeat_them():
    times = np.arange(30.0)
    values = np.zeros(30)
    values[[4, 6, 20]] = [1.0, 0.9, 0.8]
    first, second = windows(times, values, duration=30.0, length=10.0, count=2)
    assert (first.start, first.end, first.peak) == (0.0, 10.0, 1.0)  # 4.5 +- 5, kept inside the video
    assert (second.start, second.end, second.peak) == (15.5, 25.5, 0.8)  # 6 is too close to 4


def test_the_query_bank_is_as_tuned_for_each_kind_of_moments():
    from whenframe import SearchConfig, Searcher

    class Bare(Searcher):  # only the parameters, no library
        def __init__(self, config):
            self.config = config

    assert Bare(SearchConfig(moments="windows"))._tuned(MODEL) == (20.0, 0.5)
    assert Bare(SearchConfig(moments="spans"))._tuned(MODEL) == (20.0, 0.5)


def test_auto_places_spans_in_libraries_of_long_videos():
    from whenframe import SearchConfig, Searcher
    from whenframe.library import Video

    class Shelf:  # only what the choice reads
        generation = 0

        def __init__(self, durations):
            self.videos = [Video(i, f"v{i}", d, 0, 1) for i, d in enumerate(durations)]

        def snapshot(self):
            return self.videos, {}, np.zeros(0)

    class Bare(Searcher):
        def __init__(self, library):
            self.config, self.library, self._moments = SearchConfig(), library, None

    assert Bare(Shelf([20.0, 30.0, 300.0])).moments == "windows"  # mostly short clips: DiDeMo's kind
    assert Bare(Shelf([45.0, 289.0, 600.0])).moments == "spans"  # mostly long videos: YouCook2's kind
    assert Bare(Shelf([0.0, 0.0, 0.0, 120.0])).moments == "spans"  # photos (no duration) do not count
    assert Bare(Shelf([45.0, 289.0]))._tuned(MODEL) == (20.0, 0.5)  # with the spans' bank strength


def test_the_model_has_the_query_bank_it_was_measured_with():
    from whenframe import bank

    b = bank.load(MODEL)
    assert b is not None and b.shape[0] == 4096


def test_each_videos_best_score_is_the_highest_of_its_own_rows():
    from whenframe.library import Video
    from whenframe.search import video_best

    rng = np.random.default_rng(0)
    scores = rng.normal(size=40).astype(np.float32)
    # out of order in the frame files, with dead rows between them, the last one ending the files
    videos = [Video(1, "b", 5.0, 20, 6), Video(0, "a", 3.0, 2, 4), Video(2, "c", 0.0, 9, 1), Video(3, "d", 9.0, 34, 6)]
    want = [scores[v.start : v.start + v.count].max() for v in videos]
    np.testing.assert_array_equal(video_best(scores, videos), want)


def test_the_default_smoothing_keeps_a_moment_whole_across_a_short_dip():
    from whenframe import SearchConfig

    grid = np.arange(0.0, 60.0, 0.5)
    curve = np.where((grid >= 20) & (grid < 40), 1.0, 0.0)
    curve[(grid >= 29.5) & (grid < 30.5)] = 0.0  # one second of the event scores low
    (raw,) = spans(grid, curve, step=0.5, alpha=0.6, count=1, min_length=1.0)
    (smoothed,) = spans(grid, smooth(curve, SearchConfig().sigma), step=0.5, alpha=0.6, count=1, min_length=1.0)
    assert (raw.start, raw.end) == (20.0, 29.5)  # stops at the dip
    assert smoothed.start <= 21.0 and smoothed.end >= 39.0  # covers the event


def test_a_curve_is_flat_when_what_matches_covers_most_of_the_video():
    grid = np.arange(0.0, 100.0, 0.5)
    most = np.where(grid < 70, 1.0, 0.0)  # the median is the high level: nothing stands above it
    some = np.where((grid >= 40) & (grid < 70), 1.0, 0.0)  # a third of the video stands out
    assert flat(most, 1.2) and not flat(some, 1.2)
    assert not flat(np.zeros(10), 1.2) and not flat(most, 0.0)
