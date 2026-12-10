import numpy as np

from whenframe.context import clips_shift, fuse, layout


def test_a_clip_averages_its_seconds_each_shown_by_the_last_frame_kept():
    # frames kept at 0, 1, 2 and 5 s: seconds 3 and 4 showed the frame of 2 s
    clips = layout(np.array([0.0, 1.0, 2.0, 5.0]), starts=[0], counts=[4], width=4)
    v = np.array([1.0, 2.0, 3.0, 4.0])
    assert clips.count == 2  # [0, 4) and [2, 6)
    assert np.allclose(clips.mean(v), [(1 + 2 + 3 + 3) / 4, (3 + 3 + 3 + 4) / 4])


def test_the_last_clip_ends_with_the_video():
    clips = layout(np.arange(7.0), starts=[0], counts=[7], width=4)
    assert clips.count == 3  # [0, 4), [2, 6) and [3, 7)
    assert np.isclose(clips.mean(np.arange(7.0))[-1], (3 + 4 + 5 + 6) / 4)


def test_spreading_keeps_a_constant_score_and_each_video_to_itself():
    times = np.concatenate([np.arange(30.0), np.arange(8.0)])
    clips = layout(times, starts=[0, 30], counts=[30, 8], width=4)
    v = np.concatenate([np.full(30, 0.2), np.full(8, -0.5)])
    assert np.allclose(clips.spread(clips.mean(v), len(v)), v)


def test_a_photo_keeps_its_own_score():
    clips = layout(np.array([0.0]), starts=[0], counts=[1], width=4)
    assert np.allclose(clips.spread(clips.mean(np.array([0.7])), 1), [0.7])


def test_a_frame_takes_the_clips_around_it():
    clips = layout(np.arange(10.0), starts=[0], counts=[10], width=4)
    v = np.zeros(10)
    v[9] = 1.0
    out = clips.spread(clips.mean(v), 10)
    # only the last clip, [6, 10), holds the last second: a quarter of it; the frames before take less of it
    assert out[:6].max() == 0
    assert 0 < out[6] < out[7] < out[8] == out[9] == 0.25


def test_a_clip_is_as_long_as_the_mean_of_its_pictures():
    emb = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    clips = layout(np.arange(4.0), starts=[0], counts=[4], width=4)
    assert clips.count == 1
    assert np.allclose(clips.lengths(emb), [np.linalg.norm(emb.mean(axis=0))])


def test_a_clip_scores_the_cosine_of_its_mean_picture_less_its_frames_corrections():
    emb = np.array([[1.0, 0.0], [0.6, 0.8], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    clips = layout(np.arange(4.0), starts=[0], counts=[4], width=4)
    q = np.array([0.0, 1.0], dtype=np.float32)
    cos, correction = emb @ q, np.array([0.1, 0.0, 0.0, 0.3], dtype=np.float32)
    mean = emb.mean(axis=0)
    clip = mean @ q / np.linalg.norm(mean) - correction.mean()
    out = fuse(clips, cos, cos - correction, clips.lengths(emb), 0.5)
    assert np.allclose(out, 0.5 * (cos - correction) + 0.5 * clip, atol=1e-6)  # one clip: every frame takes it whole


def test_the_shift_given_gives_the_same_scores():
    rng = np.random.default_rng(0)
    times = np.concatenate([np.arange(25.0), np.sort(rng.choice(40, 12, replace=False)).astype(float)])
    emb = rng.normal(size=(37, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    clips = layout(times, starts=[0, 25], counts=[25, 12])
    cos, correction = emb @ rng.normal(size=8).astype(np.float32), rng.uniform(0, 0.2, 37).astype(np.float32)
    plain = fuse(clips, cos, cos - correction, clips.lengths(emb), 0.5)
    given = fuse(clips, cos, cos - correction, clips.lengths(emb), 0.5, clips_shift(clips, correction))
    assert np.allclose(plain, given, atol=1e-6)
