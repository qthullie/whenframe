import numpy as np
import pytest

from whenframe import order


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("a dog jumps, then shakes itself", ["a dog jumps", "shakes itself"]),
        ("A man opens the door and then sits down.", ["A man opens the door", "sits down"]),
        ("the girl laughs. Then she runs away", ["the girl laughs", "she runs away"]),
        ("someone cooks; after that they eat", ["someone cooks", "they eat"]),
        ("a dog jumps", None),
        ("then", None),
        ("a, then b, then c", None),  # two clauses only: the head reads two phases
        ("a dog runs then jumps then sits", None),  # no connective after a comma: no split to prefer
        # more than one connective, only one after a comma: split there
        ("a man talks then plays the guitar, then he bows", ["a man talks then plays the guitar", "he bows"]),
        ("she cooks and then eats. Then she sleeps", ["she cooks and then eats", "she sleeps"]),
    ],
)
def test_clauses(query, expected):
    assert order.clauses(query) == expected


def test_windows_cover_every_span():
    w = order.windows(3)
    assert w.tolist() == [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]]


def every_window(head: order.Head, frames: np.ndarray, texts: np.ndarray) -> np.ndarray:
    """The head's score of every window of one video (order.windows(t))."""
    return order.window_scores(*head.outputs([frames], texts)[0])


def reference(weights: dict[str, np.ndarray], frames: np.ndarray, texts: np.ndarray) -> np.ndarray:
    """The head as PyTorch runs it in training, for one video."""
    torch = pytest.importorskip("torch")
    from torch import nn

    k, width = texts.shape[0], weights["slot"].shape[1]

    class Phrased(nn.Module):
        def __init__(self):
            super().__init__()
            self.frame, self.mix, self.text = nn.Linear(512, width), nn.Linear(512, width), nn.Linear(512, width)
            self.sims, self.slot = nn.Linear(k, width), nn.Parameter(torch.zeros(k, width))
            layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Linear(width, 2 + k)
            self.length = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 1))

    m = Phrased().eval()
    m.load_state_dict({n: torch.from_numpy(v) for n, v in weights.items()})
    f = nn.functional.normalize(torch.from_numpy(frames)[None], dim=-1)
    q = nn.functional.normalize(torch.from_numpy(texts)[None], dim=-1)
    t = f.shape[1]
    with torch.no_grad():
        sims = torch.einsum("btd,bkd->btk", f, q)
        x = m.frame(f) + m.mix(f * q.mean(1)[:, None] * 512**0.5) + m.sims(10 * sims)
        x = x + torch.from_numpy(order.sinusoid(t, width))[None]
        h = m.encoder(torch.cat([m.text(q) + m.slot, x], 1))[:, k:]
        o = m.head(h)[0].numpy()
        lengths = np.arange(1, t + 1, dtype=np.float32)
        feats = torch.from_numpy(np.stack([lengths / t, np.log(lengths)], -1))
        prior = m.length(feats)[:, 0].numpy()
    return order.window_scores(o, prior)


def test_head_matches_its_training():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    from torch import nn

    width, k = 32, 2
    layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.1, batch_first=True, norm_first=True)
    parts = {
        "frame": nn.Linear(512, width),
        "mix": nn.Linear(512, width),
        "text": nn.Linear(512, width),
        "sims": nn.Linear(k, width),
        "encoder": nn.TransformerEncoder(layer, 2, enable_nested_tensor=False),
        "head": nn.Linear(width, 2 + k),
        "length": nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 1)),
    }
    weights = {f"{p}.{n}": v.detach().numpy() for p, mod in parts.items() for n, v in mod.state_dict().items()}
    weights["slot"] = np.random.default_rng(1).normal(size=(k, width)).astype(np.float32)
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(7, 512)).astype(np.float32)
    texts = rng.normal(size=(k, 512)).astype(np.float32)
    head = order.Head(weights)
    np.testing.assert_allclose(
        every_window(head, frames, texts), reference(weights, frames, texts), rtol=1e-4, atol=1e-4
    )


def small_head(rng: np.random.Generator, width: int = 8, k: int = 2) -> order.Head:
    """A head with random weights whose attention mixes the frames (its feed-forward is off)."""
    weights = {
        f"{p}.{n}": rng.normal(size=s).astype(np.float32) * 0.1
        for p, n, s in [
            ("frame", "weight", (width, 512)),
            ("frame", "bias", (width,)),
            ("mix", "weight", (width, 512)),
            ("mix", "bias", (width,)),
            ("text", "weight", (width, 512)),
            ("text", "bias", (width,)),
            ("sims", "weight", (width, k)),
            ("sims", "bias", (width,)),
            ("head", "weight", (2 + k, width)),
            ("head", "bias", (2 + k,)),
            ("length.0", "weight", (32, 2)),
            ("length.0", "bias", (32,)),
            ("length.2", "weight", (1, 32)),
            ("length.2", "bias", (1,)),
        ]
    }
    for i in range(2):
        p = f"encoder.layers.{i}."
        weights |= {
            p + "self_attn.in_proj_weight": rng.normal(size=(3 * width, width)).astype(np.float32) * 0.1,
            p + "self_attn.in_proj_bias": np.zeros(3 * width, np.float32),
            p + "self_attn.out_proj.weight": np.eye(width, dtype=np.float32),
            p + "self_attn.out_proj.bias": np.zeros(width, np.float32),
            p + "linear1.weight": np.zeros((4 * width, width), np.float32),
            p + "linear1.bias": np.zeros(4 * width, np.float32),
            p + "linear2.weight": np.zeros((width, 4 * width), np.float32),
            p + "linear2.bias": np.zeros(width, np.float32),
            p + "norm1.weight": np.ones(width, np.float32),
            p + "norm1.bias": np.zeros(width, np.float32),
            p + "norm2.weight": np.ones(width, np.float32),
            p + "norm2.bias": np.zeros(width, np.float32),
        }
    weights["slot"] = np.zeros((k, width), np.float32)
    return order.Head(weights)


def test_the_best_window_is_placed_in_seconds():
    rng = np.random.default_rng(0)
    head = small_head(rng)
    frames, texts = rng.normal(size=(12, 512)).astype(np.float32), rng.normal(size=(2, 512)).astype(np.float32)
    start, end, score = head.place_many([(frames, np.arange(12, dtype=np.float64))], texts)[0]
    w = order.windows(12)[int(np.argmax(every_window(head, frames, texts)))]
    assert (start, end) == (float(w[0]), float(w[1]))
    assert score == pytest.approx(float(every_window(head, frames, texts).max()))


def test_window_scores_of_chosen_windows_are_those_of_all_windows():
    rng = np.random.default_rng(0)
    o, prior = rng.normal(size=(9, 4)).astype(np.float32), rng.normal(size=9).astype(np.float32)
    every = order.window_scores(o, prior)
    chosen = order.windows(9)[[3, 17, 40]]
    np.testing.assert_allclose(order.window_scores(o, prior, chosen), every[[3, 17, 40]], rtol=1e-6)


def test_best_window_is_exact_on_a_short_video():
    rng = np.random.default_rng(1)
    o, prior = rng.normal(size=(20, 4)).astype(np.float32), rng.normal(size=20).astype(np.float32)
    every = order.window_scores(o, prior)
    s, e, score = order.best_window(o, prior, grid=32)
    assert [s, e] == order.windows(20)[int(np.argmax(every))].tolist() and score == pytest.approx(every.max())


def test_best_window_finds_a_moment_in_a_long_video():
    t = 400
    o = np.full((t, 4), -1.0, np.float32)
    o[150:170, 2], o[170:183, 3] = 3.0, 3.0  # the first clause's phase, then the second's
    o[150, 0], o[182, 1] = 5.0, 5.0  # its start and its last frame
    s, e, _ = order.best_window(o, np.zeros(t, np.float32), grid=32)
    assert (s, e) == (150, 183)


def test_focus_keeps_a_short_video_whole():
    frames = np.ones((50, 4), np.float32)
    assert order.focus(frames, np.ones((2, 4), np.float32), span=64) == slice(0, 50)


def test_focus_holds_where_both_clauses_are_seen():
    t = 300
    frames = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (t, 1))
    frames[200:205] = [1.0, 0.0, 0.0]  # the first clause
    frames[210:215] = [0.0, 1.0, 0.0]  # the second
    frames[20:25] = [1.0, 0.0, 0.0]  # the first clause alone, far before
    part = order.focus(frames, np.eye(3, dtype=np.float32)[:2], span=64)
    assert part.stop - part.start == 64 and part.start <= 200 and 215 <= part.stop


def test_place_many_is_each_video_placed_alone():
    rng = np.random.default_rng(2)
    head = small_head(rng)
    texts = rng.normal(size=(2, 512)).astype(np.float32)
    videos = [
        (rng.normal(size=(n, 512)).astype(np.float32), np.arange(n, dtype=np.float64) + 0.5 * n) for n in (12, 5, 30)
    ]
    together = head.place_many(videos, texts)
    alone = [head.place_many([(f, t)], texts)[0] for f, t in videos]
    for a, b in zip(together, alone, strict=True):
        assert a[:2] == b[:2] and a[2] == pytest.approx(b[2], rel=1e-4, abs=1e-4)


def test_each_second_shows_the_last_frame_kept_by_then():
    rows, seconds = order.each_second(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.6, 3.1]))
    assert rows.tolist() == [0, 2, 4, 5] and seconds.tolist() == [0, 1, 2, 3]


def test_each_second_repeats_a_frame_left_unchanged():
    # a library keeps a frame only when the picture changes: the frame before stands for the seconds between
    rows, seconds = order.each_second(np.array([0.0, 2.0, 4.0]))
    assert rows.tolist() == [0, 0, 1, 1, 2] and seconds.tolist() == [0, 1, 2, 3, 4]


def test_head_for_a_model_without_one_is_none():
    assert order.head_for("no-such-model") is None
