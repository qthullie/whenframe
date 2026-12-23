// The page's search against the tool's: values the Python package computes for the same inputs (whenframe/order.py,
// whenframe/moments.py), on small synthetic videos.
//     node --test site/tests/site.test.mjs

import assert from "node:assert/strict";
import { test } from "node:test";

import { bestWindow, clauses, focus } from "../order.js";
import { eachSecond, halves, npy, scores, search, spansOf } from "../search.js";

const grid = (rows, cols, f) => Float32Array.from({ length: rows * cols }, (_, k) => f(Math.floor(k / cols), k % cols));

test("clauses split as order.clauses does", () => {
  assert.deepEqual(clauses("a dog jumps, then shakes itself"), ["a dog jumps", "shakes itself"]);
  assert.deepEqual(clauses("A man opens the door and then sits down."), ["A man opens the door", "sits down"]);
  assert.deepEqual(clauses("the girl laughs. Then she runs away"), ["the girl laughs", "she runs away"]);
  assert.deepEqual(clauses("someone cooks; after that they eat"), ["someone cooks", "they eat"]);
  assert.equal(clauses("a dog jumps"), null);
  assert.equal(clauses("then"), null);
  assert.equal(clauses("a, then b, then c"), null);
  assert.equal(clauses("a dog runs then jumps then sits"), null);
  assert.deepEqual(clauses("a man talks then plays the guitar, then he bows"), ["a man talks then plays the guitar", "he bows"]);
  assert.deepEqual(clauses("she cooks and then eats. Then she sleeps"), ["she cooks and then eats", "she sleeps"]);
});

test("focus reads the stretch order.focus reads", () => {
  const frames = (t) => grid(t, 8, (i, j) => Math.sin(0.1 * i * (j + 1)) + 0.3 * Math.cos(0.7 * j + 0.05 * i));
  const texts = grid(2, 8, (c, j) => Math.cos(1.1 * c + 0.5 * j));
  assert.deepEqual(focus(frames(40), texts, 8), [0, 40]);
  assert.deepEqual(focus(frames(130), texts, 8), [34, 130]);
});

test("the best window is order.best_window's, on a short stretch and on the grid", () => {
  const outputs = (t) => grid(t, 4, (i, j) => 0.5 * Math.sin(0.37 * i + 1.3 * j) + 0.1 * Math.cos(0.11 * i * (j + 1)));
  const prior = (t) => Float32Array.from({ length: t }, (_, l) => -0.01 * l + 0.2 * Math.sin(0.05 * l));
  for (const [t, want] of [[20, [4, 18, 0.886809355781393]], [60, [4, 35, 1.0843191808686996]]]) {
    const [s, e, score] = bestWindow(outputs(t), prior(t), t);
    assert.deepEqual([s, e], want.slice(0, 2));
    assert.ok(Math.abs(score - want[2]) < 1e-5, `${score} vs ${want[2]}`);
  }
});

test("each second reads the last frame kept by then", () => {
  const { rows, seconds } = eachSecond(Float32Array.from([0, 1, 2, 5, 6, 9]));
  assert.deepEqual(rows, [0, 1, 2, 2, 2, 3, 4, 4, 4, 5]);
  assert.deepEqual(seconds, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
});

// two toy videos of 30 and 8 frames, a frame a second, with 4-dimensional embeddings padded to the model's 512
function toyLibrary() {
  const video = (n, phase) => {
    const e = grid(n, 4, (i, j) => Math.cos(0.3 * i * (j + 1) + phase + j));
    for (let i = 0; i < n; i++) {
      const norm = Math.hypot(...e.subarray(4 * i, 4 * i + 4));
      for (let j = 0; j < 4; j++) e[4 * i + j] /= norm;
    }
    return e;
  };
  const emb = new Float32Array(38 * 4);
  emb.set(video(30, 0), 0);
  emb.set(video(8, 1), 30 * 4);
  const lib = {
    items: [{ name: "a.mp4", duration: 30, start: 0, count: 30 }, { name: "b.mp4", duration: 8, start: 30, count: 8 }],
    emb, times: Float32Array.from([...Array(30).keys(), ...Array(8).keys()]),
    offsets: Float32Array.from({ length: 38 }, (_, i) => 0.01 * Math.sin(i)),
  };
  const q = Float32Array.from([1, 0.5, 0, 0].map((x) => x / Math.hypot(1, 0.5)));
  const pad = (x) => { const out = new Float32Array((x.length / 4) * 512); for (let i = 0; i < x.length / 4; i++) out.set(x.subarray(4 * i, 4 * i + 4), 512 * i); return out; };
  return { lib: { ...lib, emb: pad(lib.emb) }, q: pad(q) };
}

test("moments are moments.windows', ranked across the videos", () => {
  const { lib, q } = toyLibrary();
  const got = search(lib, q, 24, 0);  // the frames' own scores, without the clips around them
  const want = [["a.mp4", 12.5, 22.5, 0.944292], ["a.mp4", 0, 10, 0.726514], ["b.mp4", 0, 8, 0.22704], ["a.mp4", 20, 30, -0.139556]];
  assert.equal(got.length, want.length);
  got.forEach((h, k) => {
    assert.equal(lib.items[h.item].name, want[k][0]);
    assert.deepEqual([h.start, h.end], want[k].slice(1, 3));
    assert.ok(Math.abs(h.score - want[k][3]) < 1e-5);
  });
});

test("spans are moments.spans' on the curve moments.smooth smooths", () => {
  const times = Float32Array.from({ length: 120 }, (_, i) => i);
  const values = Float32Array.from(times, (x) => 0.2 * Math.sin(0.09 * x) + 0.15 * Math.cos(0.031 * x + 1.0) + 0.05 * Math.sin(0.7 * x));
  const want = [[0.0, 26.5, 0.1985651], [23.25, 33.25, 0.0955573], [81.5, 97.5, 0.0636276]];  // the package's, sigma 8
  const got = spansOf(times, values, 120);
  assert.equal(got.length, want.length);
  got.forEach((s, k) => {
    assert.deepEqual([s.start, s.end], want[k].slice(0, 2));
    assert.ok(Math.abs(s.peak - want[k][2]) < 1e-6, `${s.peak} for ${want[k][2]}`);
  });
});

test("a video whose curve stands out nowhere is one moment, the whole video (moments.flat)", () => {
  const times = Float32Array.from({ length: 100 }, (_, i) => i);
  const most = Float32Array.from(times, (t) => (t < 70 ? 1 : 0)), some = Float32Array.from(times, (t) => (t >= 40 && t < 70 ? 1 : 0));
  assert.deepEqual(spansOf(times, most, 100).map((s) => [s.start, s.end]), [[0, 100]]);
  assert.ok(spansOf(times, some, 100)[0].start >= 30);
});

test("each frame's score is mixed with the clips around it as context.fuse mixes it", () => {
  const { lib, q } = toyLibrary();
  const { ranking } = scores(lib, q, 0.5);
  const want = { 0: 0.6658, 5: -0.223589, 13: -0.757875, 29: -0.384743, 30: -0.034787, 34: -0.575951, 37: -0.405101 };
  for (const [i, v] of Object.entries(want)) assert.ok(Math.abs(ranking[i] - v) < 2e-6, `${i}: ${ranking[i]} for ${v}`);
  assert.ok(Math.abs(ranking.reduce((s, x) => s + x, 0) - -2.73557) < 1e-4);
});

test(".npy files of float16 are read", () => {
  const header = "{'descr': '<f2', 'fortran_order': False, 'shape': (2, 2), }";
  const padded = header.padEnd(117, " ") + "\n";  // the values start at byte 128, as numpy aligns them
  const bytes = new Uint8Array(10 + padded.length + 8);
  bytes.set([0x93, ...new TextEncoder().encode("NUMPY"), 1, 0, padded.length & 0xff, padded.length >> 8]);
  bytes.set(new TextEncoder().encode(padded), 10);
  new Uint16Array(bytes.buffer, 10 + padded.length, 4).set([0x3c00, 0xc000, 0x3800, 0x0001]);  // 1, -2, 0.5, 2^-24
  const { data, shape } = npy(bytes.buffer);
  assert.deepEqual(shape, [2, 2]);
  assert.deepEqual(Array.from(data), [1, -2, 0.5, 2 ** -24]);
  assert.deepEqual(Array.from(halves(Uint16Array.from([0x7c00]))), [Infinity]);
});
