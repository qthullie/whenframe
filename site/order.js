// Descriptions of two events in order ("a dog jumps, then shakes itself"), placed by the order head, as
// whenframe/order.py places them: the head (ONNX, run by onnxruntime-web) reads the stretch of the video where the
// clauses are seen, one frame a second, with each clause embedded alone; its per-frame outputs score every window
// [start, end), the first clause in the window's first part and the second in the rest.

export const SPAN = 96;  // seconds of a long video the head reads: the length of its training clips
export const GRID = 48;  // a longer stretch's windows are first tried on a grid of this many points, then refined
const RATIOS = Array.from({ length: 8 }, (_, i) => Math.fround(0.15 + (0.7 * i) / 7));  // where the first clause may end
// "A, then B", "A and then B", "A. Then B", "A; after that B", ...
const SPLIT = /\s*(?:[,;.]\s*)?(?:and\s+)?\b(?:then|after that|afterwards|puis|ensuite)\b[,]?\s+/i;
// the same after a comma (or ; or .): where a description with more than one is split
const AFTER_COMMA = /\s*[,;.]\s*(?:and\s+)?\b(?:then|after that|afterwards|puis|ensuite)\b[,]?\s+/gi;

// The two clauses of a description of two events in order, or null when it is not one. A description with more than
// one connective is split at the one after a comma, when only one is ("he talks then plays, then he bows").
export function clauses(query) {
  const q = query.trim(), clean = (p) => p.trim().replace(/[.,;!]+$/, "");
  let parts = q.split(SPLIT).map(clean);
  if (parts.length > 2) {
    const found = [...q.matchAll(AFTER_COMMA)];
    if (found.length !== 1) return null;
    const cut = found[0];
    parts = [clean(q.slice(0, cut.index)), clean(q.slice(cut.index + cut[0].length))];
  }
  return parts.length === 2 && parts.every(Boolean) ? parts : null;
}

function normalised(x, d) {
  const out = new Float32Array(x.length);
  for (let i = 0; i < x.length; i += d) {
    let s = 0;
    for (let j = 0; j < d; j++) s += x[i + j] * x[i + j];
    const n = Math.max(Math.sqrt(s), 1e-12);
    for (let j = 0; j < d; j++) out[i + j] = x[i + j] / n;
  }
  return out;
}

// The stretch [lo, hi) of at most `span` frames the head reads: the whole of a short video; in a longer one, where the
// clauses are each seen best (the sum of each clause's best cosine inside the stretch), centred on those frames.
// frames: Float32Array (t * d), texts: Float32Array (k * d).
export function focus(frames, texts, d, span = SPAN) {
  const t = frames.length / d, k = texts.length / d;
  if (t <= span) return [0, t];
  const f = normalised(frames, d), q = normalised(texts, d);
  const sims = new Float32Array(t * k);
  for (let i = 0; i < t; i++) {
    for (let c = 0; c < k; c++) {
      let s = 0;
      for (let j = 0; j < d; j++) s += f[i * d + j] * q[c * d + j];
      sims[i * k + c] = s;
    }
  }
  let lo = 0, best = -Infinity;
  for (let start = 0; start + span <= t; start++) {
    let sum = 0;
    for (let c = 0; c < k; c++) {
      let m = -Infinity;
      for (let i = start; i < start + span; i++) m = Math.max(m, sims[i * k + c]);
      sum += m;
    }
    if (sum > best) { best = sum; lo = start; }
  }
  const seen = [];
  for (let c = 0; c < k; c++) {
    let at = lo;
    for (let i = lo; i < lo + span; i++) if (sims[i * k + c] > sims[at * k + c]) at = i;
    seen.push(at);
  }
  const centre = Math.floor((Math.min(...seen) + Math.max(...seen)) / 2);
  const start = Math.min(Math.max(0, centre - Math.floor(span / 2)), t - span);
  return [start, start + span];
}

// The score of each window [s, e) of `w` from the head's per-frame outputs (t, 2 + K: start, end, K phases) and its
// length prior (one per length 1..t).
export function windowScores(outputs, prior, t, w) {
  const width = outputs.length / t, k = width - 2;
  const cum = new Float32Array((t + 1) * k);
  for (let i = 0; i < t; i++) {
    for (let j = 0; j < k; j++) cum[(i + 1) * k + j] = cum[i * k + j] + outputs[i * width + 2 + j];
  }
  const at = (x, j) => {
    const i = Math.min(Math.floor(x), t - 1);
    return cum[i * k + j] + (x - i) * outputs[i * width + 2 + j];
  };
  const out = new Float32Array(w.length / 2);
  for (let n = 0; n < out.length; n++) {
    const s = w[2 * n], e = w[2 * n + 1];
    let inside;
    if (k === 1) {
      inside = (at(e, 0) - at(s, 0)) / (e - s);
    } else {
      inside = -Infinity;
      for (const r of RATIOS) {
        const m = Math.fround(s + (e - s) * r);
        const one = (at(m, 0) - at(s, 0)) / (m - s), two = (at(e, 1) - at(m, 1)) / (e - m);
        inside = Math.max(inside, (one + two) / 2);
      }
    }
    out[n] = outputs[s * width] + outputs[(e - 1) * width + 1] + inside + prior[e - s - 1];
  }
  return out;
}

function allWindows(t) {
  const w = [];
  for (let s = 0; s < t; s++) for (let e = s + 1; e <= t; e++) w.push(s, e);
  return Int32Array.from(w);
}

function argmax(x) {
  let b = 0;
  for (let i = 1; i < x.length; i++) if (x[i] > x[b]) b = i;
  return b;
}

// The best window [start, end) and its score; a stretch of more than `grid` frames has its windows tried on a grid
// first, then every window whose ends lie within one step of the best one's.
export function bestWindow(outputs, prior, t, grid = GRID) {
  let w;
  if (t <= grid) {
    w = allWindows(t);
  } else {
    const step = Math.ceil(t / grid), points = [];
    for (let p = 0; p < t; p += step) points.push(p);
    if (points[points.length - 1] !== t) points.push(t);
    const coarse = [];
    for (let i = 0; i < points.length; i++) for (let j = i + 1; j < points.length; j++) coarse.push(points[i], points[j]);
    const cw = Int32Array.from(coarse), b = argmax(windowScores(outputs, prior, t, cw));
    const s0 = cw[2 * b], e0 = cw[2 * b + 1], fine = [];
    for (let s = Math.max(0, s0 - step); s <= Math.min(t - 1, s0 + step); s++) {
      for (let e = Math.max(1, e0 - step); e <= Math.min(t, e0 + step); e++) if (e > s) fine.push(s, e);
    }
    w = Int32Array.from(fine);
  }
  const sc = windowScores(outputs, prior, t, w), b = argmax(sc);
  return [w[2 * b], w[2 * b + 1], sc[b]];
}

// For frames at one a second (Float32Array t * d, `times` in seconds) and the two clauses' embeddings (2 * d): the
// best moment in seconds and its score. `session` is the head's onnxruntime-web session, `ort` the module.
export async function place(ort, session, frames, times, texts, d) {
  const [lo, hi] = focus(frames, texts, d);
  const t = hi - lo;
  const feed = {
    frames: new ort.Tensor("float32", frames.subarray(lo * d, hi * d), [t, d]),
    texts: new ort.Tensor("float32", texts, [texts.length / d, d]),
  };
  const out = await session.run(feed);
  const [s, e, score] = bestWindow(out.outputs.data, out.prior.data, t);
  return { start: times[lo + s], end: times[lo + e - 1] + 1, score };
}
