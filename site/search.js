// The tool's search (whenframe/search.py) over a library the page indexed itself: each frame's cosine to the
// description minus the frame's query-bank offset (bank.py), mixed with the scores of the clips of a few seconds
// around the frame (context.py), the files ranked by their best frame, a few moments a
// video around its best frames; a description of two events in order ("A, then B") is placed by the order head in
// the first videos (order.js), as the tool places it.

import { clauses, place } from "./order.js";

export const MODEL = {
  name: "pe-core-s16-240-open", dim: 512,
  scale: 157.7752, bias: -31.9426,  // how sure a match is: the sigmoid of scale * cosine + bias (encoder.MODELS)
  beta: 20.0, strength: 0.5,  // the query bank's beta and lambda (encoder.MODELS)
  context: 0.5,  // the weight of the clips around each frame in its score (encoder.MODELS)
};
export const WINDOW = 10.0, PER_VIDEO = 3, SHORTLIST = 64, HIDDEN_BELOW = 0.005;
// a library whose videos last more than a minute (the median) gets moments of their own length (moments.spans):
// a grid of half seconds, the scores smoothed over 4 s (SIGMA cells), a moment stopping where the score falls below
// 60 % of the way from the video's median to the peak, at least 10 s; the whole video when its curve peaks less
// than FLAT standard deviations above its median (moments.flat)
const AUTO_SPANS = 60.0, STEP = 0.5, SIGMA = 8.0, ALPHA = 0.6, MIN_LENGTH = 10.0, FLAT = 1.2;

// An .npy file of float16 or float32 values as {data: Float32Array, shape}
export function npy(buffer) {
  const bytes = new Uint8Array(buffer), view = new DataView(buffer);
  if (bytes[0] !== 0x93 || String.fromCharCode(...bytes.subarray(1, 6)) !== "NUMPY") throw new Error("not an .npy file");
  const major = bytes[6], length = major >= 2 ? view.getUint32(8, true) : view.getUint16(8, true);
  const start = major >= 2 ? 12 : 10, header = new TextDecoder().decode(bytes.subarray(start, start + length));
  const descr = /'descr':\s*'([^']+)'/.exec(header)[1];
  const shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map((s) => s.trim()).filter(Boolean).map(Number);
  const at = start + length, n = shape.reduce((a, b) => a * b, 1);
  if (descr === "<f4") return { data: new Float32Array(buffer.slice(at, at + 4 * n)), shape };
  if (descr !== "<f2") throw new Error(`.npy of ${descr}: only float16 and float32 are read`);
  return { data: halves(new Uint16Array(buffer.slice(at, at + 2 * n))), shape };
}

// IEEE half-precision values as Float32Array
export function halves(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// offset(frame) = (1 / beta) * log mean_b exp(beta * cos(b, frame)), times the bank's strength (bank.offsets)
export function bankOffsets(emb, bank, d, beta = MODEL.beta, strength = MODEL.strength) {
  const n = emb.length / d, nb = bank.length / d, out = new Float32Array(n), z = new Float32Array(nb);
  for (let i = 0; i < n; i++) {
    let top = -Infinity;
    for (let b = 0; b < nb; b++) {
      let s = 0;
      for (let j = 0, o = b * d, p = i * d; j < d; j++) s += bank[o + j] * emb[p + j];
      z[b] = beta * s;
      if (z[b] > top) top = z[b];
    }
    let sum = 0;
    for (let b = 0; b < nb; b++) sum += Math.exp(z[b] - top);
    out[i] = (strength * (top + Math.log(sum / nb))) / beta;
  }
  return out;
}

export const sure = (cos) => 1 / (1 + Math.exp(-(MODEL.scale * cos + MODEL.bias)));

// The clips around each frame (whenframe/context.py): WIDTH seconds every WIDTH / 2 in each video, a clip's mean
// over its seconds of the frames' values (each second shown by the last frame kept by then), and each frame's
// triangle-weighted mean of the clips around it. A clip is scored as one picture, the mean of its frames.
export const WIDTH = 4;

export function clipLayout(times, items, width = WIDTH) {
  const stride = Math.max(1, Math.floor(width / 2));
  const aClip = [], aRow = [], aWeight = [], wRow = [], wClip = [], wWeight = [];
  let k = 0;
  for (const it of items) {
    const s = it.start, n = it.count, t0 = times[s];
    const seconds = Math.floor(times[s + n - 1] - t0) + 1, shown = new Int32Array(seconds);
    for (let sec = 0, r = 0; sec < seconds; sec++) {
      while (r + 1 < n && times[s + r + 1] - t0 <= sec + 1e-6) r++;
      shown[sec] = r;
    }
    const begin = [];
    for (let x = 0; x < Math.max(1, seconds - width + 1); x += stride) begin.push(x);
    if (begin[begin.length - 1] + width < seconds) begin.push(Math.max(0, seconds - width));
    const end = begin.map((x) => Math.min(seconds, x + width));
    begin.forEach((x, j) => {
      const counts = new Map();
      for (let sec = x; sec < end[j]; sec++) counts.set(shown[sec], (counts.get(shown[sec]) || 0) + 1);
      for (const [r, c] of [...counts].sort((p, q) => p[0] - q[0])) {
        aClip.push(k + j); aRow.push(s + r); aWeight.push(c / (end[j] - x));
      }
    });
    // the frames whose middle lies inside each clip, by its triangle; a frame stands for the second it starts
    const middle = (r) => times[s + r] - t0 + 0.5, total = new Float64Array(n), tri = [];
    let lo = 0;
    begin.forEach((x, j) => {
      while (lo < n && middle(lo) <= x) lo++;
      const centre = (x + end[j]) / 2, half = Math.max((end[j] - x) / 2, 0.5);
      for (let r = lo; r < n && middle(r) < end[j]; r++) {
        const v = 1 - Math.abs(middle(r) - centre) / half;
        if (v > 0) { tri.push([r, j, v]); total[r] += v; }
      }
    });
    for (let r = 0; r < n; r++) {
      if (total[r] > 0) continue;  // past the last clip (times off whole seconds): the nearest clip
      let best = 0;
      begin.forEach((x, j) => {
        if (Math.abs(middle(r) - (x + end[j]) / 2) < Math.abs(middle(r) - (begin[best] + end[best]) / 2)) best = j;
      });
      tri.push([r, best, 1]);
      total[r] = 1;
    }
    for (const [r, j, v] of tri) { wRow.push(s + r); wClip.push(k + j); wWeight.push(v / total[r]); }
    k += begin.length;
  }
  return { count: k, aClip: Int32Array.from(aClip), aRow: Int32Array.from(aRow), aWeight: Float64Array.from(aWeight),
           wRow: Int32Array.from(wRow), wClip: Int32Array.from(wClip), wWeight: Float64Array.from(wWeight) };
}

export function clipMean(layout, values) {
  const out = new Float64Array(layout.count);
  for (let i = 0; i < layout.aClip.length; i++) out[layout.aClip[i]] += layout.aWeight[i] * values[layout.aRow[i]];
  return out;
}

export function clipSpread(layout, clipValues, rows) {
  const out = new Float64Array(rows);
  for (let i = 0; i < layout.wRow.length; i++) out[layout.wRow[i]] += layout.wWeight[i] * clipValues[layout.wClip[i]];
  return out;
}

// The length of each clip's mean embedding
export function clipLengths(layout, emb, d) {
  const out = new Float64Array(layout.count), sum = new Float64Array(d);
  for (let i = 0; i < layout.aClip.length; ) {
    const c = layout.aClip[i];
    sum.fill(0);
    for (; i < layout.aClip.length && layout.aClip[i] === c; i++) {
      const w = layout.aWeight[i], o = layout.aRow[i] * d;
      for (let j = 0; j < d; j++) sum[j] += w * emb[o + j];
    }
    let s = 0;
    for (let j = 0; j < d; j++) s += sum[j] * sum[j];
    out[c] = Math.sqrt(s);
  }
  return out;
}

const CLIPS = new WeakMap();  // by library: its clips and their lengths, laid out when it is first searched

// (1 - alpha) * each frame's ranking score + alpha * the scores of the clips around it; a clip's score: the cosine
// of its mean picture, less the mean of its frames' corrections (cosine - ranking score) (context.fuse)
export function inContext(lib, cos, ranking, alpha = MODEL.context) {
  if (!(alpha > 0) || !lib.items.length) return ranking;
  if (!CLIPS.has(lib)) {
    const layout = clipLayout(lib.times, lib.items);
    CLIPS.set(lib, { layout, lengths: clipLengths(layout, lib.emb, MODEL.dim) });
  }
  const { layout, lengths } = CLIPS.get(lib), n = ranking.length;
  const correction = new Float64Array(n);
  for (let i = 0; i < n; i++) correction[i] = cos[i] - ranking[i];
  const mean = clipMean(layout, cos), corrected = clipMean(layout, correction);
  for (let c = 0; c < layout.count; c++) mean[c] = mean[c] / Math.max(lengths[c], 1e-12) - corrected[c];
  const around = clipSpread(layout, mean, n), out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = (1 - alpha) * ranking[i] + alpha * around[i];
  return out;
}

// The head reads one frame a second: for each whole second, the row of the last frame kept by then, and the seconds
// (order.each_second).
export function eachSecond(times) {
  const rows = [], seconds = [];
  let r = 0;
  for (let s = Math.floor(times[0]); s <= Math.floor(times[times.length - 1]); s++) {
    while (r + 1 < times.length && times[r + 1] <= s + 1e-6) r++;
    rows.push(r);
    seconds.push(s);
  }
  return { rows, seconds };
}

// Each frame's cosine to the description `q` (normalised) and its ranking score: the cosine minus its offset,
// mixed with the scores of the clips around the frame.
export function scores(lib, q, context = MODEL.context) {
  const d = MODEL.dim, n = lib.times.length, cos = new Float32Array(n), ranking = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0, o = i * d; j < d; j++) s += lib.emb[o + j] * q[j];
    cos[i] = s;
    ranking[i] = s - lib.offsets[i];
  }
  return { cos, ranking: inContext(lib, cos, ranking, context) };
}

function shortlist(lib, ranking) {
  const best = lib.items.map((it) => {
    let m = -Infinity;
    for (let i = it.start; i < it.start + it.count; i++) m = Math.max(m, ranking[i]);
    return m;
  });
  const order = best.map((_, f) => f).sort((a, b) => best[b] - best[a]).slice(0, SHORTLIST);
  return { best, order };
}

function hitIn(lib, f, cos, ranking, start, end, score) {
  const it = lib.items[f];
  let inside = [];
  for (let i = it.start; i < it.start + it.count; i++) if (lib.times[i] >= start && lib.times[i] < end) inside.push(i);
  if (!inside.length) inside = Array.from({ length: it.count }, (_, j) => it.start + j);
  let top = -Infinity, row = inside[0];
  for (const i of inside) {
    top = Math.max(top, cos[i]);
    if (ranking[i] > ranking[row]) row = i;
  }
  return { item: f, start, end, time: lib.times[row], row, score, confidence: sure(top) };
}

// "spans" when the library's videos last more than AUTO_SPANS seconds (the median), else "windows" (search.moments)
export function kindOf(lib) {
  const lengths = lib.items.map((it) => it.duration).filter((x) => x > 0).sort((a, b) => a - b);
  if (!lengths.length) return "windows";
  const m = lengths.length % 2 ? lengths[(lengths.length - 1) / 2] : (lengths[lengths.length / 2 - 1] + lengths[lengths.length / 2]) / 2;
  return m > AUTO_SPANS ? "spans" : "windows";
}

function median(values) {
  const s = Float64Array.from(values).sort(), n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// moments.smooth: Gaussian smoothing, sigma in grid cells, the edges padded with their own value
function smooth(values, sigma) {
  if (sigma <= 0 || values.length < 3) return values;
  const r = Math.ceil(3 * sigma), k = [];
  for (let j = -r; j <= r; j++) k.push(Math.exp(-0.5 * (j / sigma) ** 2));
  const total = k.reduce((a, b) => a + b, 0), n = values.length;
  return values.map((_, i) => {
    let s = 0;
    for (let j = -r; j <= r; j++) s += k[j + r] * values[Math.min(n - 1, Math.max(0, i + j))];
    return s / total;
  });
}

// moments.on_grid, moments.smooth then moments.spans: up to PER_VIDEO moments around the highest peaks of the
// video's curve
export function spansOf(times, values, duration) {
  const last = times[times.length - 1] + STEP, end = Math.max(duration, last), grid = [], held = [];
  for (let g = 0, i = 0; g < end - 1e-9; g += STEP) {
    while (i + 1 < times.length && times[i + 1] <= g + 1e-6) i++;
    grid.push(g);
    held.push(values[i]);
  }
  const curve = smooth(held, SIGMA);
  const floor = median(curve), free = curve.map(() => true), out = [];
  const top = curve.reduce((a, b) => Math.max(a, b), -Infinity), mean = curve.reduce((a, b) => a + b, 0) / curve.length;
  const sd = Math.sqrt(curve.reduce((a, b) => a + (b - mean) ** 2, 0) / curve.length);
  if (sd > 0 && (top - floor) / sd < FLAT) return [{ start: 0, end: duration, peak: top }];  // nothing stands out
  for (let m = 0; m < PER_VIDEO; m++) {
    let i = -1;
    curve.forEach((v, j) => { if (free[j] && (i < 0 || v > curve[i])) i = j; });
    if (i < 0) break;
    const peak = curve[i], level = floor + ALPHA * (peak - floor);
    let lo = i, hi = i;
    while (lo > 0 && free[lo - 1] && curve[lo - 1] >= level) lo--;
    while (hi < curve.length - 1 && free[hi + 1] && curve[hi + 1] >= level) hi++;
    let start = grid[lo], stop = grid[hi] + STEP;
    if (stop - start < MIN_LENGTH) {
      const pad = (MIN_LENGTH - (stop - start)) / 2;
      start = Math.max(0, start - pad);
      stop = Math.min(grid[grid.length - 1] + STEP, stop + pad);
    }
    out.push({ start, end: stop, peak });
    for (let j = lo; j <= hi; j++) free[j] = false;
  }
  return out;
}

// lib: {items: [{name, duration (0 for a photo), start, count}], emb: Float32Array (N * d), times: Float32Array (N),
// offsets: Float32Array (N)}; q: the description's embedding, normalised. The first k hits, best first: {item, start,
// end, time (the best frame's), row, score, confidence}; those shown as 0 % sure are left out, as the tool leaves them.
export function search(lib, q, k = 24, context = MODEL.context) {
  const { cos, ranking } = scores(lib, q, context), { order } = shortlist(lib, ranking), out = [], kind = kindOf(lib);
  for (const f of order) {
    const it = lib.items[f];
    if (!it.duration) {  // a photo: its one frame
      out.push(hitIn(lib, f, cos, ranking, 0, 0, ranking[it.start]));
      continue;
    }
    if (kind === "spans") {
      const times = lib.times.subarray(it.start, it.start + it.count), values = ranking.subarray(it.start, it.start + it.count);
      for (const s of spansOf(times, values, it.duration)) out.push(hitIn(lib, f, cos, ranking, s.start, s.end, s.peak));
      continue;
    }
    const left = Array.from({ length: it.count }, (_, j) => ranking[it.start + j]);
    for (let m = 0; m < PER_VIDEO; m++) {
      let b = -1;
      left.forEach((v, j) => { if (v > -Infinity && (b < 0 || v > left[b])) b = j; });
      if (b < 0) break;
      const t = lib.times[it.start + b];
      const start = Math.min(Math.max(0, t + 0.5 - WINDOW / 2), Math.max(0, it.duration - WINDOW));
      const end = Math.min(it.duration, start + WINDOW);
      out.push(hitIn(lib, f, cos, ranking, start, end, left[b]));
      for (let j = 0; j < it.count; j++) if (Math.abs(lib.times[it.start + j] - t) < WINDOW) left[j] = -Infinity;
    }
  }
  return out.filter((h) => h.confidence >= HIDDEN_BELOW).sort((a, b) => b.score - a.score).slice(0, k);
}

// "A, then B": the files ranked by the whole description, as any search; the order head places the moment in each of
// the first k videos (one moment a video), scored by the video's best frame; photos keep their one frame (search.py).
export async function searchOrdered(lib, q, clauseEmb, head, k = 24) {
  const { cos, ranking } = scores(lib, q), { best, order } = shortlist(lib, ranking), out = [];
  const d = MODEL.dim, chosen = new Set(order.filter((f) => lib.items[f].duration > 0).slice(0, k));
  for (const f of order) {
    const it = lib.items[f];
    if (!it.duration) {
      out.push(hitIn(lib, f, cos, ranking, 0, 0, ranking[it.start]));
      continue;
    }
    if (!chosen.has(f)) continue;
    const times = lib.times.subarray(it.start, it.start + it.count);
    const { rows, seconds } = eachSecond(times), frames = new Float32Array(rows.length * d);
    rows.forEach((r, i) => frames.set(lib.emb.subarray((it.start + r) * d, (it.start + r + 1) * d), i * d));
    const placed = await place(head.ort, head.session, frames, seconds, clauseEmb, d);
    out.push({ ...hitIn(lib, f, cos, ranking, placed.start, placed.end, best[f]), ordered: true });
  }
  return out.filter((h) => h.confidence >= HIDDEN_BELOW).sort((a, b) => b.score - a.score).slice(0, k);
}

export { clauses };
