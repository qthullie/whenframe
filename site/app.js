// whenframe in the browser: someone's phone library (library.json), indexed once by the tool with its small model
// (scripts/site.py, `whenframe index --model small`) and searched here the way the tool searches it: the model's
// cosine minus its query-bank offset (with several models, their scores standardised over the library and added, put
// back on the first one's scale); ten-second windows around a video's best frames, a photo as its own moment. The
// suggestions were embedded by the tool; a description of the visitor's own is embedded here, by the small model's text
// tower (clip.js, onnxruntime-web), as the tool embeds it: it is downloaded the first time, and nothing is sent.
const DATA = "data/", MEDIA = "media/";
const HIDDEN_BELOW = 0.005;  // moments shown as "0 %" sure say nothing: left out, as the tool leaves them out
const SHORTLIST = 64;  // files examined in detail, as the tool's search does
const SHOWN = 24, GALLERY = 30;
const $ = (id) => document.getElementById(id);

let meta, models, suggestions, rowsOf;
let playing = null;  // the moment being played in the dialog, which stops at its end; null for a whole video
let asked = 0;  // the latest description asked for: an older one embedded late is dropped
let tower = null;  // the text tower, once its loading has started (a promise)
let loading = null;  // what to do with the share of the tower downloaded, while it loads

// float16 -> float32, through a table of the 65,536 values
const F16 = new Float32Array(65536);
for (let h = 0; h < 65536; h++) {
  const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  F16[h] = e === 0 ? sign * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : sign * Infinity) : sign * 2 ** (e - 15) * (1 + f / 1024);
}
const half = (buffer) => {
  const h = new Uint16Array(buffer), out = new Float32Array(h.length);
  for (let i = 0; i < h.length; i++) out[i] = F16[h[i]];
  return out;
};

const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const pct = (x) => `${(100 * x).toFixed(1)} %`;
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const sure = (cos) => 1 / (1 + Math.exp(-(meta.scale * cos + meta.bias)));  // the first model's, as the tool says it

function tile(row) {
  // a div showing frame `row` (a photo is one frame) from the thumbnail sheets
  const div = el("div", "shot");
  const k = row % meta.per_sheet, rows = meta.per_sheet / meta.cols;
  div.style.backgroundImage = `url(${DATA}sheets/${Math.floor(row / meta.per_sheet)}.webp)`;
  div.style.backgroundPosition = `${((k % meta.cols) / (meta.cols - 1)) * 100}% ${(Math.floor(k / meta.cols) / (rows - 1)) * 100}%`;
  return div;
}

function standardised(x) {
  let mean = 0, sq = 0;
  for (const v of x) mean += v;
  mean /= x.length;
  for (const v of x) sq += (v - mean) * (v - mean);
  const sd = Math.max(Math.sqrt(sq / x.length), 1e-12);
  return { z: x.map((v) => (v - mean) / sd), mean, sd };
}

function search(qs) {
  // qs: the description embedded by each model, in meta.models' order
  const n = meta.count, raw = [], corrected = [];
  models.forEach((m, k) => {
    const d = m.dim, r = new Float64Array(n), c = new Float64Array(n), q = qs[k];
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let j = 0, o = i * d; j < d; j++) s += m.frames[o + j] * q[j];
      r[i] = s;
      c[i] = s - m.offsets[i];
    }
    raw.push(r);
    corrected.push(c);
  });
  // the models together, as the tool adds them (encoder.FUSED), on the first model's scale
  const sum = new Float64Array(n);
  models.forEach((m, k) => standardised(corrected[k]).z.forEach((v, i) => { sum[i] += m.weight * v; }));
  const first = standardised(corrected[0]), z = standardised(sum).z;
  const ranking = z.map((v) => first.mean + first.sd * v);
  const best = meta.items.map((_, f) => Math.max(...rowsOf[f].map((i) => ranking[i])));
  const order = best.map((_, f) => f).sort((a, b) => best[b] - best[a]).slice(0, SHORTLIST);
  const out = [], W = meta.window;
  for (const f of order) {
    const item = meta.items[f], rows = rowsOf[f];
    if (item.kind === "photo") {
      const row = rows[0];
      out.push({ item: f, start: 0, end: 0, row, score: ranking[row], confidence: sure(raw[0][row]) });
      continue;
    }
    const left = rows.map((i) => ranking[i]);
    for (let m = 0; m < meta.per_video; m++) {
      let b = -1;
      left.forEach((v, j) => { if (v > -Infinity && (b < 0 || v > left[b])) b = j; });
      if (b < 0) break;
      const t = meta.times[rows[b]];
      const start = Math.min(Math.max(0, t + 0.5 - W / 2), Math.max(0, item.duration - W));
      const end = Math.min(item.duration, start + W);
      let inside = rows.filter((i) => meta.times[i] >= start && meta.times[i] < end);
      if (!inside.length) inside = rows;
      const top = Math.max(...inside.map((i) => raw[0][i]));
      const row = inside.reduce((a, i) => (ranking[i] > ranking[a] ? i : a), inside[0]);
      out.push({ item: f, start, end, row, score: left[b], confidence: sure(top) });
      rows.forEach((i, j) => { if (Math.abs(meta.times[i] - t) < W) left[j] = -Infinity; });
    }
  }
  return out.sort((a, b) => b.score - a.score);
}

// ---- the search ----

const queriesOf = (k) => models.map((m) => m.queries.subarray(k * m.dim, (k + 1) * m.dim));

function card(row, item, badge, extra) {
  const c = el("button", "card");
  c.type = "button";
  const shot = tile(row);
  if (badge) shot.append(el("span", "when", badge));
  const info = el("div", "meta");
  info.append(el("div", "title", item.file), el("div", "conf", extra));
  c.append(shot, info);
  return c;
}

function showLibrary(all = false) {
  // no description picked: the library itself, newest first, as a phone's gallery shows it
  const videos = meta.items.filter((x) => x.kind === "video").length;
  $("status").textContent = `${meta.items.length} files: ${videos} videos and ${meta.items.length - videos} photos. ` +
    "Pick a description above to find a moment in them.";
  const box = $("results");
  box.replaceChildren();
  const order = meta.items.map((_, f) => f).reverse();
  for (const f of all ? order : order.slice(0, GALLERY)) {
    const item = meta.items[f], rows = rowsOf[f];
    const c = card(rows[Math.floor(rows.length / 3)], item, item.kind === "video" ? clock(item.duration) : "photo",
                   item.taken.slice(0, 10));
    c.addEventListener("click", () => open(f, null));
    box.append(c);
  }
  if (!all) {
    const more = el("button", "more-files", `Show all ${meta.items.length} files`);
    more.type = "button";
    more.addEventListener("click", () => showLibrary(true));
    box.append(more);
  }
}

function showMoments(query, qs, embedded) {
  // embedded: the milliseconds the text tower took to embed the description here, or null for one embedded beforehand
  const t0 = performance.now();
  const box = $("results");
  box.replaceChildren();
  const by = embedded === null ? "" : `; the description embedded here in ${embedded} ms`;
  const hits = search(qs);
  const took = performance.now() - t0;
  const shown = hits.filter((h) => h.confidence >= HIDDEN_BELOW).slice(0, SHOWN);
  $("status").textContent = `${shown.length} moments for “${query}”: ${meta.count.toLocaleString("en")} frames and ` +
    `photos searched in ${Math.round(took)} ms, in your browser${by}.`;
  shown.forEach((h, i) => {
    const item = meta.items[h.item];
    const c = card(h.row, item, item.kind === "video" ? `${clock(h.start)} – ${clock(h.end)}` : "photo",
                   `${Math.round(100 * h.confidence)} % sure it matches`);
    if (h.confidence < 0.05) c.classList.add("unlikely");
    c.querySelector(".shot").append(el("span", "rank", String(i + 1)));
    c.addEventListener("click", () => open(h.item, h));
    box.append(c);
  });
}

function open(f, h) {
  // a video's moment plays its ten seconds and stops; a video picked in the gallery plays from the start
  const item = meta.items[f];
  playing = h && item.kind === "video" ? h : null;
  const v = $("m-video"), img = $("m-photo");
  $("m-title").textContent = item.file;
  $("m-when").textContent = item.kind === "photo" ? item.taken.slice(0, 10) : h ? `${clock(h.start)} – ${clock(h.end)}`
    : clock(item.duration);
  $("m-again").hidden = !playing;
  const board = $("m-board");
  board.replaceChildren();
  if (playing) {
    for (const i of rowsOf[f]) {
      if (meta.times[i] < h.start || meta.times[i] >= h.end) continue;
      const shot = tile(i);
      if (i === h.row) shot.classList.add("best");
      shot.append(el("span", "", clock(meta.times[i])));
      shot.title = "Play from here";
      const t = meta.times[i];
      shot.addEventListener("click", () => { v.currentTime = t; v.play().catch(() => {}); });
      board.append(shot);
    }
  }
  const credit = $("m-caption");
  const title = Object.assign(el("a", "", item.title || "untitled"), { href: item.page, target: "_blank", rel: "noopener" });
  const licence = Object.assign(el("a", "", "CC BY 2.0"), { href: "https://creativecommons.org/licenses/by/2.0/",
                                                            target: "_blank", rel: "noopener" });
  credit.replaceChildren(playing ? "The frames of the moment as the search saw them; the outlined one matches best. " : "",
                         "“", title, `” by ${item.author} on Flickr, `, licence,
                         item.kind === "video" ? ", shown smaller and without its sound." : ".");
  v.hidden = item.kind !== "video";
  img.hidden = item.kind !== "photo";
  if (item.kind === "video") {
    v.src = MEDIA + item.file;
    v.onloadedmetadata = () => { v.currentTime = playing ? playing.start : 0; v.play().catch(() => {}); };
    v.onerror = () => { credit.prepend("This browser could not load the video. "); };
  } else {
    img.src = MEDIA + item.file;
    img.alt = item.title || item.file;
  }
  $("moment").showModal();
}

$("m-video").addEventListener("timeupdate", () => {
  const v = $("m-video");
  if (playing && v.currentTime >= playing.end && !v.paused) v.pause();
});
$("m-again").addEventListener("click", () => {
  const v = $("m-video");
  if (playing) { v.currentTime = playing.start; v.play().catch(() => {}); }
});
$("m-close").addEventListener("click", () => $("moment").close());
$("moment").addEventListener("close", () => {
  const v = $("m-video");
  v.pause();
  v.removeAttribute("src");
  v.load();
  $("m-photo").removeAttribute("src");
});

function pick(query) {
  // a description from the list, one of the visitor's own (embedded here, when the page has a text tower), or none:
  // the library
  query = (query || "").trim().slice(0, 200);
  const known = suggestions.findIndex((s) => s === query);
  const asking = known >= 0 || (query && meta.text_tower);
  history.replaceState(null, "", asking ? `?q=${encodeURIComponent(query)}` : location.pathname);
  document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c.textContent === query));
  if (meta.text_tower) $("q").value = query;
  asked++;
  if (known >= 0) showMoments(query, queriesOf(known), null);
  else if (asking) ask(query, asked);
  else showLibrary();
}

async function download(url) {
  // a file's bytes, telling `loading` the share received
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body || !total) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    if (loading) loading(Math.min(got / total, 1));
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const part of parts) {
    out.set(part, at);
    at += part.length;
  }
  return out;
}

function textTower() {
  // the small model's text tower and onnxruntime-web, loaded once (the browser then keeps them); a failed load is
  // tried again at the next description
  if (!tower) {
    tower = (async () => {
      const [ort, clip] = await Promise.all([import("./ort/ort.wasm.min.mjs"), import("./clip.js")]);
      ort.env.wasm.numThreads = 1;  // a page of GitHub Pages is not cross-origin isolated: one thread, as measured
      ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
      return clip.TextTower.load(ort, await download(meta.text_tower.onnx), meta.text_tower.merges);
    })();
    tower.catch(() => { tower = null; });
  }
  return tower;
}

async function ask(query, turn) {
  // the visitor's own description: embedded here by the text tower, then searched like the others
  $("results").replaceChildren();
  const say = (text) => { if (turn === asked) $("status").textContent = text; };
  const size = `${Math.round(meta.text_tower.mb)} MB`;
  loading = (share) => say(`Downloading whenframe's small model to embed your description here: ` +
                           `${Math.round(100 * share)} % of ${size}, once.`);
  say(`Embedding “${query}” in your browser…`);
  try {
    const t = await textTower();
    if (turn !== asked) return;
    say(`Embedding “${query}” in your browser…`);
    const t0 = performance.now();
    const v = await t.embed(query);
    if (turn !== asked) return;
    showMoments(query, [v], Math.round(performance.now() - t0));
  } catch {
    say("This browser could not run whenframe's small model. The descriptions below work without it.");
  }
}

// ---- the model's numbers ----

function numbers(sum) {
  $("t-video").textContent = pct(sum.video);
  $("t-moment").textContent = pct(sum.moment);
  // the large and the small models' rows, once each ships (--model large, --model small)
  const large = (key) => sum.large ? [["whenframe, large", sum.large[key], "--model large, on a CPU", true]] : [];
  const small = (key) => sum.small ? [["whenframe, small", sum.small[key], "--model small: this page's", true]] : [];
  const panels = [
    { title: "Find the video among 979 personal videos", sub: "DiDeMo test: the right video in the first five",
      rows: [...large("video"), ["whenframe", sum.video, "on a CPU", true], ...small("video"),
             ["One image per video", sum.one_image, "its middle frame, SigLIP 2 B/16, on a CPU"],
             [sum.published.name, sum.published["R@5"], "trained on DiDeMo, on a GPU, as its authors report"]] },
    { title: "Find the moment among 979 videos", sub: "DiDeMo test: the right seconds in the first five, all videos at once",
      rows: [...large("moment"), ["whenframe", sum.moment, "on a CPU", true], ...small("moment"),
             ["One keyframe per shot", sum.keyframe, "as home video tools index videos, on a CPU"]] },
    { title: "Place the moment in a given video", sub: "Charades-STA, never trained on it: the first answer right",
      rows: [...large("charades"), ["whenframe", sum.charades, "on a CPU", true], ...small("charades"),
             ...sum.charades_others.map((x) => [x.name, x.R1, "as its authors report"])] },
  ];
  const top = Math.max(...panels.flatMap((p) => p.rows.map((r) => r[1])));
  const scale = Math.ceil(top * 10) / 10;  // the same scale in every panel
  const tip = $("tip"), figure = $("chart"), table = $("chart-table");
  table.replaceChildren();
  const head = el("tr");
  head.append(el("th", "", "test"), el("th", "", "system"), el("th", "", "share right"));
  table.append(head);
  $("panels").replaceChildren(...panels.map((p) => {
    const box = el("div", "panel");
    box.append(el("h3", "", p.title), el("p", "", p.sub));
    for (const [name, value, how, me] of [...p.rows].sort((a, b) => b[1] - a[1])) {
      const row = el("div", me ? "bar-row me" : "bar-row");
      row.tabIndex = 0;
      row.setAttribute("aria-label", `${name}: ${pct(value)}, ${how}`);
      const track = el("div", "track"), bar = el("div", "bar");
      bar.style.width = `calc((100% - 64px) * ${value / scale})`;
      track.append(bar, el("span", "v", pct(value)));
      row.append(el("div", "name", name), track);
      const showTip = () => {
        tip.replaceChildren(el("b", "", pct(value)), el("span", "", `${name}, ${how}`));
        tip.hidden = false;
        const f = figure.getBoundingClientRect(), r = bar.getBoundingClientRect();
        tip.style.left = `${Math.min(r.right - f.left + 8, f.width - tip.offsetWidth - 8)}px`;
        tip.style.top = `${r.top - f.top - tip.offsetHeight - 6}px`;
      };
      row.addEventListener("pointerenter", showTip);
      row.addEventListener("focus", showTip);
      row.addEventListener("pointerleave", () => { tip.hidden = true; });
      row.addEventListener("blur", () => { tip.hidden = true; });
      box.append(row);
      const tr = el("tr");
      tr.append(el("td", "", p.title), el("td", "", `${name} (${how})`), el("td", "", pct(value)));
      table.append(tr);
    }
    return box;
  }));
}

// ---- start ----

async function start() {
  const get = (name, kind) => fetch(DATA + name).then((r) => (kind === "json" ? r.json() : r.arrayBuffer()));
  $("status").textContent = "Loading the library's index…";
  [meta, suggestions] = await Promise.all([get("frames.json", "json"), get("queries.json", "json")]);
  models = await Promise.all(meta.models.map(async (m) => {
    const [f, o, q] = await Promise.all([get(`frames.${m.name}.bin`), get(`offsets.${m.name}.bin`),
                                         get(`queries.${m.name}.bin`)]);
    return { ...m, frames: half(f), offsets: new Float32Array(o), queries: new Float32Array(q) };
  }));
  rowsOf = meta.items.map(() => []);
  meta.item.forEach((f, i) => rowsOf[f].push(i));
  if (meta.text_tower) {
    $("ask").hidden = false;
    $("privacy").hidden = false;
    $("how").textContent = "Describe a moment in your own words, or pick one below:";
    $("q").addEventListener("focus", () => textTower(), { once: true });  // loads while the visitor types
  }
  const videos = meta.items.filter((x) => x.kind === "video");
  const minutes = Math.round(videos.reduce((t, x) => t + x.duration, 0) / 60);
  const years = meta.items.map((x) => x.taken.slice(0, 4)).sort();
  $("what").textContent = `Someone's phone, ${years[0]}–${years[years.length - 1]}: ${videos.length} videos ` +
    `(${minutes} minutes) and ${meta.items.length - videos.length} photos`;
  $("n-files").textContent = String(meta.items.length);
  for (const text of suggestions) {
    const chip = el("button", "chip", text);
    chip.type = "button";
    chip.addEventListener("click", () => pick(chip.classList.contains("on") ? null : text));
    $("chips").append(chip);
  }
  fetch(DATA + "summary.json").then((r) => r.json()).then(numbers).catch(() => {});
  pick(new URLSearchParams(location.search).get("q"));
}

$("all").addEventListener("click", () => pick(null));
$("ask").addEventListener("submit", (e) => {
  e.preventDefault();
  pick($("q").value);
});
start();
