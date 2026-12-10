// whenframe in the browser: the videos and photos dropped on the page are read here (frames.js), embedded by the
// model's image tower (onnxruntime-web, on the graphics card through WebGPU when the browser has it), kept in this
// browser (IndexedDB) and searched as the tool searches (search.js, order.js). Nothing is sent anywhere. The page's
// search box searches them once there are some (target.js); someone's phone (app.js) otherwise.

import { frames, photo, pixels } from "./frames.js";
import { bytes, runtime, textTower, wantsGpu } from "./runtime.js";
import { MODEL, bankOffsets, clauses, npy, search, searchOrdered } from "./search.js";
import { setTarget, target } from "./target.js";

const $ = (id) => document.getElementById(id);
const BATCH = 16, THUMB = 180;
// descriptions the sample videos answer well, offered once they are read
const TRIES = ["people dancing", "a horse galloping", "a soccer match in a stadium", "a boat on the water",
               "fireworks explode, then smoke fills the sky", "a man stirs a pot, then he tastes the food"];
// the sample videos' themes (library.json), one video each
const THEMES = ["dog", "beach", "cooking", "dancing", "fireworks", "cat", "soccer", "parade", "swimming", "horse", "birds",
                "train", "concert", "skateboard", "boat", "cycling"];
const URLS = {
  vision: "models/pe-core-s16-240-open-vision-web.onnx",
  order: "models/pe-core-s16-240-open-order-web.onnx",
  bank: "models/bank-pe-core-s16-240.npy",
};
const HINT = "Describe a moment in your videos, in English. Two in order? Write “A, then B”.";
const VERSION = 1;  // of what is kept for a file: another version indexes the file again
const VIDEO = /\.(mp4|m4v|mov|webm|mkv|ogv|avi|3gp)$/i, IMAGE = /\.(jpe?g|png|webp|gif|avif|bmp)$/i;

const files = new Map();  // key -> File, this visit
let records = [];  // what the browser keeps of each file indexed (IndexedDB)
let lib = null, models = null, busy = false;
let asked = 0;  // the latest search asked for: an older one finishing late is not shown
let searching = false, grew = false;  // a search of the library as it is read; the library grew meanwhile
const shown = [];  // object URLs of the results' pictures

const clock = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
const keyOf = (f) => `${f.name}|${f.size}|${f.lastModified}`;
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const mine = () => target() === "yours";  // the visitor's library is the one the search box searches

function status(text, { warn = false, share = null } = {}) {
  // the reading of the files, under the place where they are dropped
  $("y-status").textContent = text;
  $("y-status").classList.toggle("warn", warn);
  $("y-bar").hidden = share === null;
  if (share !== null) $("y-bar").firstElementChild.style.width = `${Math.round(100 * share)}%`;
}

function say(text) {
  // a line about the search, above the results, while the visitor's library is the one searched
  if (mine()) $("status").textContent = text;
}

// ---- what the browser keeps ----

// "files": what was learnt of each file; "folders": the folders opened with "Choose a folder", whose files the page
// may read again on a later visit (the browser asks the visitor first)
function store(name, mode, work) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open("whenframe", 2);
    open.onupgradeneeded = () => {
      const db = open.result;
      if (!db.objectStoreNames.contains("files")) db.createObjectStore("files", { keyPath: "key" });
      if (!db.objectStoreNames.contains("folders")) db.createObjectStore("folders", { keyPath: "name" });
    };
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const tx = open.result.transaction(name, mode), req = work(tx.objectStore(name));
      tx.oncomplete = () => { open.result.close(); resolve(req?.result); };
      tx.onerror = () => { open.result.close(); reject(tx.error); };
    };
  });
}
const kept = () => store("files", "readonly", (s) => s.getAll());
const keep = (rec) => store("files", "readwrite", (s) => s.put(rec));
const folders = () => store("folders", "readonly", (s) => s.getAll());
const keepFolder = (handle) => store("folders", "readwrite", (s) => s.put({ name: handle.name, handle }));
const forget = async () => {
  await store("files", "readwrite", (s) => s.clear());
  await store("folders", "readwrite", (s) => s.clear());
};

// ---- the model ----

function load() {
  if (!models) {
    models = (async () => {
      const sizes = {}, got = {};
      const progress = (name) => (n, total) => {
        got[name] = n;
        sizes[name] = total || sizes[name] || n;
        const all = Object.values(sizes).reduce((a, b) => a + b, 0), have = Object.values(got).reduce((a, b) => a + b, 0);
        status(`Downloading whenframe's model, once (then your browser keeps it): ${Math.round(have / 1e6)} of about 100 MB`,
               { share: Math.min(1, have / Math.max(all, 1e8)) });
      };
      // the text tower is shared with someone's phone: already there if a description was typed for it
      const [{ ort }, vision, order, bankBytes, text] = await Promise.all([
        runtime(), bytes(URLS.vision, progress("vision")), bytes(URLS.order, progress("order")),
        bytes(URLS.bank, progress("bank")), textTower(progress("text")),
      ]);
      status("Starting the model…", { share: 1 });
      let ep = "wasm";
      let visionSession = null, orderSession = null;
      if (wantsGpu()) {
        try {
          visionSession = await ort.InferenceSession.create(vision, { executionProviders: ["webgpu"], logSeverityLevel: 3 });
          orderSession = await ort.InferenceSession.create(order, { executionProviders: ["webgpu"], logSeverityLevel: 3 });
          ep = "webgpu";
        } catch (e) {
          console.warn("WebGPU unavailable, using the processor:", e);
          visionSession = orderSession = null;
        }
      }
      visionSession ??= await ort.InferenceSession.create(vision, { executionProviders: ["wasm"], logSeverityLevel: 3 });
      orderSession ??= await ort.InferenceSession.create(order, { executionProviders: ["wasm"], logSeverityLevel: 3 });
      const bank = npy(bankBytes.buffer).data;
      status(ep === "webgpu" ? "The model is ready, on your graphics card (WebGPU)."
                             : "The model is ready, on the processor (this browser has no WebGPU).");
      return { ort, ep, vision: visionSession, order: orderSession, text, bank };
    })();
    models.catch((e) => { models = null; status(`The model could not start: ${e.message}`, { warn: true }); });
  }
  return models;
}

async function embedImages(m, list) {
  const n = list.length, x = pixels(list);
  const out = await m.vision.run({ pixel_values: new m.ort.Tensor("float32", x, [n, 3, 240, 240]) });
  const e = Float32Array.from(out.image_embeds.data), d = MODEL.dim;
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < d; j++) s += e[i * d + j] ** 2;
    s = Math.sqrt(s) || 1;
    for (let j = 0; j < d; j++) e[i * d + j] /= s;
  }
  return e;
}

// ---- indexing ----

async function index(m, file, done, total) {
  const d = MODEL.dim, base = { key: keyOf(file), name: file.name, size: file.size, lastModified: file.lastModified,
                                model: MODEL.name, version: VERSION };
  if (IMAGE.test(file.name) || file.type.startsWith("image/")) {
    const p = await photo(file, { thumb: THUMB });
    const emb = await embedImages(m, [p.rgb]);
    return { ...base, kind: "photo", duration: 0, times: new Float32Array([0]), emb,
             offsets: bankOffsets(emb, m.bank, d), thumbs: [p.thumb] };
  }
  const times = [], embs = [], thumbs = [];
  let batch = [], duration = 0;
  const flush = async () => {
    if (!batch.length) return;
    embs.push(await embedImages(m, batch.map((f) => f.rgb)));
    batch = [];
  };
  for await (const f of frames(file, { thumb: THUMB, onStart: (v) => { duration = v.duration; } })) {
    times.push(f.time);
    thumbs.push(f.thumb);
    batch.push(f);
    if (batch.length === BATCH) await flush();
    status(`Reading ${file.name}: ${f.index + 1} of ${f.count} s · file ${done + 1} of ${total}` + (m.ep === "webgpu" ? ""
           : " · on the processor (no WebGPU in this browser), a few seconds of video a second"),
           { share: (done + (f.index + 1) / f.count) / total });
  }
  await flush();
  const emb = new Float32Array(times.length * d);
  let at = 0;
  for (const e of embs) { emb.set(e, at); at += e.length; }
  return { ...base, kind: "video", duration, times: Float32Array.from(times), emb, offsets: bankOffsets(emb, m.bank, d),
           thumbs };
}

async function add(list) {
  const wanted = list.filter((f) => VIDEO.test(f.name) || IMAGE.test(f.name) || /^(video|image)\//.test(f.type));
  if (!wanted.length) { status("No video or photo among these files.", { warn: true }); return; }
  if (busy) { status("Still reading the files before these: drop them again in a moment.", { warn: true }); return; }
  busy = true;
  try {
    const m = await load();
    const have = new Set(records.map((r) => r.key)), failed = [];
    let done = 0, read = 0, seconds = 0;
    const t0 = performance.now();
    for (const file of wanted) {
      files.set(keyOf(file), file);
      if (have.has(keyOf(file))) { done++; continue; }
      try {
        const rec = await index(m, file, done, wanted.length);
        await keep(rec);
        records.push(rec);
        have.add(rec.key);
        read++;
        seconds += rec.duration;
      } catch (e) {
        console.warn(file.name, e);
        failed.push(file.name);
      }
      done++;
      build();
      if (records.length && mine()) again();  // results that grow with the library, as each file is read
      else if (records.length) setTarget("yours");  // its listener searches the box's words there (refresh)
    }
    build();
    if (records.length) setTarget("yours");
    const took = (performance.now() - t0) / 1000;
    const summary = read ? `Read ${read} file${read > 1 ? "s" : ""} in ${took.toFixed(0)} s` +
                         (seconds ? ` (${(seconds / took).toFixed(0)} s of video a second, ${m.ep === "webgpu" ? "WebGPU" : "processor"}).` : ".")
                       : failed.length ? "" : "Already read: search away.";
    const unread = failed.length
      ? ` This browser could not read ${failed.length === 1 ? failed[0] : `${failed.length} files (${failed.slice(0, 3).join(", ")}${failed.length > 3 ? ", …" : ""})`}:` +
        " its format may be one it does not play (HEIC photos, or HEVC videos outside Safari and Edge)."
      : "";
    status((summary + unread).trim(), { warn: failed.length > 0 });
  } finally {
    busy = false;
  }
  again();  // the whole library, now read: its results no longer "so far"
}

function build() {
  const d = MODEL.dim, items = [];
  let n = 0;
  for (const r of records) n += r.times.length;
  const emb = new Float32Array(n * d), times = new Float32Array(n), offsets = new Float32Array(n);
  let at = 0;
  for (const r of records) {
    items.push({ name: r.name, key: r.key, duration: r.duration, start: at, count: r.times.length });
    emb.set(r.emb, at * d);
    times.set(r.times, at);
    offsets.set(r.offsets, at);
    at += r.times.length;
  }
  lib = { items, emb, times, offsets };
  const videos = records.filter((r) => r.kind === "video"), minutes = videos.reduce((a, r) => a + r.duration, 0) / 60;
  const playable = records.filter((r) => files.has(r.key)).length;
  $("y-lib").hidden = !records.length;
  $("y-libtext").textContent = `This browser keeps ${videos.length} video${videos.length === 1 ? "" : "s"} (${minutes.toFixed(0)} min)` +
    ` and ${records.length - videos.length} photo${records.length - videos.length === 1 ? "" : "s"}; ${playable} can be played now.`;
  $("target").hidden = !records.length;
  $("to-yours").textContent = `Your videos · ${records.length}`;
  $("to-yours").classList.toggle("on", mine());
  $("to-demo").classList.toggle("on", !mine());
}

function refresh() {
  // the visitor's library just became the one searched: what the box holds, searched there, unless it is one of
  // someone's phone's suggestions
  const box = $("q");
  if (box.dataset.example) { box.value = ""; delete box.dataset.example; }
  const q = box.value.trim();
  $("results").replaceChildren();
  if (q && records.length) again();
  else say(records.length ? HINT : "");
}

function again() {
  // the box's words searched in the visitor's library as it is now, one search at a time: a file read meanwhile
  // has them searched once more after
  const q = $("q").value.trim();
  if (!mine() || !q || $("q").dataset.example) return;
  if (searching) { grew = true; return; }
  searching = true;
  grew = false;
  ask(q).catch((err) => status(`The search failed: ${err.message}`, { warn: true })).finally(() => {
    searching = false;
    if (grew) again();
  });
}

// ---- the search ----

async function ask(query) {
  const turn = ++asked;
  const m = await load();
  if (!mine()) return;
  const parts = clauses(query);
  const t0 = performance.now();
  const q = await m.text.embed(query);
  let hits;
  if (parts) {
    const both = new Float32Array(2 * MODEL.dim);
    both.set(await m.text.embed(parts[0]), 0);
    both.set(await m.text.embed(parts[1]), MODEL.dim);
    hits = await searchOrdered(lib, q, both, { ort: m.ort, session: m.order }, 24);
  } else {
    hits = search(lib, q, 24);
  }
  if (mine() && turn === asked) show(hits, parts, performance.now() - t0);
}

function show(hits, parts, ms) {
  shown.splice(0).forEach((u) => URL.revokeObjectURL(u));
  const grid = $("results");
  grid.replaceChildren();
  say(hits.length
    ? `${hits.length} moment${hits.length > 1 ? "s" : ""} in ${ms.toFixed(0)} ms` +
      (parts ? ` — “${parts[0]}”, then “${parts[1]}”, placed by the order head.` : ".")
    : busy ? "Nothing matches well enough so far: the other files are still being read."
    : "Nothing matches well enough: try other words.");
  for (const h of hits) {
    const it = lib.items[h.item], rec = records.find((r) => r.key === it.key);
    const card = el("div", "card");
    card.tabIndex = 0;
    const pic = el("div", "pic"), thumb = rec?.thumbs[h.row - it.start];
    if (thumb) {
      const u = URL.createObjectURL(thumb);
      shown.push(u);
      pic.style.backgroundImage = `url(${u})`;
    }
    if (it.duration) pic.append(el("span", "", `${clock(h.start)} – ${clock(h.end)}`));
    const meta = el("div", "meta");
    meta.append(el("div", "name", it.name), el("div", "sure", `${(100 * h.confidence).toFixed(1)} % sure`));
    card.append(pic, meta);
    if (!files.has(it.key)) card.classList.add("missing");
    const open = () => play(it, h);
    card.addEventListener("click", open);
    card.addEventListener("keydown", (e) => { if (e.key === "Enter") open(); });
    grid.append(card);
  }
}

function play(it, h) {
  const file = files.get(it.key);
  if (!file) { say(`Drop ${it.name} on the page again to play it: the browser keeps what it learnt, not the file.`); return; }
  const url = URL.createObjectURL(file), body = $("pbody");
  $("ptitle").textContent = it.name;
  $("pwhen").textContent = it.duration ? `${clock(h.start)} – ${clock(h.end)}` : "";
  if (!it.duration) {
    const img = el("img");
    img.src = url;
    body.replaceChildren(img);
  } else {
    const v = el("video");
    v.controls = true;
    v.src = url;
    v.addEventListener("loadedmetadata", () => { v.currentTime = h.start; v.play().catch(() => {}); }, { once: true });
    const stop = () => { if (v.currentTime >= h.end) { v.pause(); v.removeEventListener("timeupdate", stop); } };
    v.addEventListener("timeupdate", stop);
    body.replaceChildren(v);
  }
  const dialog = $("player");
  dialog.addEventListener("close", () => { body.replaceChildren(); URL.revokeObjectURL(url); }, { once: true });
  dialog.showModal();
}

// ---- files in ----

async function entries(item) {
  // the files of a dropped item, a folder read through
  const entry = item.webkitGetAsEntry?.();
  if (!entry) { const f = item.getAsFile(); return f ? [f] : []; }
  const out = [];
  const walk = async (e) => {
    if (e.isFile) { out.push(await new Promise((ok, bad) => e.file(ok, bad))); return; }
    const reader = e.createReader();
    for (;;) {
      const batch = await new Promise((ok, bad) => reader.readEntries(ok, bad));
      if (!batch.length) break;
      for (const c of batch) await walk(c);
    }
  };
  await walk(entry);
  return out;
}

async function folderFiles(dir, out = []) {
  for await (const h of dir.values()) {
    if (h.kind === "file") out.push(await h.getFile());
    else await folderFiles(h, out);
  }
  return out;
}

function wire() {
  const drop = $("drop");
  document.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  document.addEventListener("dragleave", (e) => { if (!e.relatedTarget) drop.classList.remove("over"); });
  document.addEventListener("drop", async (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    const items = [...(e.dataTransfer?.items || [])].filter((i) => i.kind === "file");
    const list = (await Promise.all(items.map(entries))).flat();
    add(list.length ? list : [...(e.dataTransfer?.files || [])]);
  });
  $("pick").addEventListener("click", () => $("files").click());
  $("files").addEventListener("change", () => { add([...$("files").files]); $("files").value = ""; });
  if ("showDirectoryPicker" in window) {
    $("folder").hidden = false;
    $("folder").addEventListener("click", async () => {
      let dir;
      try { dir = await window.showDirectoryPicker(); } catch (e) { if (e.name === "AbortError") return; throw e; }
      keepFolder(dir).catch((e) => console.warn("folder not kept", e));
      add(await folderFiles(dir));
    });
  }
  $("reopen").addEventListener("click", reopen);
  $("samples").addEventListener("click", () => { $("samples").disabled = true; samples(); });
  $("ask").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("q").value.trim();
    if (mine() && q && lib) ask(q).catch((err) => status(`The search failed: ${err.message}`, { warn: true }));
  });
  $("to-yours").addEventListener("click", () => setTarget("yours"));
  $("to-demo").addEventListener("click", () => setTarget("demo"));
  document.addEventListener("whenframe:target", () => {
    $("to-yours").classList.toggle("on", mine());
    $("to-demo").classList.toggle("on", !mine());
    if (mine()) refresh();
  });
  $("pclose").addEventListener("click", () => $("player").close());
  $("forget").addEventListener("click", async () => {
    await forget();
    records = [];
    build();
    setTarget("demo");
    status("Forgotten: nothing of your videos is kept in this browser any more.");
  });
}

// The folders opened on an earlier visit, read again (the browser asks the visitor once per folder): their files can
// be played, and new ones are indexed.
async function reopen() {
  const list = [];
  for (const { handle } of await folders()) {
    try {
      if ((await handle.requestPermission({ mode: "read" })) === "granted") list.push(...(await folderFiles(handle)));
    } catch (e) {
      console.warn(handle.name, e);
    }
  }
  $("reopen").hidden = true;
  if (list.length) add(list);
}

// sample videos, for a visitor with none at hand: the demo's own, shared under CC BY 2.0 (library.json, credits.html),
// one of each theme
async function samples() {
  const library = await (await fetch("library.json")).json();
  const chosen = THEMES.map((theme) => library.find((x) => x.kind === "video" && x.theme === theme)).filter(Boolean);
  status(`Fetching ${chosen.length} sample videos from this site…`);
  const list = await Promise.all(chosen.map(async (x) => {
    const blob = await (await fetch(`media/${x.file}`)).blob();
    return new File([blob], x.file, { type: blob.type || "video/mp4", lastModified: 0 });
  }));
  await add(list);
  const chips = $("y-chips");
  chips.replaceChildren(...TRIES.map((q) => {
    const c = el("button", "chip", q);
    c.type = "button";
    c.addEventListener("click", () => { $("q").value = q; delete $("q").dataset.example; $("ask").requestSubmit(); });
    return c;
  }));
  chips.hidden = false;
}

async function start() {
  wire();
  try {
    records = (await kept()).filter((r) => r.model === MODEL.name && r.version === VERSION);
  } catch (e) {
    console.warn("no storage", e);
  }
  build();
  if (records.length) {
    setTarget("yours");  // a returning visitor finds their own library first
    say("Your library from your last visit is here: describe a moment in it, or drop more files.");
    load();  // the model, from the browser's cache: the first search does not wait for it
    const dirs = await folders().catch(() => []);
    if (dirs.length && "showDirectoryPicker" in window) {
      $("reopen").hidden = false;
      $("reopen").textContent = `Open ${dirs.map((d) => d.name).join(", ")} again, to play its videos`;
    }
  }
  if (new URLSearchParams(location.search).has("samples")) samples();
  window.whenframe = { add, ask, samples, get lib() { return lib; }, get records() { return records; }, load };
}

start();
