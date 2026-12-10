// The model's runtime, shared by the page's two libraries (someone's phone and the visitor's own videos):
// onnxruntime-web and the text tower, each loaded once, whichever library asks first; the browser then keeps the
// files. One build of onnxruntime-web for the whole page: the one with WebGPU when the browser has it (its processor
// path runs the text tower), the lighter one without.

const TEXT = { onnx: "models/pe-core-s16-240-text-web.onnx", merges: "models/pe-core-s16-240-merges.txt" };

let runtimePromise = null, towerPromise = null, towerSettled = false;
const watchers = new Set();  // progress callbacks of the callers waiting for the text tower

// WebGPU, unless the visitor asks for the processor only (?cpu); read once, as the page opens
const GPU = Boolean(navigator.gpu) && !new URLSearchParams(location.search).has("cpu");
export const wantsGpu = () => GPU;

export async function bytes(url, progress) {
  // a file's bytes, telling progress(received, total) as they arrive (total 0 when the server does not say)
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = Number(r.headers.get("content-length")) || 0;
  if (!r.body) return new Uint8Array(await r.arrayBuffer());
  const reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    progress?.(got, total);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

export function runtime() {
  // { ort, clip }: onnxruntime-web and the text tower's code
  if (!runtimePromise) {
    runtimePromise = (async () => {
      const [ort, clip] = await Promise.all([
        wantsGpu() ? import("./ort/ort.webgpu.min.mjs") : import("./ort/ort.wasm.min.mjs"), import("./clip.js"),
      ]);
      ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
      ort.env.logLevel = "error";  // not its notes on which operations stay on the processor
      // a page of GitHub Pages is not cross-origin isolated: one thread there
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
      return { ort, clip };
    })();
    runtimePromise.catch(() => { runtimePromise = null; });
  }
  return runtimePromise;
}

export function textTower(progress) {
  // the model's text tower, downloaded once; progress(received, total) while it downloads, for every caller waiting
  if (progress && !towerSettled) watchers.add(progress);
  if (!towerPromise) {
    towerSettled = false;
    towerPromise = (async () => {
      const { ort, clip } = await runtime();
      const model = await bytes(TEXT.onnx, (got, total) => watchers.forEach((w) => w(got, total)));
      return clip.TextTower.load(ort, model, TEXT.merges);
    })();
    const done = () => { towerSettled = true; watchers.clear(); };
    towerPromise.then(done, () => { done(); towerPromise = null; });
  }
  return towerPromise;
}
