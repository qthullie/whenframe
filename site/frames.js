// A video file's frames, read by the browser as the tool reads them with ffmpeg (whenframe/video.py,
// `fps=1,scale=240:240:flags=bilinear`), so that the page's embeddings are the tool's:
//   - one frame a second: for second k, the last frame shown before k + 0.5 s, counted from the video's first frame
//     (ffmpeg's fps filter rounds each frame's time to the nearest tick and keeps the last one of each);
//   - squashed to SIZE x SIZE by swscale's bilinear filter (a tent as wide as the shrinking), in RGB;
//   - a frame kept only when the picture changed since the last kept one (their 16 x 16 grey thumbnails differ by
//     more than 4 on average, on the 0-255 scale) or after 4 frames in a row were skipped, so that a still shot
//     costs one embedding instead of one a second.

export const SIZE = 240;
const THRESHOLD = 4.0, MAX_GAP = 4, THUMB = 16;
const BEFORE = 1e-3;  // seconds before the half tick: the frame shown then is the last one that starts before it

function once(target, event) {
  return new Promise((resolve, reject) => {
    const ok = () => { target.removeEventListener("error", bad); resolve(); };
    const bad = () => {
      target.removeEventListener(event, ok);
      reject(new Error("the browser cannot read this video"));
    };
    target.addEventListener(event, ok, { once: true });
    target.addEventListener("error", bad, { once: true });
  });
}

async function firstFrame(video, w, h) {
  // when the video's first frame starts on the browser's clock (0, or the container's start time): from the first
  // two changes of picture, found by halving (a frame lasts what the next one lasts); 0 for a still video
  const c = new OffscreenCanvas(32, 32), ctx = c.getContext("2d", { willReadFrequently: true });
  const look = async (t) => {
    await seek(video, t);
    ctx.drawImage(video, 0, 0, w, h, 0, 0, 32, 32);
    return ctx.getImageData(0, 0, 32, 32).data;
  };
  const differs = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
    return s / a.length > 0.5;
  };
  const change = async (from) => {
    // the first time after `from` when the picture is no longer the one shown at `from`, within 0.25 s
    const ref = await look(from);
    let lo = from, hi = from + 0.25;
    if (!differs(ref, await look(hi))) return null;
    while (hi - lo > 5e-4) {
      const mid = (lo + hi) / 2;
      if (differs(ref, await look(mid))) hi = mid; else lo = mid;
    }
    return hi;
  };
  const one = await change(0);
  if (one === null) return 0;
  const two = await change(one + 1e-3);
  if (two === null) return 0;
  return Math.max(0, one - (two - one));
}

async function seek(video, t) {
  const seeked = once(video, "seeked");
  video.currentTime = t;
  await seeked;
}

// swscale's bilinear filter from `src` pixels to `dst`: for each output pixel, its source pixels and weights (a tent
// of half-width max(1, src / dst) around the output pixel's centre, normalised)
export function tent(src, dst) {
  const ratio = src / dst, half = Math.max(1, ratio), out = [];
  for (let i = 0; i < dst; i++) {
    const centre = (i + 0.5) * ratio - 0.5, idx = [], w = [];
    let sum = 0;
    for (let x = Math.floor(centre - half) + 1; x <= Math.floor(centre + half); x++) {
      const v = 1 - Math.abs(x - centre) / half;
      if (v <= 0) continue;
      idx.push(Math.min(src - 1, Math.max(0, x)));
      w.push(v);
      sum += v;
    }
    out.push({ idx: Int32Array.from(idx), w: Float32Array.from(w, (v) => v / sum) });
  }
  return out;
}

// RGBA (h, w) -> RGB (size, size), separable: rows first, then columns
export function resize(rgba, w, h, wx, wy, size = SIZE) {
  const rows = new Float32Array(h * size * 3);
  for (let y = 0; y < h; y++) {
    for (let i = 0; i < size; i++) {
      const { idx, w: k } = wx[i];
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < idx.length; j++) {
        const o = (y * w + idx[j]) * 4;
        r += k[j] * rgba[o]; g += k[j] * rgba[o + 1]; b += k[j] * rgba[o + 2];
      }
      const t = (y * size + i) * 3;
      rows[t] = r; rows[t + 1] = g; rows[t + 2] = b;
    }
  }
  const out = new Uint8Array(size * size * 3);
  for (let y = 0; y < size; y++) {
    const { idx, w: k } = wy[y];
    for (let i = 0; i < size; i++) {
      let r = 0, g = 0, b = 0;
      for (let j = 0; j < idx.length; j++) {
        const t = (idx[j] * size + i) * 3;
        r += k[j] * rows[t]; g += k[j] * rows[t + 1]; b += k[j] * rows[t + 2];
      }
      const o = (y * size + i) * 3;
      out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b);
    }
  }
  return out;
}

export function thumbnail(rgb, size = SIZE) {
  // as video.thumbnails: the grey mean over blocks of (size / 16)^2 pixels, the last rows and columns left out
  const k = Math.floor(size / THUMB), out = new Float32Array(THUMB * THUMB);
  for (let by = 0; by < THUMB; by++) {
    for (let bx = 0; bx < THUMB; bx++) {
      let s = 0;
      for (let y = by * k; y < (by + 1) * k; y++) {
        for (let x = bx * k, o = (y * size + x) * 3; x < (bx + 1) * k; x++, o += 3) s += (rgb[o] + rgb[o + 1] + rgb[o + 2]) / 3;
      }
      out[by * THUMB + bx] = s / (k * k);
    }
  }
  return out;
}

// a small picture of what the canvas shows, for the results: `height` pixels high, WebP
async function picture(canvas, w, h, height) {
  const small = new OffscreenCanvas(Math.max(1, Math.round((w * height) / h)), height);
  const ctx = small.getContext("2d");
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(canvas, 0, 0, small.width, small.height);
  return small.convertToBlob({ type: "image/webp", quality: 0.7 });
}

// A photo as the tool reads it (video.read_photo: ffmpeg, scale=240:240 bilinear): {rgb, thumb}
export async function photo(file, { size = SIZE, thumb = 0 } = {}) {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const w = bitmap.width, h = bitmap.height, canvas = new OffscreenCanvas(w, h);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgb = resize(ctx.getImageData(0, 0, w, h).data, w, h, tent(w, size), tent(h, size), size);
  return { rgb, thumb: thumb ? await picture(canvas, w, h, thumb) : null, width: w, height: h };
}

// The kept frames of `file` (a File or Blob), one by one: {time, rgb, index, count, thumb}; `onStart({duration, width,
// height})` hears about the video before its first frame; `thumb` (pixels high) asks for a small picture of each.
export async function* frames(file, { size = SIZE, onStart, thumb = 0 } = {}) {
  const video = document.createElement("video");
  video.muted = true;
  video.preload = "auto";
  video.playsInline = true;
  const url = URL.createObjectURL(file);
  video.src = url;
  try {
    await once(video, "loadedmetadata");
    const duration = video.duration, w = video.videoWidth, h = video.videoHeight;
    if (!Number.isFinite(duration) || duration <= 0 || !w || !h) throw new Error("the browser cannot read this video");
    onStart?.({ duration, width: w, height: h });
    const first = await firstFrame(video, w, h);
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    const wx = tent(w, size), wy = tent(h, size);
    const count = Math.max(1, Math.round(duration));
    let last = null, skipped = 0;
    for (let k = 0; k < count; k++) {
      await seek(video, Math.min(first + k + 0.5 - BEFORE, duration - BEFORE));
      ctx.drawImage(video, 0, 0);
      const rgb = resize(ctx.getImageData(0, 0, w, h).data, w, h, wx, wy, size);
      const grey = thumbnail(rgb, size);
      let differs = last === null || skipped >= MAX_GAP;
      if (!differs) {
        let d = 0;
        for (let j = 0; j < grey.length; j++) d += Math.abs(grey[j] - last[j]);
        differs = d / grey.length > THRESHOLD;
      }
      if (differs) {
        last = grey;
        skipped = 0;
        yield { time: k, rgb, index: k, count, thumb: thumb ? await picture(canvas, w, h, thumb) : null };
      } else {
        skipped += 1;
      }
    }
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

// RGB frames (n, size, size, 3) as the image tower reads them: channels first, x / 127.5 - 1 (encoder.encode_images)
export function pixels(list, size = SIZE) {
  const plane = size * size, out = new Float32Array(list.length * 3 * plane);
  list.forEach((rgb, b) => {
    const o = b * 3 * plane;
    for (let p = 0; p < plane; p++) {
      out[o + p] = rgb[3 * p] / 127.5 - 1;
      out[o + plane + p] = rgb[3 * p + 1] / 127.5 - 1;
      out[o + 2 * plane + p] = rgb[3 * p + 2] / 127.5 - 1;
    }
  });
  return out;
}
