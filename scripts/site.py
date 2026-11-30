"""Build the data of the demo site (site/): someone's phone library, videos and photos that their authors shared on
Flickr under CC BY 2.0 (YFCC100M), indexed once as `whenframe index` indexes a new library, searched in the browser.

    python scripts/site_media.py site/media --originals DIR  # site/library.json's files, from YFCC100M's copy
    python scripts/site.py --media DIR                       # site/data/ and site/credits.html, from the originals
    python scripts/site.py --preview                         # the README's animation, docs/figures/site(-dark).webp

site/library.json lists the files: their names as a phone names them (VID_20140425_181116.mp4), their author, title,
page and licence on Flickr, and the hash that finds them in YFCC100M's copy. They were chosen by hand among the media
shared under CC BY 2.0 that are not DiDeMo's (a benchmark): animals, places, events seen from the crowd, sport, food,
nothing centred on a child or private. Writes site/data/:
    frames.MODEL.bin   each model's frame embeddings, float16, as the tool stores them
    offsets.MODEL.bin  each frame's query-bank offset times its strength, float32
    frames.json        when each frame is, which file it belongs to, the files, the models and how they are combined
    sheets/N.webp      the frames' thumbnails, 10 x 10 per sheet, in frame order (a photo is one frame)
    queries.MODEL.bin  the suggested searches, embedded here by each model (float32), and queries.json their text
    expected.json      what the tool itself finds for each suggestion, which the page is checked against
                       (scripts/site_check.mjs)
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whenframe import Library, Searcher, temporal  # noqa: E402
from whenframe.encoder import FUSED, LIBRARIES, MODELS  # noqa: E402
from whenframe.library import Settings  # noqa: E402

TILE = (160, 120)
COLS, ROWS = 10, 10
# chosen among others for what they find (scripts/site.py prints the tool's first answers to each)
SUGGESTIONS = [
    "a geyser shooting steam into the sky", "a pipe band marching down the street", "snow falling at night",
    "two cats cuddling", "a dog running in a field", "a boat in the fog", "cooking with big flames",
    "a bee on an orchid", "a clownfish", "an elevated subway train", "people dancing in a bar",
    "a vintage car in a parade", "the pyramids", "a striped lighthouse", "a leopard",
    "hot chocolate with marshmallows", "fireworks", "a castle on a hill by the sea",
]  # fmt: skip


# the models whose text tower a browser runs: the small model's, from whenframe's release models-4, put beside the
# page when the site is deployed (.github/workflows/pages.yml), with onnxruntime-web
TEXT_TOWERS = {"pe-core-s16-240": {"onnx": "models/pe-core-s16-240-text-web.onnx",
                                   "merges": "models/pe-core-s16-240-merges.txt", "mb": 64.9}}  # fmt: skip


def frames_at_one_fps(path: Path) -> np.ndarray:
    w, h = TILE
    vf = f"fps=1,scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt",
           "rgb24", "-"]  # fmt: skip
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)


def photo_tile(path: Path) -> np.ndarray:
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail(TILE, Image.LANCZOS)
    tile = Image.new("RGB", TILE)
    tile.paste(im, ((TILE[0] - im.width) // 2, (TILE[1] - im.height) // 2))
    return np.asarray(tile)


def credits_page(items: list[dict], out: Path) -> None:
    """site/credits.html: every file, its title and author on Flickr, and its licence."""
    rows = "\n".join(
        f'<tr><td>{html.escape(it["file"])}</td><td><a href="{html.escape(it["page"])}">'
        f"{html.escape(it['title'] or 'untitled')}</a></td><td>{html.escape(it['author'])}</td>"
        f'<td><a href="{html.escape(it["license_url"])}">CC BY 2.0</a></td></tr>'
        for it in items
    )
    out.write_text(f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>whenframe demo credits</title>
<link rel="icon" href="logo.svg" type="image/svg+xml">
<style>
  :root {{ --page: #f6f6f3; --ink: #0b0b0b; --ink2: #52514e; --line: #e1e0d9; --accent: #2a78d6;
           color-scheme: light; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --page: #121211; --ink: #f0efec; --ink2: #c3c2b7; --line: #2c2c2a; --accent: #3987e5;
             color-scheme: dark; }}
  }}
  body {{ margin: 0; background: var(--page); color: var(--ink); font: 15px/1.5 system-ui, sans-serif; }}
  .wrap {{ max-width: 1000px; margin: 0 auto; padding: 32px 16px 48px; }}
  a {{ color: var(--accent); }}
  p {{ color: var(--ink2); }}
  .scroll {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  td, th {{ border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }}
  td:first-child {{ font-family: ui-monospace, monospace; font-size: 13px; white-space: nowrap; }}
</style>
</head>
<body>
<div class="wrap">
<h1>The demo's videos and photos</h1>
<p>{len(items)} files that {len({it["author"] for it in items})} people shared on Flickr under the
<a href="https://creativecommons.org/licenses/by/2.0/">Creative Commons Attribution 2.0</a> licence, taken from
YFCC100M's public copy. The demo renames them as a phone names its files, shows the videos in smaller copies without
their sound and the photos at 500 pixels, and embeds them with whenframe; nothing else is changed.
<a href="./">Back to the demo</a>.</p>
<div class="scroll"><table>
<tr><th>file in the demo</th><th>title on Flickr</th><th>author</th><th>licence</th></tr>
{rows}
</table></div>
</div>
</body>
</html>
""")


def preview(out: Path, scheme: str) -> None:
    """Serve site/, drive it with scripts/site_preview.mjs (Playwright), and make an animated WebP of it."""
    import functools
    import os
    import re
    import tempfile
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from PIL import Image

    class Quiet(SimpleHTTPRequestHandler):
        """Quiet, and answering byte ranges as GitHub Pages does, so that the videos can be seeked."""

        def log_message(self, *args) -> None:
            pass

        def send_head(self):
            path = self.translate_path(self.path.split("?")[0])
            ranged = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))
            if not ranged or not os.path.isfile(path):
                return super().send_head()
            size = os.path.getsize(path)
            start, end = int(ranged[1]), int(ranged[2] or size - 1)
            f = open(path, "rb")  # noqa: SIM115 (closed by the server once copied)
            f.seek(start)
            self.send_response(206)
            for k, v in (("Content-Type", self.guess_type(path)), ("Content-Range", f"bytes {start}-{end}/{size}"),
                         ("Content-Length", str(end - start + 1)), ("Accept-Ranges", "bytes")):  # fmt: skip
                self.send_header(k, v)
            self.end_headers()
            return f

        def copyfile(self, source, outputfile) -> None:
            try:
                super().copyfile(source, outputfile)
            except (BrokenPipeError, ConnectionResetError):  # the browser seeked elsewhere
                pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "site")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run = subprocess.run(["node", str(ROOT / "scripts" / "site_preview.mjs"), f"http://127.0.0.1:{httpd.server_port}",
                                  tmp, scheme], capture_output=True, text=True, check=True)  # fmt: skip
        finally:
            httpd.shutdown()
        # captured at twice the size, kept at 1600 pixels wide: sharp at the README's 800
        frames = [Image.open(line).convert("RGB") for line in run.stdout.split()]
        size = (1600, round(frames[0].height * 1600 / frames[0].width))
        frames = [f.resize(size, Image.LANCZOS) for f in frames]
        frames[0].save(out, "WEBP", save_all=True, append_images=frames[1:], duration=140, loop=0, quality=60,
                       method=6)  # fmt: skip
    print(f"wrote {out}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")


def summary() -> dict:
    """The page's numbers, from the benchmark's results like the README's (scripts/tables.py, readme_compare):
    whenframe's model as it ships on DiDeMo's test, trained without Charades-STA's videos on Charades-STA, one image
    per video's, and what others report; the large model's (`--model large`, fourteenth round) and the small model's
    (`--model small`, sixteenth round, the page's own) the same way."""
    names = ("round13_test", "round11_test", "published_didemo", "published_charades", "didemo_test_thumbnail",
             "didemo_test")  # fmt: skip
    get = {n: json.loads((ROOT / "results" / f"{n}.json").read_text()) for n in names}
    r, shipped = get["round11_test"], get["round13_test"]["current"]["didemo"]
    video = shipped["full"]["video"]
    name, best = max(get["published_didemo"]["video_retrieval"].items(), key=lambda kv: kv[1]["R@5"])
    others = sorted(get["published_charades"]["zero_shot"], key=lambda x: -x["R1@0.5"])[:2]
    out = {
        "video": video["R@5"], "video_r1": video["R@1"],
        "moment": shipped["value"], "one_image": get["didemo_test_thumbnail"]["middle"]["R@5"],
        "published": {"name": name, "R@5": best["R@5"] / 100},
        "keyframe": get["didemo_test"]["scene"]["corpus"]["R@5 IoU>=0.5"],  # one keyframe per shot, the moments
        "charades": r["fusion-no-charades"]["charades"]["value"],
        "charades_others": [{"name": x["short"], "R1": x["R1@0.5"] / 100} for x in others],
    }  # fmt: skip
    f14 = ROOT / "results" / "round14_test.json"
    big = json.loads(f14.read_text()) if f14.exists() else {}
    if big.get("ships"):
        large = big["large"]["didemo"]
        out["large"] = {"video": large["full"]["video"]["R@5"], "moment": large["value"],
                        "charades": big["left_out"]["large-no-charades"]["value"]}  # fmt: skip
    f16 = ROOT / "results" / "round16_test.json"
    little = json.loads(f16.read_text()) if f16.exists() else {}
    if little and all(little["criteria"].values()):  # the small model ships, and this page searches with it
        small = little["small"]["didemo"]
        out["small"] = {"video": small["full"]["video"]["R@5"], "moment": small["value"],
                        "charades": little["left_out"]["small16-no-charades"]["value"]}  # fmt: skip
    return out


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="only make the animation of the site")
    ap.add_argument("--media", help="the folder of site/library.json's files (scripts/site_media.sh)")
    ap.add_argument("--model", choices=list(LIBRARIES), default="small",
                    help="the model the library is indexed and searched with: the small one, whose text tower the "
                         "page runs (sixteenth round)")  # fmt: skip
    ap.add_argument("--library", help="where the library is indexed (results/cache/site-library-MODEL)")
    ap.add_argument("--out", default=str(ROOT / "site" / "data"))
    a = ap.parse_args()
    if a.preview:
        preview(ROOT / "docs" / "figures" / "site.webp", "light")
        preview(ROOT / "docs" / "figures" / "site-dark.webp", "dark")
        return
    if not a.media:
        ap.error("--media is required to build the data")
    out, media = Path(a.out), Path(a.media)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    items = json.loads((ROOT / "site" / "library.json").read_text())
    credits_page(items, ROOT / "site" / "credits.html")

    # a new library, as `whenframe index --model` makes it: each encoder through its own temporal model
    model = LIBRARIES[a.model]
    folder = a.library or str(ROOT / "results" / "cache" / f"site-library-{a.model}")
    lib = Library(folder, Settings(model=model, temporal=temporal.for_library(model)))
    for it in items:
        lib.add(media / it["file"])
    videos, embs, times = lib.snapshot()
    by_file = {Path(v.path).name: v for v in videos}
    order = [by_file[it["file"]] for it in items]
    rows = np.concatenate([np.arange(v.start, v.start + v.count) for v in order])
    searcher = Searcher(lib)
    models = lib.settings.models
    weights = FUSED[model].weights if model in FUSED else (1.0,)

    thumbs, item_of = [], []
    for i, (it, v) in enumerate(zip(items, order, strict=True)):
        if it["kind"] == "photo":
            thumbs.append(photo_tile(media / it["file"]))
        else:
            frames = frames_at_one_fps(media / it["file"])
            thumbs += [frames[min(int(round(float(t))), len(frames) - 1)] for t in times[v.start : v.start + v.count]]
        item_of += [i] * v.count
    per_sheet = COLS * ROWS
    for s in range(0, len(thumbs), per_sheet):
        sheet = Image.new("RGB", (COLS * TILE[0], ROWS * TILE[1]))
        for k, img in enumerate(thumbs[s : s + per_sheet]):
            sheet.paste(Image.fromarray(img), ((k % COLS) * TILE[0], (k // COLS) * TILE[1]))
        sheet.save(out / "sheets" / f"{s // per_sheet}.webp", "WEBP", quality=72, method=6)

    spec = []
    for name, weight in zip(models, weights, strict=True):
        embs[name][rows].astype("<f2").tofile(out / f"frames.{name}.bin")
        strength = searcher.config.bank * searcher._tuned(name)[1]
        (searcher.offsets(name) * strength)[rows].astype("<f4").tofile(out / f"offsets.{name}.bin")
        # one at a time, as the tool embeds a search: a batch's padding changes the last digits, enough to turn a tie
        queries = np.concatenate([lib.encoder_for(name).encode_texts([t]) for t in SUGGESTIONS]).astype("<f4")
        queries.tofile(out / f"queries.{name}.bin")
        spec.append({"name": name, "dim": int(embs[name].shape[1]), "weight": weight})
    first = MODELS[models[0]]
    meta = {
        "models": spec, "library": a.model, "temporal": lib.settings.temporal, "count": int(len(rows)),
        "text_tower": TEXT_TOWERS.get(model),  # the files the page embeds a description with, when it can
        "scale": first.logit_scale, "bias": first.logit_bias,  # the first model's, for how sure a match is
        "window": searcher.config.window, "per_video": searcher.config.per_video, "moments": searcher.moments,
        "tile": list(TILE), "cols": COLS, "per_sheet": per_sheet,
        "times": [round(float(t), 2) for t in times[rows]], "item": item_of,
        "items": [{"file": it["file"], "kind": it["kind"], "duration": round(v.duration, 2), "taken": it["taken"],
                   "title": it["title"], "author": it["author"], "page": it["page"]}
                  for it, v in zip(items, order, strict=True)],
    }  # fmt: skip
    (out / "frames.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    (out / "queries.json").write_text(json.dumps(SUGGESTIONS, indent=1))
    # what the tool finds, for the check that the page searches as it does (scripts/site_check.mjs)
    expected = {}
    for q in SUGGESTIONS:
        hits = searcher.search(q, k=10)
        expected[q] = [{"file": Path(h.path).name, "start": round(h.start, 2), "end": round(h.end, 2),
                        "confidence": round(h.confidence, 4)} for h in hits]  # fmt: skip
    (out / "expected.json").write_text(json.dumps(expected, indent=1, ensure_ascii=False))
    for old in ("frames.bin", "offsets.bin", "queries.bin", "film.json"):  # files of earlier versions of the page
        (out / old).unlink(missing_ok=True)
    (out / "summary.json").write_text(json.dumps(summary()))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    n_video = sum(it["kind"] == "video" for it in items)
    print(f"{len(rows)} frames from {n_video} videos and {len(items) - n_video} photos, "
          f"{len(thumbs) // per_sheet + 1} sheets, {size:.1f} MB")  # fmt: skip
    for q, hits in expected.items():
        print(f"  {q}: " + ", ".join(f"{h['file']} {h['start']:.0f}s {h['confidence']:.2f}" for h in hits[:3]))


if __name__ == "__main__":
    main()
