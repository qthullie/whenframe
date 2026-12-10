<p align="center">
  <img src="https://raw.githubusercontent.com/qthullie/whenframe/main/site/logo.svg" alt="" width="72">
</p>

<h1 align="center">whenframe</h1>

<p align="center">
  <b>Describe a moment, find it in your videos.</b><br>
  One small model, free for any use, commercial included. It runs on your CPU and understands "A, then B".<br>
  <a href="https://qthullie.github.io/whenframe/"><b>Try it in your browser</b></a>: describe a moment, or drop your own videos. Nothing uploaded, nothing to install.
</p>

<p align="center">
  <a href="https://qthullie.github.io/whenframe/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/site-dark.webp">
      <img src="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/site.webp" alt="whenframe's page in a browser: it opens on the search, 'a dog running in a field' already found in someone's phone; 'a cat playing with a toy', typed in, finds the cat, and its moment plays; sixteen videos dropped on the page are read in the browser, and the same words find the cat in them; 'fireworks explode, then smoke fills the sky' finds the two moments in order in them, and the moment plays" width="800">
    </picture>
  </a>
  <br>
  <sub>Real videos and photos, shared on Flickr under CC BY 2.0 (YFCC100M; <a href="https://qthullie.github.io/whenframe/credits.html">credits</a>), searched in the browser; the reading of the dropped videos is shown 8 times faster.</sub>
</p>

## Quickstart

Nothing to install: open [the page](https://qthullie.github.io/whenframe/) and drop your videos on it. Your
browser reads them and runs the model itself, on your graphics card when it has WebGPU; nothing is sent anywhere,
and what it learnt stays in the browser for your next visit. Descriptions in English.

On your computer, for a whole library, in any language:

```bash
pip install git+https://github.com/qthullie/whenframe   # Python 3.10+ and ffmpeg
whenframe index ~/Videos
whenframe search "the dog jumps into the pool"
whenframe search "a man opens the door, then sits down"   # two events, in this order
whenframe search "le chien saute dans la piscine"        # French is translated on your computer
whenframe serve                                          # the same search in your browser
```

Or in a container, serving the search page and keeping the index up to date:

```bash
docker build -t whenframe https://github.com/qthullie/whenframe.git
docker run -d -p 8765:8765 -v /srv/videos:/videos:ro -v whenframe:/data whenframe
```

## What it does

- **Finds the moment, not just the file**: each result is a video and the
  seconds where the description happens, ranked across the whole library.
  Photos are searched alongside.
- **Understands order**: "someone cooks, then they eat" is read as two events,
  the first before the second. Other video search tools embed the sentence as
  one vector, and that vector is almost the same for "B, then A".
- **Runs on a CPU, fast**: a 100 MB download. A search takes 16 ms over 1,000
  videos and 100 ms over 20,000 videos (880 hours). Nothing leaves your
  computer.
- **Or in a web page**: the same model, the same search and the same order head
  run in the browser (onnxruntime-web): drop videos, describe a moment, jump to it.
- **Free to use**: the code is under MIT. The model is under Apache 2.0, and it
  was trained only on openly licensed videos and models.
- **Hears too** (optional): what is said, transcribed by Whisper
  (`--speech`), and what is heard, embedded by CLAP (`--sounds`), count in
  the search.
- **Keeps up**: `whenframe watch` or `serve --watch` index new and changed
  files in the background.
- **Fits in a home server**: links each moment to the same video in
  [Jellyfin](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-jellyfin) or [Immich](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-immich).

## Two events, in order

OrderBench has 1,153 descriptions "A, then B" of two moments that follow each
other in the same video, from the tuning videos of Charades-STA, DiDeMo and
YouCook2. It checks two things: is the moment from A's start to B's end found
first (overlap of at least half), and does the true order score above the
reversed one ("B, then A") on the same video, where chance is 50 %.

| | Moment found | Order right | Time per video |
|---|---|---|---|
| **whenframe** | **53.5 %** | **68.3 %** | **6 ms, CPU** |
| Qwen3-VL-2B, asked for the seconds and for the order | 22.2 % | 64.4 % | 1.8 s, GPU |
| CLIP-style search (the sentence's cosine to each frame) | 20.8 % | 50.7 % | 0.5 ms, CPU |

These are tuning videos. The measure on test videos, with a protocol written
beforehand, is under way.

## How it works

1. Frames are read at one a second and embedded by the model's image tower
   (PE core S/16, 8-bit, OpenVINO on the CPU). A frame that barely changed is
   skipped.
2. A description is embedded by its text tower. Frames that match almost any
   description (a dim room, an empty sky) are marked down, each frame is
   judged with the few seconds around it, and moments are placed around each
   video's best frames.
3. A description of two events in order is split into its clauses. The
   **order head**, a small transformer run with numpy, reads the frames with
   both clauses and places the moment whose start shows the first and whose
   end shows the second.

The index takes at most 4 MB per hour of video.
[Tutorial](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md).

## The model

whenframe's model is free to use, commercial use included, because everything
it learnt from is:

- the image tower starts from Meta's PE core S/16 (Apache 2.0). It was trained
  further on the 1,980 DiDeMo videos that their authors published on Flickr
  under CC BY or CC BY-SA, with their DiDeMo and TEMPO descriptions (BSD
  2-Clause). Its teacher was PE core L/14 (Apache 2.0);
- the order head learnt from the same videos. Qwen3-VL-2B (Apache 2.0)
  described their clips three seconds at a time, which gives thousands of
  ordered pairs with no human label. A loss makes the true order outscore the
  reversed one.

The videos are not redistributed. Their authors are credited in
[the release](https://github.com/qthullie/whenframe/releases/tag/models-5), and
the licences of every component are listed in
[credits](https://github.com/qthullie/whenframe/blob/main/docs/CREDITS.md).

## Licence

The code is under the MIT licence. The model's files are under Apache 2.0, with
the notices in their release.

A library indexed by whenframe before 0.2 used other models: index its videos
again into a new library.
