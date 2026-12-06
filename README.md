<p align="center">
  <img src="https://raw.githubusercontent.com/qthullie/whenframe/main/site/logo.svg" alt="" width="72">
</p>

<h1 align="center">whenframe</h1>

<p align="center">
  <b>Describe a moment, find it in your videos.</b><br>
  whenframe's own model runs on your computer: no GPU, nothing sent anywhere.<br>
  <a href="https://qthullie.github.io/whenframe/"><b>Try it in your browser</b></a>
</p>

<p align="center">
  <a href="https://qthullie.github.io/whenframe/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/site-dark.webp">
      <img src="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/site.webp" alt="The demo site: in someone's phone, 67 videos and 165 photos named VID_ and IMG_, 'a geyser shooting steam into the sky' finds the eruption, and the first moment plays its ten seconds; then 'a pipe band marching down the street' finds the parade, and 'fireworks over the water', typed in, is embedded in the browser and finds the fireworks" width="800">
    </picture>
  </a>
  <br>
  <sub>Real videos and photos, shared on Flickr under CC BY 2.0 (YFCC100M; <a href="https://qthullie.github.io/whenframe/credits.html">credits</a>), searched in the browser.</sub>
</p>

## Quickstart

```bash
pip install git+https://github.com/qthullie/whenframe   # Python 3.10+ and ffmpeg
whenframe index ~/Videos
whenframe search "the dog jumps into the pool"
whenframe search "le chien saute dans la piscine"   # French is translated on your computer
whenframe serve                                     # the same search in your browser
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
- **Runs on a CPU**, indexing once and searching in a fraction of a second.
  After the models are downloaded, nothing goes over the network.
- **Hears too** (optional): what is said, transcribed by Whisper
  (`--speech`), and what is heard, embedded by CLAP (`--sounds`), count in
  the search.
- **Keeps up**: `whenframe watch` or `serve --watch` index new and changed
  files in the background.
- **Fits in a home server**: links each moment to the same video in
  [Jellyfin](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-jellyfin) or [Immich](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-immich).

## Results

Measured on public benchmarks, on test videos the model never saw, with a
protocol written before each test.

<!-- table readme-compare -->
|  | whenframe, on a CPU | `--model large` | `--model small` | others |
|---|---|---|---|---|
| **Find the video** among 979 (DiDeMo, in the first 5) | **50.9 %** | **54.4 %** | 40.1 % | 25.4 % EventFormer (2024), trained on DiDeMo, on a GPU · 30.7 % one image per video |
| **Find the moment** among 979 videos (DiDeMo, in the first 5) | **32.0 %** | **35.0 %** | 23.8 % | 2.3 % one keyframe per shot, as home video tools index |
| **Place the moment** in a given video, never trained on it (Charades-STA, first answer) | **49.9 %** | **53.5 %** | 41.3 % | 43.7 % VTG-GPT · 50.0 % TFVTG · 56.8 % a 7B vision-language model |
<!-- /table -->

Every number, how it was measured, and the ideas that were tried and not
kept: [results](https://github.com/qthullie/whenframe/blob/main/docs/RESULTS.md) · [protocol](https://github.com/qthullie/whenframe/blob/main/docs/PROTOCOL.md).

## Choose a model

A library keeps the model it was built with; `--model` chooses it the first
time a folder is indexed.

| `whenframe index --model` | Image encoders | Mean of the four tests | Indexing time | Download |
|---|---|---|---|---|
| `standard` (default) | SigLIP 2 B/16 + PE core B/16 | 43.70 | 1× | 1.4 GB |
| `large` | SigLIP 2 B/16 + PE core L/14 | 46.04 | about 2.5× | 2.3 GB |
| `small`, for phones and slow computers | PE core S/16 at 240 px | 37.93 | 0.43× | 94 MB |

The four tests are DiDeMo, Charades-STA, YouCook2 and UnAV-100, each by its
primary metric. The large model finds more on each of them (sign test
p = 4.8e-15); the small one searches the demo site in your browser.

## How it works

1. Frames are read at one a second and embedded by frozen image encoders
   (Google's SigLIP 2, Meta's Perception Encoder), with OpenVINO on the CPU.
2. whenframe's **temporal model**, a small transformer, rewrites each frame's
   embedding with what the frames around it show, so that "starts to dance"
   need not be read from a single image.
3. A description is embedded by the encoders' text towers. Frames that match
   almost any description (a dim room, an empty sky) are marked down, the
   encoders' scores are combined, and moments are placed around the best
   frames.

The whole index is about 11 MB per hour of video.
[Tutorial](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md) · [related work](https://github.com/qthullie/whenframe/blob/main/docs/RESEARCH.md).

## Licence

The code is under the MIT licence. The weights of whenframe's temporal models
were trained on research datasets and are for research and non-commercial use
([credits](https://github.com/qthullie/whenframe/blob/main/docs/CREDITS.md)); `whenframe index --no-temporal` does without
them.
