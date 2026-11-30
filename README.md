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

```bash
pip install git+https://github.com/qthullie/whenframe   # Python 3.10+ and ffmpeg
whenframe index ~/Videos
whenframe search "the dog jumps into the pool"
whenframe search "le chien saute dans la piscine"   # French is translated on your computer
whenframe serve                                     # the same search in your browser
```

## The model

whenframe searches with a model of its own: two image encoders that see
differently (Google's SigLIP 2 and Meta's Perception Encoder), each frame
rewritten by whenframe's own models with what the frames around it show,
frames that match any text marked down, both encoders' scores added. It finds
the file, and the seconds where the moment happens.

<!-- table readme-compare -->
|  | whenframe, on a CPU | `--model large` | `--model small` | others |
|---|---|---|---|---|
| **Find the video** among 979 (DiDeMo, in the first 5) | **50.9 %** | **54.4 %** | 40.1 % | 25.4 % EventFormer (2024), trained on DiDeMo, on a GPU · 30.7 % one image per video |
| **Find the moment** among 979 videos (DiDeMo, in the first 5) | **32.0 %** | **35.0 %** | 23.8 % | 2.3 % one keyframe per shot, as home video tools index |
| **Place the moment** in a given video, never trained on it (Charades-STA, first answer) | **49.9 %** | **53.5 %** | 41.3 % | 43.7 % VTG-GPT · 50.0 % TFVTG · 56.8 % a 7B vision-language model |
<!-- /table -->

Every number, how it was measured, and the protocol written before each test:
[results](https://github.com/qthullie/whenframe/blob/main/docs/RESULTS.md) ·
[protocol](https://github.com/qthullie/whenframe/blob/main/docs/PROTOCOL.md) ·
[tutorial](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md).

## A large model, and a small one

- **Large**: `whenframe index --model large` reads each frame with Meta's
  PE core L/14 in place of PE core B/16, through whenframe's model v6
  trained on its frames. On the four test sets it finds 46.04 on the mean of
  their primary metrics, against 43.70, more on each of them (701 test
  items better, 437 worse), for about two and a half times the
  indexing time and 0.9 GB more to download. It was tested once, under
  criteria written before any of its numbers; 2.34 points more is under the
  3 asked for it to become the default
  ([results](https://github.com/qthullie/whenframe/blob/main/docs/RESULTS.md#fourteenth-round-a-large-model)).
- **Small**, for phones and slow computers: `whenframe index --model small`
  reads each frame with Meta's PE core S/16 alone, at 240 pixels, through
  whenframe's model trained on its frames and taught by the large one. On
  the four test sets it finds 37.93 on the mean, 86.8 % of the current
  model's, for 43 % of the indexing time, 94 MB to download instead of
  1.4 GB, and a search in 0.29 GB of memory instead of 1.34 GB. On DiDeMo it
  still finds the right video among its first five for 40.1 % of the
  descriptions, where the best published system, trained on DiDeMo and run
  on a GPU, does for 25.4 %. The demo site searches with it in your
  browser, a description of your own included, without a server. It was
  tested once, under criteria written before any of its numbers
  ([results](https://github.com/qthullie/whenframe/blob/main/docs/RESULTS.md#sixteenth-round-the-small-model-taught-by-the-large-one)).

## Licence

MIT licence. The weights of whenframe's own models are for research and
non-commercial use ([credits](https://github.com/qthullie/whenframe/blob/main/docs/CREDITS.md)).
