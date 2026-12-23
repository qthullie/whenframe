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
  <a href="https://pypi.org/project/whenframe/"><img src="https://img.shields.io/pypi/v/whenframe?logo=pypi&amp;logoColor=white" alt="whenframe on PyPI"></a>
  <a href="https://huggingface.co/qthullie/whenframe"><img src="https://img.shields.io/badge/Hugging%20Face-model-ffcc4d?logo=huggingface&amp;logoColor=black" alt="The model on Hugging Face"></a>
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

On your computer, for a whole library, in English or French:

```bash
pip install whenframe                                    # Python 3.10+ and ffmpeg
whenframe index ~/Videos
whenframe search "the dog jumps into the pool"
whenframe search "a man opens the door, then sits down"   # two events, in this order
whenframe search "le chien saute dans la piscine"        # French is translated on your computer
whenframe serve                                          # the same search in your browser
```

Or in a container, serving the search page and keeping the index up to date
(the image is built for x86-64; on ARM, see [the tutorial](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#in-a-container)):

```bash
docker pull ghcr.io/qthullie/whenframe
docker run -d -p 8765:8765 -v /srv/videos:/videos:ro -v whenframe:/data \
    ghcr.io/qthullie/whenframe
```

## What it does

- **Finds the moment, not just the file**: each result is a video and the
  seconds where the description happens, ranked across the whole library.
  Photos are searched alongside.
- **Understands order**: "someone cooks, then they eat" is read as two events,
  the first before the second. Other video search tools embed the sentence as
  one vector, and that vector is almost the same for "B, then A".
- **Runs on a CPU, fast**: a 100 MB download. A search takes 9 ms over 1,000
  videos and 107 ms over 20,000 videos (880 hours) on a desktop CPU. Nothing
  leaves your computer.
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

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/overview-dark.webp">
    <img src="https://raw.githubusercontent.com/qthullie/whenframe/main/docs/figures/overview.webp" alt="Left, whenframe's real output on a sunset time-lapse: six of its frames; under them, what the order head sees in each second, 'the sun sets' high until about 14 s and 'the sky turns pink' rising from 12 s to its height at 24 s; whenframe places 'the sun sets, then the sky turns pink' from 5 to 25 s and scores the reverse order 0.2 against 5.3, while a CLIP-style search returns the same 0 to 28 s for both sentences, whose cosine is 0.99. Right, on test videos: OrderBench's 1,200 pairs, moment found 56.3 % against 23.3 % for a CLIP-style search and order right 66.4 % against 48.3 %, where chance is 50 %; finding a moment, the mean of four tests, 34.8 against 7.7. Below, the video's frames go through the image tower and the description's two clauses through the text tower; the order head reads both and places the moment that starts on the first clause and ends on the second, in 4.7 ms a video on a CPU" width="800">
  </picture>
  <br>
  <sub>The example is whenframe's real output on <a href="https://www.flickr.com/videos/40518938@N00/5417090801/">Sunset In Santa Clarita - A Time-lapse</a>, by JefferyTurner, shared on Flickr under CC BY 2.0.</sub>
</p>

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

The index takes 3.2 to 3.8 MB per hour of video on the test sets, 5.7 MB
when the sound track is embedded too.
[Tutorial](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md).

### The scores

A frame $`f`$ scores against a description $`q`$ by their cosine, less its
offset: how well the frame matches any description, measured once when it is
indexed against a bank $`B`$ of 4,096 descriptions ($`\beta = 20`$,
$`\lambda = 0.5`$).

```math
s(q,f) = \cos(q,f) - \lambda\,\mathrm{off}(f),
\qquad
\mathrm{off}(f) = \frac{1}{\beta}\,\log \frac{1}{|B|} \sum_{b \in B} e^{\beta \cos(b,f)}
```

Each frame is then judged with the clips of 4 s around it, each clip scored
the same way on the mean of its frames; $`\bar c(f)`$ is the mean of their
scores, weighted by a triangle that peaks at each clip's middle
($`\alpha = 0.5`$).

```math
\mathrm{score}(q,f) = (1-\alpha)\,s(q,f) + \alpha\,\bar c(f)
```

For "A, then B", each clause is embedded alone; $`Q`$ holds the two unit
embeddings and $`\bar q`$ their mean. The order head turns the frame
$`f_t`$ of each second into a token ($`d = 512`$):

```math
x_t = W_1 f_t + W_2\,(f_t \odot \bar q)\,\sqrt{d} + W_3\,(10\,Q f_t) + \mathrm{pos}(t)
```

A transformer reads the tokens and gives each second a start, an end and a
phase for each clause. A window $`[s, e)`$ scores

```math
\mathrm{start}_s + \mathrm{end}_{e-1}
+ \max_{r}\ \frac{1}{2}\Big(\overline{\mathrm{phase}_A}\,[s,\, m_r) + \overline{\mathrm{phase}_B}\,[m_r,\, e)\Big)
+ \mathrm{prior}(e - s),
\qquad m_r = s + r\,(e - s)
```

where the bars are means over the seconds and $`r`$, where A gives way to B,
takes 8 values from 0.15 to 0.85. The best window is the moment. The order
read is the one whose best window scores higher: "A, then B" or "B, then A".

## On test videos

Measured on a separate computer, with the sets, the measures and the pass
criteria written down before any test video was searched. Nothing was tuned
after. The same test sets served in several rounds, so earlier results did
steer which ideas were tried next.

### Finding a moment

| Test, with its measure | **whenframe** | without the clips | PE core S/16 as released | CLIP-style search |
|---|---|---|---|---|
| DiDeMo: 3,902 descriptions over 979 videos, R@5 | **22.7** | 22.4 | 20.2 | 1.7 |
| Charades-STA: 3,720 sentences, each in its video, R@1 | **41.6** | 41.1 | 41.2 | 21.1 |
| YouCook2: 1,331 steps over 252 videos, speech added, R@5 | **22.8** | 21.3 | 22.5 | 0.8 |
| UnAV-100: 262 videos, frames and sound, P@10 | **52.1** | 51.0 | 52.4 | 7.1 |
| Mean | **34.8** | 33.9 | 34.1 | 7.7 |

R@k: the right moment is among the first k found, overlapping it by at least
half (IoU ≥ 0.5). P@10: share of the first ten moments found that fall inside
an event of the label.

Since 0.3.1, moments in long videos are placed differently (see the
[CHANGELOG](CHANGELOG.md)). Of these four tests, only YouCook2's library holds
long videos, so only its row changes. It was measured again, as a report, with
nothing chosen on it: whenframe 23.7 (+0.9 points, 95 % interval by video
[−1.0, +2.9]), and 23.4 without the clips. PE core S/16 as released was not
measured again, because whenframe does not ship it.

whenframe is the tool as it ships: its model, each frame judged with the 4 s
clips around it. The clips add 0.9 point on average and lower no test (sign test
p = 0.017). Without them, whenframe's model and Meta's PE core S/16 as released,
under the same search, are level (p = 0.14): the further training, on openly
licensed videos only, gains on DiDeMo (p = 0.0002), and the other three
differences are not significant. The CLIP-style search, on the frames of PE core
S/16 as released, is what tools that index frames with CLIP do: the whole
description's cosine to each frame, and each video's best window of 4 s or more.
A search takes 22 to 69 ms (median) on four cores of a server CPU.

### Two events, in order

OrderBench pairs two described moments that follow each other in the same video,
"A, then B": 400 pairs from the test videos of each of Charades-STA, DiDeMo and
YouCook2, drawn by a fixed rule. It checks two things: is the moment from A's
start to B's end found first (IoU ≥ 0.5), and does the true order score above
the reversed one ("B, then A") on the same video, where chance is 50 %.

| | Moment found | Order right |
|---|---|---|
| **whenframe** | **56.3 %** | **66.4 %** |
| the two clauses searched apart, CLIP-style, on the same frames | 49.7 % | 56.7 % |
| CLIP-style search of the whole sentence, on the same frames | 23.3 % | 48.3 % |
| Qwen3-VL-2B, asked for the seconds and for the order (tuning videos) | 22.2 % | 64.4 % |

whenframe finds the moment where the CLIP-style search misses it on 486 pairs,
and the other way round on 90; it gets the order right where the CLIP-style
search gets it wrong on 420 pairs, and the other way round on 202. Searching
the two clauses apart, each for its best window, is a stronger baseline:
whenframe still finds more moments (255 pairs against 176, sign test
p = 0.0002) and more orders (261 against 144, p = 6e-9). Its order head takes
4.7 ms a video (median) on the CPU. Qwen3-VL-2B took 1.8 s a video on a GPU;
the test computer has none, so its figures are from the tuning videos.

OrderBench is public:
[orderbench/](https://github.com/qthullie/whenframe/tree/main/orderbench)
rebuilds its 1,200 pairs from the datasets' own annotation files and scores
any method's predictions.

## The model

whenframe's model is free to use, commercial use included, because everything
it learnt from is:

- the image tower starts from Meta's PE core S/16 (Apache 2.0). It was trained
  further on the 1,980 DiDeMo videos that their authors published on Flickr
  under CC BY or CC BY-SA, with their DiDeMo and TEMPO descriptions (BSD
  2-Clause). Its teacher was PE core L/14 (Apache 2.0);
- the order head learnt from the same videos: from the moments that DiDeMo
  and TEMPO annotators described, and from their clips described three seconds
  at a time by Qwen3-VL-2B (Apache 2.0), which give thousands more ordered
  pairs with no human label. A loss makes the true order outscore the reversed
  one.

The videos are not redistributed. Their authors are credited in
[the release](https://github.com/qthullie/whenframe/releases/tag/models-5), and
the licences of every component are listed in
[credits](https://github.com/qthullie/whenframe/blob/main/docs/CREDITS.md).
The model's files and its card are also on
[Hugging Face](https://huggingface.co/qthullie/whenframe).

## Questions

**Does it replace Immich or Jellyfin?** No, it runs next to them. A search
returns the seconds where the description happens inside each video, ranked
across the library, and reads "A, then B" as two events in that order. Each
moment links to the same video in
[Jellyfin](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-jellyfin) or
[Immich](https://github.com/qthullie/whenframe/blob/main/docs/TUTORIAL.md#next-to-immich).

**Does it need a GPU?** No. The tool runs the model on the CPU, with OpenVINO:
indexing took about 5.4 minutes of CPU time per hour of video, decoding
included, on the test computer, and a search takes 9 ms over 1,000 videos on a
desktop CPU. The web page uses the graphics card when the browser has WebGPU,
and the processor otherwise.

**Does anything leave my computer?** No video, description or index is sent
anywhere. The tool downloads its model the first time (100 MB), and the
translator, Whisper or CLAP the first time they are needed. Linked to Jellyfin
or Immich, it asks your own server for each video's address. The web page reads
the videos you drop on it in your browser.

**Which languages?** English. A description in French is translated on your
computer first; descriptions in other languages are searched as written.

**Which files?** Videos in MP4, M4V, MOV, MKV, WebM, AVI, 3GP, MTS, M2TS, MPEG
and WMV files, and photos in JPEG, PNG, WebP, HEIC, AVIF, TIFF and BMP files
(HEIC and AVIF where ffmpeg can read them).

**How does it read "A, then B"?** A description with "then" (or "and then",
"after that", "afterwards", "puis", "ensuite") is split into its two clauses.
With more than one of them, it is split at the one after a comma, if only one
is ("he talks then plays, then he bows").
The order head, a transformer of 2 million parameters, reads each video's
frames with both and places the moment that starts with the first and ends with
the second. On OrderBench's 1,200 pairs, it finds the moment 56.3 % of the
time and gets the order right 66.4 % of the time, where chance is 50 %, in
4.7 ms a video on a CPU.

**Can I use it in a commercial product?** Yes. The code is under MIT, and the
model under Apache 2.0, trained only on openly licensed videos and models (see
[Licence](https://github.com/qthullie/whenframe#licence)).

## Citing

[CITATION.cff](https://github.com/qthullie/whenframe/blob/main/CITATION.cff)
gives whenframe's citation (GitHub shows it as "Cite this repository"). In
BibTeX:

```bibtex
@software{whenframe,
  author  = {Thulliez, Quentin},
  title   = {whenframe: describe a moment, find it in your videos},
  url     = {https://github.com/qthullie/whenframe},
  version = {0.3.1},
  year    = {2026}
}
```

## Licence

- The code is under the MIT licence
  ([LICENSE](https://github.com/qthullie/whenframe/blob/main/LICENSE)).
- The model's files are under Apache 2.0, with the notices in
  [their release](https://github.com/qthullie/whenframe/releases/tag/models-5).
- OrderBench's own files (the list of pairs, the scripts and the predictions)
  are under the MIT licence. The annotations it reads stay under their
  datasets' terms; Charades is for non-commercial research.
- The demo's videos and photos stay under CC BY 2.0, credited to their authors
  on [the site](https://qthullie.github.io/whenframe/credits.html).

A library indexed by whenframe before 0.2 used other models: index its videos
again into a new library.
