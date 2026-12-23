# Changelog

All notable changes to whenframe.

## Unreleased

### Changed

- **"A then B, then C".** A description with more than one connective (then,
  after that, afterwards, puis, ensuite) was searched as a single event. It is
  now split at the connective after a comma, when only one is, and placed by
  the order head; the page in the browser does the same. Tested once on 500
  videos of ActivityNet Captions' val_2 split never used before, whose pairs
  "A, then B" (739) often hold a "then" in A or B: moment placed at IoU ≥ 0.5,
  30.6 → 37.4 % (+6.8 points, 95 % interval by video [+4.7, +8.9]); video among
  the first five, 74.4 → 76.7 % ([+1.2, +3.6]).
- **Moments in long videos.** In a library whose videos last more than a
  minute (median), each video's scores are smoothed over 4 s before its moments
  are placed (`SearchConfig.sigma`, 8 cells of half a second; it was 0), so a
  moment no longer stops at the first second that scores low; the page in the
  browser does the same. Chosen among 32 settings on 500 videos of ActivityNet
  Captions' training split, with YouCook2's tuning third as a guard (R1 at IoU
  0.5: 30.4, unchanged). On the same test: a sentence placed in its own video
  at IoU ≥ 0.5, 12.4 → 16.5 % (+4.2 points, [+2.9, +5.5]); the right moment
  among the first five of the library, 9.4 → 12.1 % ([+1.4, +3.9]). On
  YouCook2's tuning third, the right step among the first five went from 22.6
  to 20.5 % (not significant, [−5.6, +1.4]); that measure was not part of the
  guard set in advance.

- **The whole video when nothing stands out.** In a library of long videos, a
  video whose smoothed scores peak less than 1.2 standard deviations above their
  median gets one moment, the whole video (`SearchConfig.flat`): the description
  holds over most of it, so no part of it stands out. The page in the browser
  does the same. Chosen on tuning data (ActivityNet Captions' training split;
  YouCook2's tuning third as a guard: a step in its own video 30.4 → 29.6, the
  search over the library 20.5 → 20.4), then tested once on 500 more videos of
  val_2 never used before: a sentence placed in its own video at IoU ≥ 0.5,
  15.9 → 20.1 % (+4.2 points, [+2.7, +5.7]); the right moment among the first
  five of the library, 11.0 → 14.3 % ([+2.1, +4.6]).

The README's test results were measured with 0.3.1. These changes act only in
libraries of long videos and on descriptions with more than one connective. Of
the four tests, only YouCook2's library holds long videos (290 s median;
UnAV-100's, Charades-STA's and DiDeMo's videos last 30 to 34 s and get windows).
The comma rule reads one of DiDeMo's 4,021 test descriptions differently.
OrderBench gives each pair's two clauses itself.
YouCook2's row was measured again with these changes, as a report (1,331 steps
over 252 videos, speech added). R@5 went from 22.8 to 23.7 (+0.9 points, 95 %
interval by video [−1.0, +2.9]), and without the clips from 21.3 to 23.4. The
same measurement with 0.3.1 gave the published numbers exactly (22.84 and
21.26).

## 0.3.1

### Added

- **CITATION.cff**: how to cite whenframe, which GitHub shows as "Cite this
  repository", and a BibTeX entry in the README.
- **The scores in equations**, in the README's "How it works": a frame's
  score with the query bank's offset, the clips around it, and the order
  head's tokens and window score.
- **OrderBench** in `orderbench/`: the 1,200 pairs "A, then B" of the README's
  test, as video names and rows of the datasets' own annotation files, which a
  script downloads at pinned revisions, checks and turns into phrases and
  moments; a scorer for any method's predictions; and the predictions of
  whenframe's order head, of a CLIP-style search of the whole sentence and of
  the two clauses searched apart, with the script that makes them.
- **On ghcr.io**: the image of each release, built for x86-64:
  `docker pull ghcr.io/qthullie/whenframe`. The README and the tutorial pull
  it instead of building it.
- **On Hugging Face**: the model's files and its card, with the test
  results, at [huggingface.co/qthullie/whenframe](https://huggingface.co/qthullie/whenframe).
- **Type information.** The package is checked with mypy in strict mode and
  ships a `py.typed` marker: code that uses it is type-checked against its
  annotations.
- **Questions**, in the README: what whenframe adds next to Immich or
  Jellyfin, the GPU, what leaves the computer, the languages, the files,
  "A, then B" and commercial use.

### Changed

- **The sizes and times in the README and the tutorial are 0.3.0's.** The
  index takes 3.2 to 3.8 MB per hour of video on the test sets, 5.7 MB with
  the sound track's embeddings, where they said at most 4 MB; a search takes
  9 ms over 1,000 videos and 107 ms over 20,000, and the order head 4.7 ms a
  video. OrderBench's table adds the two clauses searched apart.
- **Warnings go through `logging`.** A media server out of reach, a request
  or a watch pass that failed (with its traceback) are logged by the package;
  `whenframe` shows them on stderr as before. Code that runs the server itself
  calls `whenframe.server.make_server`, which returns the server, in place of
  `serve`.
- `Encoder.probability` reads one cosine and returns a float.
- **The author's name** in the package's metadata: Quentin Thulliez.
- **What the order head learnt from**, in the README and the credits: the
  moments that DiDeMo and TEMPO annotators described, as well as the clips
  described by Qwen3-VL-2B.
- **The licences apart**, in the README: the code, the model, OrderBench and
  the demo's media.
- **The tests**: the README says that the same test sets served in several
  rounds, and the site's OrderBench chart adds the two clauses searched apart,
  as the README's table does.
- **The tutorial's Immich section**, tested against Immich 3.4.3: index
  Immich's media folder whole, mapped to `/data`, next to any external
  library. Uploads, with or without the storage template, and an external
  library open the right video or photo in Immich.
- **Languages**, in the README: the tool reads descriptions in English and
  translates French ones, where the quickstart said "in any language".
- **The package's summary and keywords**, as PyPI shows them, and the
  page's description for search engines.

### Removed

- The `fast` extra, empty since OpenVINO became a dependency in 0.2.0:
  `pip install whenframe` installs everything the search needs.

### Fixed

- **A new install works again.** tokenizers 1.0 dropped the methods the
  encoders call (`encode`, `enable_truncation`, `enable_padding`): with it,
  `pip install whenframe` gave a whenframe that failed at the first index or
  search. tokenizers is now held below 1.0.
- **Immich's own copies are left out.** In Immich's media folder, the
  thumbnails, transcoded videos, profile pictures and database backups (the
  folders Immich marks with an `.immich` file) are no longer indexed. They
  came back as photos next to the originals, without a link to Immich.

## 0.3.0

### Changed

- **Measured on test videos.** The README shows the tests' figures in place of
  the tuning ones, measured with the sets, measures and pass criteria written
  down before any test video was searched, and a figure of how whenframe reads
  two events in order (`docs/figures/overview.webp`). On the four tests, the
  mean is 34.8 for whenframe as it ships, 33.9 without the clips around each
  frame (no test lower with them, sign test p = 0.017), 34.1 for PE core S/16
  as released and 7.7 for a CLIP-style search. On OrderBench's 1,200 pairs of
  test videos, whenframe finds the moment 56.3 % of the time and the order
  66.4 %, against 23.3 % and 48.3 % for a CLIP-style search on the same frames.
- **The page opens on the search.** whenframe's address lands on the search
  box, a suggestion's moments already found on someone's phone: about 4.4 MB
  to load, and no model until a description of your own is typed. Your own
  videos are dropped on the same page; the search box then searches them, and
  a switch goes back to someone's phone. The model's text tower and
  onnxruntime-web are loaded once for both. The figures, the model and the
  install come after the search. `yours.html` leads to the page.
- **Each frame is judged with the seconds around it.** A frame's score is now
  mixed, half and half, with the scores of the clips of 4 seconds around it, a
  clip scored as the mean of its frames, after the temporal fusion of
  "Matching in Context" (arXiv 2609.08850): a frame that matches by chance
  counts for less than one inside a matching moment. On the four tuning sets,
  the open model's mean rose from 32.46 to 33.51: DiDeMo R@5 27.75 to 28.62,
  Charades-STA R1 39.15 to 40.89, YouCook2 R@5 22.94 to 24.56, UnAV-100 P@10
  40.00 to 40.00; in all, 150 descriptions and labels gained and 103 lost
  (sign test p = 0.004). A search over 1,000 videos takes 9 ms instead of 8;
  over 20,000 (880 hours), 107 ms instead of 66, after a first search that lays
  out the library's clips (0.1 s and 2.7 s). `SearchConfig(context=0)` turns
  it off. The page in the browser does the same, on someone's phone and on your
  own videos.

### Added

- **On PyPI**: `pip install whenframe`, and `pip install "whenframe[speech]"`
  to search what is said with Whisper.
- **A picture when the link is shared.** Posted on LinkedIn, X, Slack or
  Discord, whenframe's address now shows the page as it opens, beside its
  name (`site/og.jpg`, 1200×630, in the page's Open Graph tags).
- **Your own videos, in your browser**: drop videos and photos on the
  page, describe a moment, jump to it. The browser reads the
  files and runs whenframe's model itself (onnxruntime-web, on the graphics
  card through WebGPU, else on the processor): nothing is uploaded, nothing is
  installed. It searches as the tool does: the same frames (one a second,
  squashed by the same bilinear filter, repeats skipped), the same image tower
  in 8 bits, the query bank, the moments, and the order head for "A, then B".
  On 16 of the demo's videos its frames' embeddings are within a cosine of
  0.994 of the tool's (0.971 at worst), and on the tool's embeddings it
  returns the tool's moments exactly. What it learnt is kept in the browser
  (IndexedDB) for the next visit; a folder opened with "Choose a folder" can
  be read again, so that its videos play. The results follow the files as they
  are read: the description in the box is searched again after each one.
  Descriptions are read in English.

## 0.2.0

### Changed

- **One model, free for any use, commercial included.** whenframe indexes
  with a single model: Meta's PE core S/16 (Apache 2.0), whose image tower
  whenframe trained further on the 1,980 DiDeMo videos that their authors
  shared under CC BY or CC BY-SA, with their DiDeMo and TEMPO descriptions
  (BSD 2-Clause) and PE core L/14 as teacher. Both towers' weights are in 8
  bits: about 100 MB to download (release models-5).
- SigLIP 2 and the `standard`, `economy`, `precision` and `large` modes are
  gone, and so is `--mode`. A library indexed by 0.1 is refused with a message:
  index its videos again into a new folder.
- OpenVINO is now a dependency; it runs both towers.
- `whenframe watch` keeps going after a failed pass, and reports a file given
  in place of a folder.

### Added

- **Two events in order.** A description such as "a dog jumps, then shakes
  itself" is split into its clauses, and a small head (numpy, on the CPU)
  places the moment whose start shows the first event and whose end shows the
  second; text towers read "A, then B" and "B, then A" alike. The head learnt
  the order from the same open videos and from 3-second clips described by
  Qwen3-VL-2B (Apache 2.0), with a loss that ranks the true order above the
  reversed one. On 1,153 ordered pairs of tuning videos: the moment found
  53.5 % of the time and the order right 68.3 %, in 6 ms per video, against
  22.2 % and 64.4 % for Qwen3-VL-2B on a GPU (1.8 s) and 20.8 % and 50.7 % for
  a CLIP-style search. It reads only the videos that can be returned.
- **Descriptions in French** are translated into English on the computer
  first (Opus-MT fr-en, Apache 2.0, 430 MB on first use). `--as-typed`
  searches the description as written.
- **Demo site**: 67 videos and 165 photos shared under CC BY 2.0, searched in
  the browser (onnxruntime-web); nothing is sent anywhere.
- `whenframe serve` warns when it listens on an address other than the local
  computer, and refuses requests addressed to another host name when it does
  not (protection against DNS rebinding).

### Faster

- A search over 20,000 videos (880 hours) takes 100 ms instead of 600 ms, and
  16 ms over 1,000 videos: each video's best frame is found in one pass, and
  the kind of moments is worked out once per search.

### Fixed

- `whenframe serve`, and `search`, `stats` or `compact` before the first
  `index`, created a library without whenframe's models. `serve` now builds a
  new library as `index` does; the others create none.
- Windows: compacting a library failed while its embeddings were memory-mapped;
  Jellyfin and Immich path mappings now work with Windows paths; text files
  are read and written as UTF-8.
- A video modified while it was being indexed is indexed again at the next
  pass.
- A failure to read a video's sound track other than "no audio stream" is
  reported instead of being taken for silence.

## 0.1.0

The first release.

- `whenframe index`, `search`, `serve`, `watch`, `stats`, `compact`: a library
  of videos and photos, indexed once on the CPU and searched by description,
  in the terminal or on a local page that plays each moment.
- SigLIP 2 frame embeddings, query-bank correction of the frames that match
  any description, 10-second moments around the best frames, all videos
  ranked together: the right moment among the first five 27.2 % of the time on
  the 979 DiDeMo test videos.
- Four modes: `standard`, `economy` (SigLIP 2 B/32), `precision` (both) and
  `large` (SigLIP 2 So400m, 29.5 %).
- OpenVINO when installed (`pip install 'whenframe[fast]'`): 6.5 CPU minutes per
  hour of video instead of 24.9 for the standard mode.
- `--speech`: Whisper on the CPU, what is said searched with the frames
  (YouCook2: 12.3 % to 18.8 %, 25.8 % with `--moments spans`).
- `--sounds`: CLAP, what is heard searched with the frames (UnAV-100: 42.9 % to
  53.2 % of right moments among the first ten).
- `--moments auto` (the default): in a library whose videos last more than a
  minute, moments as long as the frames match; 10-second windows otherwise.
- `serve --jellyfin`, `serve --immich`: each moment linked to its video in
  Jellyfin, or to its video or photo in Immich.
- Libraries larger than a quarter of the memory are searched from their files.
- Besides downloading the models, nothing goes over the network: ONNX
  Runtime's and OpenVINO's usage reports are turned off.
