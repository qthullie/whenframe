# Changelog

All notable changes to whenframe. Every number was measured with the protocol of
[docs/PROTOCOL.md](docs/PROTOCOL.md), fixed before each test; the full results,
including the ideas that were tried and not kept, are in
[docs/RESULTS.md](docs/RESULTS.md).

## Unreleased

### Added

- **Open model, free for any use.** `whenframe index --model open`: PE core
  S/16's image tower trained only on DiDeMo's videos under CC BY or CC BY-SA
  (1,980 videos, credited in the release models-5) and toward PE core L/14
  (Apache 2.0), so the model can be used commercially. Measured on the tuning
  videos only so far; the protocol's stage 1 is to come.
- **Two events in order.** A description such as "a dog jumps, then shakes
  itself" is split into its clauses, and a small head (numpy, on the
  processor) places the moment whose first part shows the first event and its
  second part the second; text towers read "A, then B" and "B, then A" alike.
  The head learnt the order from DiDeMo's open videos and from 3-second clips
  described by Qwen3-VL-2B (Apache 2.0), with a loss that ranks the true order
  above the reversed one. On 1,153 ordered pairs of the tuning videos: the
  moment found 49.7 % of the time and the order kept 66.2 %, in 5.5 ms, against
  22.2 % and 64.4 % for Qwen3-VL-2B on a GPU (1.8 s) and 20.8 % and 50.7 % for
  a CLIP-style search.
- **One standard model.** A new library is indexed with SigLIP 2 B/16 and
  Meta's PE core B/16, each frame decoded once, each encoder's frames through
  whenframe's temporal model trained on them, both searched together. Mean of
  the four test metrics 43.70, against 40.63 for SigLIP 2 So400m at twice the
  indexing cost.
- **Temporal model.** A small transformer (about 1.4 million weights) rewrites
  each frame's embedding with what the frames around it show. `--no-temporal`
  leaves it out.
- `whenframe index --model large`: PE core L/14 in place of PE core B/16. Mean
  46.04 against 43.70 (sign test p = 4.8e-15), for 1.68 times the indexing
  cost; it downloads 2.3 GB of models instead of 1.4 GB.
- `whenframe index --model small`: PE core S/16 alone at 240 pixels, both
  towers in 8 bits, its temporal model taught by the large one. 86.8 % of the
  standard model's mean for 43 % of its indexing cost; 101 MB of files and
  0.29 GB of memory for a search of the demo library.
- **Descriptions in French** are translated into English on the computer
  first (Opus-MT fr-en, Apache 2.0, 430 MB on first use). `--as-typed`
  searches the description as written.
- **Text towers in 8 bits** (NNCF, per-channel scales): 1.4 GB of models
  instead of 2.6 GB, and a third of the memory for a search, for the same
  results (mean 43.70 against 43.72).
- **Demo site**: 67 videos and 165 photos shared under CC BY 2.0, searched in
  the browser with the small model (onnxruntime-web); nothing is sent
  anywhere.
- `whenframe serve` warns when it listens on an address other than the local
  computer, and refuses requests addressed to another host name when it does
  not (protection against DNS rebinding).

### Changed

- The `standard`, `economy`, `precision` and `large` modes, and `--mode`, are
  gone. Libraries built in them are still searched and updated as they were
  built; a library keeps the model it was built with, and asking it for
  another one stops with a message.
- OpenVINO is now a dependency (it runs PE core's image towers).
- How much what is said and what is heard weigh in a search is chosen per
  model on the tuning sets and stored with the model.
- `whenframe watch` keeps going after a failed pass, and reports a file given
  in place of a folder.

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

The first release. Every number below was measured with the protocol of
[docs/PROTOCOL.md](https://github.com/qthullie/whenframe/blob/main/docs/PROTOCOL.md), fixed before each test run; all of them,
and the criteria that were not met, are in [docs/RESULTS.md](https://github.com/qthullie/whenframe/blob/main/docs/RESULTS.md).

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
