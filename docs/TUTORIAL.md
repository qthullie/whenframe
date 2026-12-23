# Tutorial

## Install

whenframe needs Python 3.10 or later and ffmpeg.

```bash
# ffmpeg: apt install ffmpeg, brew install ffmpeg, or https://ffmpeg.org/download.html
pip install whenframe
```

One extra is worth adding, to search what is said:

```bash
pip install "whenframe[speech]"  # Whisper
```

The first run downloads the model, about 100 MB: its image tower (25 MB) and
text tower (65 MB), both with their weights in 8 bits, its order head (8 MB)
and its tokenizer. They go into `~/.cache/whenframe` (or `$WHENFRAME_CACHE`),
and each file is checked against its SHA-256. The first description written in
French downloads the translator (430 MB), checked the same way, and `--speech`
downloads Whisper (145 MB for base, 480 MB for small). Nothing else goes over
the network. whenframe turns off ONNX Runtime's usage telemetry
(`ORT_DISABLE_TELEMETRY=1`) and keeps OpenVINO's from loading (`import
openvino` otherwise reports to Google Analytics).

## Index a folder

```bash
whenframe index ~/Videos
```

Every video under the folder is read at one frame per second, and frames that
barely differ from the previous one are skipped. Each frame kept is embedded by
the model's image tower, with OpenVINO on the CPU. Run the same command again
later: only new or modified videos are indexed.

Photos in the folder (JPEG, PNG, WebP, TIFF, BMP, and HEIC or AVIF where ffmpeg
can read them) are indexed too, turned upright as their EXIF says, each as a
single frame. A search ranks them with the moments of the videos and shows them
as photos. `--no-photos`, the first time a library is indexed, keeps it to
videos.

The index lives in `~/.local/share/whenframe/library` (or `$WHENFRAME_LIBRARY`,
or `whenframe --library DIR ...`). It takes 3.2 to 3.8 MB per hour of video on
the test sets, 5.7 MB with `--sounds`. A search copies it into memory as
float32, twice that size, when it fits in a quarter of the computer's memory
(`WHENFRAME_MEMORY=2`, in gigabytes, sets another limit). A larger library is
read from its files a block at a time, which the system caches as it can.

```bash
whenframe stats      # what is indexed
whenframe compact    # reclaim space after videos were re-indexed or removed
```

A library indexed by whenframe before 0.2 used other models, and whenframe
refuses to open it: index its videos again into a new folder.

### What is said

```bash
whenframe index ~/Videos --speech base      # or small: slower, better transcripts
```

With `--speech`, every video is also transcribed by Whisper on the CPU, and a
search looks for its words in what is said as well as in the frames: "when she
says happy birthday" finds the moment even if nothing in the picture shows it.
The words that matched are shown with the moment, and they count up to 5
seconds around a frame. The library keeps the setting: later runs transcribe
new videos, and running it on a library indexed without it transcribes the
videos it already has. Whisper base takes about 8 minutes of CPU time per hour
of video; the time depends on how much is said.

### What is heard

```bash
whenframe index ~/Videos --sounds
```

With `--sounds`, the sound track of every video is cut into 5-second windows
that overlap by half, and each is embedded by CLAP (LAION, Apache 2.0; a 0.8 GB
download at the first run). A search then adds what is heard around each frame
to what is seen: "a dog barking", "people laughing", "a fire truck siren". Like
`--speech`, the library keeps the setting. A moment whose sound matches is
shown with "heard: the sound matches", even when no frame does. It takes about
5 CPU minutes per hour of video. It can move wrong moments up when CLAP does not
recognise the description in the sound.

### Long moments

```bash
whenframe search --moments spans "add the onions to the pan"     # or windows; auto by default
whenframe serve --moments spans
```

A moment lasts 10 seconds around the frames that match best (windows), or as
long as the frames keep matching (spans). When a description holds over most
of a long video, so that no part of it stands out, the moment is the whole
video. By default (`--moments auto`), a library whose median video lasts more
than a minute gets spans, and one of shorter clips gets windows.

## Keep the library up to date

```bash
whenframe watch ~/Videos                 # a pass every 5 minutes (--every SECONDS)
whenframe watch ~/Videos --once          # one pass, for cron or a systemd timer
whenframe serve --watch ~/Videos         # the search page, with the same passes in the background
```

`watch` and `serve` take the indexing options of `index` (`--speech`,
`--sounds`...): the first of them to open a library builds it with them.

Each pass indexes new and modified videos and forgets the ones that were
deleted. A file modified in the last minute (`--settle`) waits for the next
pass, so a video still being copied is not indexed half-written. If every video
indexed under a folder has disappeared at once, the folder is taken for an
unmounted disk or share and nothing is forgotten. A video that fails to decode
is tried again only once its file changes.

## Search

```bash
whenframe search "a dog jumps into the pool"
```

```
 83%     1:12 - 1:22      /home/me/Videos/2024/summer/IMG_4120.MOV
 71%     0:03 - 0:13      /home/me/Videos/2023/garden.mp4
 ...
```

Each line is a moment: how sure the model is that its best frame matches the
description, where the moment starts and ends, and the file.

### Two events, in order

```bash
whenframe search "a man opens the door, then sits down"
```

A description with "then" (or "and then", "after that", "afterwards", "puis",
"ensuite") is split into its two clauses. The library is first searched with
the whole description, as any other. Then, for each video that can be returned,
the order head reads the frames with both clauses and places the moment whose
start shows the first and whose end shows the second. A text tower reads "A,
then B" and "B, then A" alike (their cosine is about 0.99); the order head
tells them apart.

The head is a small transformer (two layers, width 256) run with numpy. It
reads at most 96 seconds around the frames that match the clauses best and
takes 4.7 ms per video (median, on four cores of a server CPU); only the
videos that can be returned are read.

### In French

A description written in French is translated into English on your computer
first, then searched: the model's text tower and CLAP read English.

```bash
whenframe search "le chien saute dans la piscine"
```

```
searched as: “the dog jumps in the pool”
 81%     1:12 - 1:22      /home/me/Videos/2024/summer/IMG_4120.MOV
 ...
```

The translator (Opus-MT fr-en, from the University of Helsinki, 430 MB) is
downloaded the first time a description needs it and translates one in about a
tenth of a second. A description counts as French when it has more French marks
than English ones: words such as le, une, dans, avec, homme or plage, accented
letters, l' and d'. `--as-typed` searches it as written, and descriptions in
other languages are searched as written.

## In the browser

```bash
whenframe serve            # then open http://127.0.0.1:8765
```

The model stays loaded, so each search answers in a fraction of a second. The
page shows the best frame of each moment; a click plays the video from the start
of the moment and stops at its end. It listens on this computer only (`--host`
changes that) and loads nothing from the internet. Browsers play mp4 and webm;
for other formats the page gives the file's folder, to open it in a video
player.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/demo-2-dark.webp">
    <img src="figures/demo-2.webp" alt="whenframe serve on three Blender films: 'a girl hugging a baby dragon' finds three moments of Sintel first" width="800">
  </picture>
</p>

## Next to Jellyfin

If the videos are also in a Jellyfin server, `serve` can link each moment to the
video's page there:

```bash
export JELLYFIN_API_KEY=...       # Jellyfin: Dashboard, API Keys
whenframe serve --host 0.0.0.0 --watch /srv/videos \
    --jellyfin http://192.168.1.10:8096 --jellyfin-path /srv/videos=/media
```

`--jellyfin` is the address you open Jellyfin with in your browser; whenframe
must reach it too. When Jellyfin runs in a container, it usually sees the
videos under another path: `--jellyfin-path HERE=THERE` says that a file
whenframe sees in HERE is in THERE for Jellyfin. The player of the search page
then shows "Open in Jellyfin". Jellyfin's web client has no address for a time
inside a video, so the link opens the video's page; whenframe's own player
plays the moment. Tested against Jellyfin 10.11.3, run in Docker with its
library on the same folder.

## Next to Immich

If the videos and photos are also in an Immich server, `serve` can link each
moment to its page there. Immich keeps what is uploaded to it in its media
folder (`UPLOAD_LOCATION` in its `.env`, mounted at `/data` in its
`docker-compose.yml`), and reads an external library from the folders mounted
into its container:

```bash
export IMMICH_API_KEY=...         # Immich: Account Settings, API Keys (asset.read)
whenframe serve --host 0.0.0.0 --watch /srv/immich/library /srv/photos \
    --immich http://192.168.1.10:2283 \
    --immich-path /srv/immich/library=/data --immich-path /srv/photos=/mnt/media
```

Here `/srv/immich/library` is `UPLOAD_LOCATION`, and `/srv/photos` is mounted
at `/mnt/media` for an external library. `--immich-path HERE=THERE` works as
for Jellyfin: it gives the path under which Immich sees each file, which is
how whenframe finds the file in Immich. Watch the media folder whole: whenframe
leaves out the thumbnails, transcoded videos and backups that Immich keeps
there, and follows the files that Immich's storage template moves from
`upload/` to `library/`. The player of the search page then shows "Open in
Immich", which opens the video or photo in Immich's viewer, in a browser
signed in to Immich. Tested with Immich 3.4.3: uploads, with and without the
storage template, and an external library, with file names that repeat
across folders or hold accents, spaces and `%`.

## In a container

```bash
docker pull ghcr.io/qthullie/whenframe
docker run -d --name whenframe -p 8765:8765 \
    -v /srv/videos:/videos:ro -v whenframe:/data ghcr.io/qthullie/whenframe
```

The container serves the search page on port 8765 and keeps the index of
`/videos` up to date (`serve --host 0.0.0.0 --watch /videos`); the index and the
downloaded model live in the `/data` volume. A command given after the image's
name replaces that one, for instance to embed what is heard, the first time:

```bash
docker run -d --name whenframe -p 8765:8765 -v /srv/videos:/videos:ro -v whenframe:/data \
    ghcr.io/qthullie/whenframe serve --host 0.0.0.0 --watch /videos --sounds
```

Each release publishes the image, tagged with its version (`:0.3.1`) and
`latest`: `docker pull` fetches a newer one, and the container is then created
again. The image is built for x86-64. On another processor (a Raspberry Pi,
say), build it from the repository and give `whenframe` as the image's name:

```bash
docker build -t whenframe https://github.com/qthullie/whenframe.git
```

CI builds the image and starts the tool in it; indexing inside the container,
and the image built on ARM, were not tested.

## From Python

```python
from whenframe import Library, Searcher

lib = Library("my-library")
lib.add("holiday.mp4")
for hit in Searcher(lib).search("sunset over the sea", k=5):
    print(hit.path, hit.start, hit.end, hit.confidence)
```

Each `whenframe search` loads the text tower first, which takes a few seconds;
from Python, keep one `Searcher` and the following searches take milliseconds:
9 ms over 1,000 videos and 107 ms over 20,000 (880 hours) on an Intel Core
i5-14600KF, once the first search has laid out the library's clips (0.1 s and
2.7 s).

`SearchConfig` holds the few settings of the search: fixed windows or spans
grown around peaks, the window length, how many moments per video, the weight
of the query-bank correction (0 turns it off), the weight of the clips around
each frame (`context`, 0 turns it off), and whether a description in French is
translated first (`translate=False` searches it as written). The defaults are
the ones chosen on the tuning sets.

## How it works

A description taken for French is first translated into English on the
computer ([Opus-MT](https://github.com/Helsinki-NLP/Opus-MT) fr-en, greedily).

1. ffmpeg reads one frame per second; frames that barely differ from the last
   one kept are skipped.
2. The model's image tower embeds the frames and its text tower the
   description (OpenVINO, CPU). Both start from Meta's
   [PE core S/16](https://arxiv.org/abs/2504.13181); the image tower was
   trained further on openly licensed DiDeMo videos.
3. Frames that match almost any description are marked down with a bank of
   4,096 unrelated descriptions: query-bank normalisation
   ([Bogolin et al., CVPR 2022](https://arxiv.org/abs/2112.12777)), applied to
   video frames. Each frame's correction is computed when it is indexed.
4. Each frame's score is mixed, half and half, with the scores of the clips of
   4 seconds around it, a clip scored as the mean of its frames: a frame that
   matches by chance among frames that do not counts for less than one inside
   a matching moment. This follows the temporal fusion of
   [Matching in Context](https://arxiv.org/abs/2609.08850), without its
   rescaling video by video.
5. With `--speech`, the words of the description said around a frame add to
   its score (Whisper and a full-text index); with `--sounds`, so does what is
   heard around it ([CLAP](https://arxiv.org/abs/2211.06687), standardised and
   added with weight 1.5).
6. In each of the best videos, up to three moments are placed around the best
   frames, and all moments are ranked together.
7. For "A, then B", the order head places the moment in each video that can be
   returned, from the frames and both clauses.
