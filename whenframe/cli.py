"""whenframe index | watch | search | serve | stats | compact"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__, temporal
from .encoder import BACKENDS, DEFAULT_LIBRARY, LIBRARIES
from .library import Library, Settings
from .search import HEARD, SearchConfig, Searcher, worth_showing
from .video import find_media


def default_library() -> Path:
    return Path(os.environ.get("WHENFRAME_LIBRARY") or Path.home() / ".local" / "share" / "whenframe" / "library")


def clock(t: float) -> str:
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def open_library(args) -> Library:
    """The library, created with the indexing options the first time."""
    overrides = {k: v for k, v in (("fps", args.fps), ("dedup", args.dedup)) if v is not None}
    if args.no_photos:
        overrides["photos"] = False
    config = Path(args.library) / "config.json"
    if config.exists():  # a library already built keeps the models it was built with
        built = json.loads(config.read_text()).get("model", DEFAULT_LIBRARY)
        if args.model and LIBRARIES[args.model] != built:
            raise SystemExit(f"{args.library} was indexed with {built}: --model {args.model} needs a library of its "
                             "own (--library FOLDER)")  # fmt: skip
    else:
        model = LIBRARIES[args.model or "standard"]
        if model != DEFAULT_LIBRARY:
            overrides["model"] = model
        if not args.no_temporal:
            # a new library's frames go through whenframe's models: v3 for SigLIP 2 B/16's, and v4 for PE core B/16's
            # (docs/RESULTS.md, eleventh round) or v6 for PE core L/14's (the large model, fourteenth round)
            names = temporal.for_library(model)
            if names:
                overrides["temporal"] = names
    lib = Library(args.library, Settings(**overrides) if overrides else None, backend=args.backend)
    if args.speech:
        lib.enable_speech(args.speech)
    if args.sounds:
        lib.enable_sounds()
    return lib


def cmd_index(args) -> int:
    lib = open_library(args)
    paths = find_media(args.paths, photos=lib.settings.photos)
    todo = [p for p in paths if lib.needs_indexing(p.resolve()) or lib.needs_transcript(p.resolve())
            or lib.needs_sounds(p.resolve())]  # fmt: skip
    print(f"{len(paths)} videos and photos found, {len(todo)} to index")
    if todo:
        encs = [lib.encoder_for(m) for m in lib.settings.models]
        names = " and ".join(f"{e.name} on {e.backend} ({e.images.precision})" for e in encs)
        then = " and ".join(lib.settings.temporal_models.values())
        print(f"image encoder{'s' if len(encs) > 1 else ''}: {names}" + (f", then whenframe's {then}" if then else ""))
    t0 = time.time()
    failed = 0

    def report(path, video, err):
        nonlocal failed
        if err:
            failed += 1
            print(f"  skipped {path}: {err}", file=sys.stderr)
        elif video:
            what = "photo" if video.duration == 0 else f"{clock(video.duration)}  {video.count} frames"
            print(f"  {path.name}  {what}")

    lib.add_many(todo, report)
    print(f"done in {time.time() - t0:.0f} s" + (f", {failed} failed" if failed else ""))
    return 1 if failed and failed == len(todo) else 0


def existing_library(args) -> Library | None:
    """The library, for the commands that read it; None and a message when none was built there yet: those commands
    do not create one, `whenframe index`, `watch` and `serve` do, with the indexing options."""
    if not (Path(args.library) / "config.json").exists():
        print(f"no library in {args.library} yet: run `whenframe index <folder>` first", file=sys.stderr)
        return None
    return Library(args.library)


def cmd_search(args) -> int:
    lib = existing_library(args)
    if lib is None:
        return 1
    searcher = Searcher(lib, SearchConfig(moments=args.moments, translate=not args.as_typed))
    query = " ".join(args.query)
    found = searcher.search(query, k=args.k)
    if not found:
        print("no video indexed yet: run `whenframe index <folder>` first")
        return 1
    if searcher.searched_as(query) != query:
        print(f"searched as: “{searcher.searched_as(query)}”")
    hits = found if args.all else [h for h in found if worth_showing(h)]
    for h in hits:
        when = f"{'photo':>17}" if h.photo else f"{clock(h.start):>7} - {clock(h.end):<7}"
        print(f"{h.confidence:5.0%}  {when}  {h.path}")
        if h.said:
            print(f"{'':16}said: “{h.said}”")
        if h.heard >= HEARD:
            print(f"{'':16}heard: the sound matches")
    if not hits:
        print("nothing in the library matches this well")
    if len(hits) < len(found):  # 0 % sure, and nothing said or heard there matches
        print(f"({len(found) - len(hits)} more at 0 % left out; --all shows them)")
    return 0


def cmd_stats(args) -> int:
    lib = existing_library(args)
    if lib is None:
        return 1
    s = lib.stats()
    size = s["index_bytes"] / 1e6
    print(f"{s['videos']} videos ({s['hours']:.1f} h) and {s['photos']} photos, {s['embeddings']} frames indexed, "
          f"{size:.1f} MB on disk")  # fmt: skip
    print(f"settings: {s['settings']}")
    return 0


def print_event(event: str, path: Path, detail: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {event:<11} {path}" + (f"  ({detail})" if detail else ""), flush=True)


def cmd_watch(args) -> int:
    from .watch import Watcher

    watcher = Watcher(open_library(args), args.folders, settle=args.settle, report=print_event)
    if args.once:
        watcher.sync()
        return 0
    print(f"watching {', '.join(map(str, watcher.roots))} every {args.every:g} s (Ctrl-C to stop)", flush=True)
    try:
        watcher.run(args.every)
    except KeyboardInterrupt:
        pass
    return 0


def cmd_serve(args) -> int:
    from .server import serve

    links = []
    if args.jellyfin:
        from .jellyfin import Jellyfin, path_pairs

        key = os.environ.get("JELLYFIN_API_KEY")
        if not key:
            print("--jellyfin needs an API key in $JELLYFIN_API_KEY (Jellyfin: Dashboard, API Keys)", file=sys.stderr)
            return 2
        links.append(Jellyfin(args.jellyfin, key, path_pairs(args.jellyfin_path)))
    if args.immich:
        from .immich import Immich
        from .jellyfin import path_pairs

        key = os.environ.get("IMMICH_API_KEY")
        if not key:
            print("--immich needs an API key in $IMMICH_API_KEY (Immich: Account Settings, API Keys)", file=sys.stderr)
            return 2
        links.append(Immich(args.immich, key, path_pairs(args.immich_path)))
    # a library served for the first time is built as `whenframe index` builds one, its frames through whenframe's
    # models (the container's command, `serve --watch /videos`, builds its library this way)
    lib = open_library(args)
    if args.watch:
        import threading

        from .watch import Watcher

        watcher = Watcher(lib, args.watch, settle=args.settle, report=print_event)
        threading.Thread(target=watcher.run, args=(args.every,), daemon=True).start()
    serve(lib, args.host, args.port, SearchConfig(moments=args.moments, translate=not args.as_typed), links=links)
    return 0


def cmd_compact(args) -> int:
    lib = existing_library(args)
    if lib is None:
        return 1
    lib.compact()
    return cmd_stats(args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="whenframe", description="Find the moment you are looking for in your videos.")
    ap.add_argument("--version", action="version", version=f"whenframe {__version__}")
    ap.add_argument("--library", type=Path, default=default_library(), help="where the index lives")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def indexing_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", choices=list(LIBRARIES), default=None,
                       help="the model a new library is indexed and searched with: standard (SigLIP 2 B/16 and PE "
                            "core B/16, through whenframe's v3 and v4; the default), large (SigLIP 2 B/16 and PE "
                            "core L/14, through v3 and v6: 46.04 against 43.70 on the mean of the four tests, for "
                            "about 2.5 times the indexing time, 1.7 with --speech and --sounds, and 0.9 GB more to "
                            "download; docs/RESULTS.md, fourteenth round) or small (PE core S/16 read at 240 pixels, "
                            "through whenframe's model taught by the large one: 37.93 against 43.70, for 43 %% of the "
                            "indexing time, 94 MB to download in place of 1.4 GB, and a search in a quarter of the "
                            "memory; sixteenth round); fixed for a library")  # fmt: skip
        p.add_argument("--fps", type=float, default=None, help="frames looked at per second (default 1)")
        p.add_argument("--dedup", type=float, default=None, help="skip frames that barely changed (default 4, 0 = off)")
        p.add_argument("--backend", choices=BACKENDS, default=None,
                       help="runtime of SigLIP 2's image encoder: OpenVINO (auto, the default) or ONNX Runtime; "
                            "PE core's runs with OpenVINO; also $WHENFRAME_BACKEND")  # fmt: skip
        p.add_argument("--no-photos", action="store_true", help="index videos only, not the photos next to them "
                       "(fixed for a library)")  # fmt: skip
        no_temporal = (
            "keep the frame embeddings as the image encoders give them, without whenframe's models (v3 and v4, or v3 "
            "and v6 with --model large: by default a new library goes through them; their weights are for research "
            "and non-commercial use; docs/CREDITS.md); fixed for a library"
        )
        p.add_argument("--no-temporal", action="store_true", help=no_temporal)
        p.add_argument("--speech", choices=["base", "small"], default=None,
                       help="also transcribe what is said, with this Whisper model (pip install whenframe[speech]); "
                            "kept for the library from then on")  # fmt: skip
        p.add_argument("--sounds", action="store_true",
                       help="also embed the sound tracks with CLAP, to find laughter, applause, a dog barking, "
                            "music; kept for the library from then on")  # fmt: skip

    def moment_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--moments", choices=["auto", "windows", "spans"], default="auto",
                       help="windows: 10 seconds around the best frames, best on short clips; spans: as long as "
                            "the frames match, better on long videos; auto (default): spans when the videos last "
                            "more than a minute (median), windows otherwise")  # fmt: skip
        p.add_argument("--as-typed", action="store_true",
                       help="search a description written in French as it is, without translating it into English "
                            "first")  # fmt: skip

    def watching_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--every", type=float, default=300.0, help="seconds between two passes (default 300)")
        p.add_argument("--settle", type=float, default=60.0,
                       help="leave files modified in the last N seconds for the next pass (default 60)")  # fmt: skip

    p = sub.add_parser("index", help="index the videos in folders or files (only new or changed ones)")
    p.add_argument("paths", nargs="+")
    indexing_options(p)
    p.set_defaults(fn=cmd_index)
    p = sub.add_parser("watch", help="keep the library in step with folders: index new videos, forget removed ones")
    p.add_argument("folders", nargs="+")
    indexing_options(p)
    watching_options(p)
    p.add_argument("--once", action="store_true", help="one pass, then exit (for cron or a systemd timer)")
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser("search", help="find moments matching a description")
    p.add_argument("query", nargs="+")
    p.add_argument("-k", type=int, default=10, help="number of moments to show")
    p.add_argument("--all", action="store_true", help="also show the moments the model is 0 %% sure of")
    moment_options(p)
    p.set_defaults(fn=cmd_search)
    p = sub.add_parser("serve", help="a search page in the browser, with the model kept loaded")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this computer only)")
    p.add_argument("--port", type=int, default=8765)
    moment_options(p)
    p.add_argument("--watch", nargs="+", metavar="FOLDER", help="also keep the library in step with these folders")
    watching_options(p)
    indexing_options(p)  # for a library served for the first time, and what --watch indexes
    p.add_argument("--jellyfin", metavar="URL", help="link each moment to its video in this Jellyfin server "
                   "(API key in $JELLYFIN_API_KEY)")  # fmt: skip
    p.add_argument("--jellyfin-path", action="append", metavar="HERE=THERE",
                   help="a folder as whenframe sees it, and as Jellyfin does (repeatable)")  # fmt: skip
    p.add_argument("--immich", metavar="URL", help="link each moment to its video or photo in this Immich server "
                   "(API key in $IMMICH_API_KEY)")  # fmt: skip
    p.add_argument("--immich-path", action="append", metavar="HERE=THERE",
                   help="a folder as whenframe sees it, and as Immich does (repeatable)")  # fmt: skip
    p.set_defaults(fn=cmd_serve)
    sub.add_parser("stats", help="what the library contains").set_defaults(fn=cmd_stats)
    sub.add_parser("compact", help="reclaim space left by re-indexed or removed videos").set_defaults(fn=cmd_compact)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
