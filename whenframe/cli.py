"""whenframe index | watch | search | serve | stats | compact"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import os
import sys
import threading
import time
from pathlib import Path

from . import __version__, temporal
from .encoder import BACKENDS, DEFAULT_LIBRARY, LIBRARIES
from .library import Library, Settings
from .links import path_pair
from .search import HEARD, SearchConfig, Searcher, worth_showing
from .video import find_media, is_photo
from .watch import EVERY, SETTLE, Watcher

FIXED = {"fps": "--fps", "dedup": "--dedup", "photos": "--no-photos"}  # chosen when a library is first built


def default_library() -> Path:
    return Path(os.environ.get("WHENFRAME_LIBRARY") or Path.home() / ".local" / "share" / "whenframe" / "library")


def clock(t: float) -> str:
    t = int(round(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def open_library(args) -> Library:
    """The library, created with the indexing options the first time; an existing one keeps its own."""
    overrides = {k: v for k, v in (("fps", args.fps), ("dedup", args.dedup)) if v is not None}
    if args.no_photos:
        overrides["photos"] = False
    config = Path(args.library) / "config.json"
    if config.exists():
        stored = {**vars(Settings()), **json.loads(config.read_text(encoding="utf-8"))}
        if args.model and LIBRARIES[args.model] != stored["model"]:
            raise SystemExit(f"{args.library} was indexed with {stored['model']}: --model {args.model} needs a "
                             "library of its own (whenframe --library FOLDER ...)")  # fmt: skip
        changed = [FIXED[k] for k, v in overrides.items() if stored[k] != v]
        if changed:
            raise SystemExit(f"{args.library} was indexed with other settings: {' and '.join(changed)} need a library "
                             "of its own (whenframe --library FOLDER ...)")  # fmt: skip
        overrides = {}
    else:
        model = LIBRARIES[args.model or "standard"]
        if model != DEFAULT_LIBRARY:
            overrides["model"] = model
        names = "" if args.no_temporal else temporal.for_library(model)  # each encoder's temporal model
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
    todo = []
    for p in paths:
        with contextlib.suppress(OSError):  # gone since the folder was listed
            if lib.needs_work(p.resolve()):
                todo.append(p)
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
            what = "photo" if is_photo(path) else f"{clock(video.duration)}  {video.count} frames"
            print(f"  {path.name}  {what}")

    lib.add_many(todo, report)
    print(f"done in {time.time() - t0:.0f} s" + (f", {failed} failed" if failed else ""))
    return 1 if failed and failed == len(todo) else 0


def existing_library(args) -> Library | None:
    """The library, for the commands that only read it; None, and a message, when there is none yet."""
    if not (Path(args.library) / "config.json").exists():
        print(f"no library in {args.library} yet: run `whenframe index <folder>` first", file=sys.stderr)
        return None
    return Library(args.library)


def cmd_search(args) -> int:
    lib = existing_library(args)
    if lib is None:
        return 1
    searcher = Searcher(lib, search_config(args))
    query = " ".join(args.query)
    found = searcher.search(query, k=args.k)
    if not found:
        print("no video indexed yet: run `whenframe index <folder>` first")
        return 1
    english = searcher.searched_as(query)
    if english != query:
        print(f"searched as: “{english}”")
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


def search_config(args) -> SearchConfig:
    return SearchConfig(moments=args.moments, translate=not args.as_typed)


def cmd_watch(args) -> int:
    watcher = Watcher(open_library(args), args.folders, settle=args.settle, report=print_event)
    if args.once:
        watcher.sync()
        return 0
    print(f"watching {', '.join(map(str, watcher.roots))} every {args.every:g} s (Ctrl-C to stop)", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        watcher.run(args.every)
    return 0


def api_key(flag: str, env: str, where: str) -> str | None:
    key = os.environ.get(env)
    if not key:
        print(f"--{flag} needs an API key in ${env} ({where})", file=sys.stderr)
    return key


def is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def cmd_serve(args) -> int:
    from .server import serve

    links = []
    if args.jellyfin:
        from .jellyfin import Jellyfin

        key = api_key("jellyfin", "JELLYFIN_API_KEY", "Jellyfin: Dashboard, API Keys")
        if not key:
            return 2
        links.append(Jellyfin(args.jellyfin, key, args.jellyfin_path))
    if args.immich:
        from .immich import Immich

        key = api_key("immich", "IMMICH_API_KEY", "Immich: Account Settings, API Keys")
        if not key:
            return 2
        links.append(Immich(args.immich, key, args.immich_path))
    if not is_loopback(args.host):
        print(f"whenframe: anyone who can reach {args.host}:{args.port} can search the library and play its videos",
              file=sys.stderr)  # fmt: skip
    lib = open_library(args)  # a new library is built as `whenframe index` builds one
    if args.watch:
        watcher = Watcher(lib, args.watch, settle=args.settle, report=print_event)
        threading.Thread(target=watcher.run, args=(args.every,), daemon=True).start()
    serve(lib, args.host, args.port, search_config(args), links=links)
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
                       help="standard (default), large (finds more, indexes slower) or small (finds less, indexes "
                            "faster); fixed for a library")  # fmt: skip
        p.add_argument("--fps", type=float, default=None, help="frames looked at per second (default 1)")
        p.add_argument("--dedup", type=float, default=None, help="skip frames that barely changed (default 4, 0 = off)")
        p.add_argument("--backend", choices=BACKENDS, default=None,
                       help="runtime of the image encoders: OpenVINO (default) or ONNX Runtime; also "
                            "$WHENFRAME_BACKEND")  # fmt: skip
        p.add_argument("--no-photos", action="store_true", help="index videos only, not the photos next to them "
                       "(fixed for a library)")  # fmt: skip
        p.add_argument("--no-temporal", action="store_true",
                       help="index the frames as the image encoders see them, without whenframe's temporal models "
                            "(fixed for a library)")  # fmt: skip
        p.add_argument("--speech", choices=["base", "small"], default=None,
                       help="also transcribe what is said, with this Whisper model (pip install whenframe[speech]); "
                            "kept for the library from then on")  # fmt: skip
        p.add_argument("--sounds", action="store_true",
                       help="also embed the sound tracks with CLAP, to find laughter, applause, a dog barking, "
                            "music; kept for the library from then on")  # fmt: skip

    def moment_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--moments", choices=["auto", "windows", "spans"], default="auto",
                       help="windows: 10 seconds around the best frames; spans: as long as the frames match; auto "
                            "(default): spans when most videos last over a minute")  # fmt: skip
        p.add_argument("--as-typed", action="store_true", help="search a French description without translating it")

    def watching_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--every", type=float, default=EVERY, help=f"seconds between two passes (default {EVERY:g})")
        p.add_argument(
            "--settle",
            type=float,
            default=SETTLE,
            help=f"leave files modified in the last N seconds for the next pass (default {SETTLE:g})",
        )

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
    p.add_argument("--jellyfin-path", action="append", type=path_pair, metavar="HERE=THERE",
                   help="a folder as whenframe sees it, and as Jellyfin does (repeatable)")  # fmt: skip
    p.add_argument("--immich", metavar="URL", help="link each moment to its video or photo in this Immich server "
                   "(API key in $IMMICH_API_KEY)")  # fmt: skip
    p.add_argument("--immich-path", action="append", type=path_pair, metavar="HERE=THERE",
                   help="a folder as whenframe sees it, and as Immich does (repeatable)")  # fmt: skip
    p.set_defaults(fn=cmd_serve)
    sub.add_parser("stats", help="what the library contains").set_defaults(fn=cmd_stats)
    sub.add_parser("compact", help="reclaim space left by re-indexed or removed videos").set_defaults(fn=cmd_compact)
    args = ap.parse_args(argv)
    for server in ("jellyfin", "immich"):
        if getattr(args, f"{server}_path", None) and not getattr(args, server):
            ap.error(f"--{server}-path needs --{server}")
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
