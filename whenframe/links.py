"""What the links to Jellyfin and Immich share: the address, the key, and the folders as the other server sees them."""

from __future__ import annotations

import argparse
import os
import sys
import threading


def path_pair(spec: str) -> tuple[str, str]:
    """`--jellyfin-path /srv/videos=/media` -> ("/srv/videos", "/media")."""
    here, sep, there = spec.partition("=")
    if not sep or not here or not there:
        raise argparse.ArgumentTypeError(f"expected HERE=THERE, got {spec!r}")
    return here, there


def their_path(path: str, pairs: list[tuple[str, str]]) -> str:
    """Where the other server sees a file whenframe indexed. Folders are compared with forward slashes, so that
    a Windows path here maps to the Linux path a container sees."""
    slashed = path.replace(os.sep, "/")
    for here, there in pairs:
        here = here.replace(os.sep, "/").rstrip("/")
        if slashed == here or slashed.startswith(here + "/"):
            rest = slashed[len(here) :]
            return there.rstrip("/\\") + (rest.replace("/", "\\") if "\\" in there else rest)
    return path


class MediaServer:
    """A server whose pages the search results link to."""

    name = ""

    def __init__(self, url: str, key: str, paths: list[tuple[str, str]] | None = None):
        self.url = url.rstrip("/")
        self.key = key
        self.paths = list(paths or [])
        self._lock = threading.Lock()
        self._warned = False

    def their_path(self, path: str) -> str:
        return their_path(path, self.paths)

    def warn_once(self, err: Exception) -> None:
        """An unreachable server or a wrong key: the results come without links, and the user is told once."""
        if not self._warned:
            print(f"whenframe: no links to {self.name} at {self.url}: {err}", file=sys.stderr, flush=True)
            self._warned = True
