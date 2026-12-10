"""What the links to Jellyfin and Immich share: the address, the key, and the folders as the other server sees them."""

from __future__ import annotations

import argparse
import logging
import os
import threading

log = logging.getLogger(__name__)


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
        folder = here.replace(os.sep, "/").rstrip("/")
        if slashed == folder or slashed.startswith(folder + "/"):
            rest = slashed[len(folder) :]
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

    def link(self, path: str) -> str | None:
        """The page of this file on the server, if the server has it."""
        raise NotImplementedError

    def their_path(self, path: str) -> str:
        return their_path(path, self.paths)

    def warn_once(self, err: Exception) -> None:
        """An unreachable server or a wrong key: the results come without links, and the user is told once."""
        if not self._warned:
            log.warning("no links to %s at %s: %s", self.name, self.url, err)
            self._warned = True
