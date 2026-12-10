"""Links from whenframe's results to the same videos in a Jellyfin server.

`whenframe serve --jellyfin URL`, with an API key (Jellyfin: Dashboard, API Keys)
in $JELLYFIN_API_KEY, adds an "Open in Jellyfin" link to each moment whose video
Jellyfin also has. Jellyfin often sees the files under another path, inside its
container: `--jellyfin-path /srv/videos=/media` says that /srv/videos/a.mp4 here
is /media/a.mp4 there.

The list of Jellyfin's videos is fetched at the first search and again every ten
minutes, or a minute after a search finds a video Jellyfin did not list yet.
Written and tested against Jellyfin 10.11.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any

from .links import MediaServer

KINDS = "Movie,Episode,Video,MusicVideo"
PAGE = 1000  # items asked for at a time
UNLISTED = 60.0  # seconds before a video Jellyfin did not list sends for the list again


class Jellyfin(MediaServer):
    name = "Jellyfin"

    def __init__(self, url: str, key: str, paths: list[tuple[str, str]] | None = None, refresh: float = 600.0):
        super().__init__(url, key, paths)
        self.refresh = refresh
        self._ids: dict[str, str] = {}
        self._server = ""
        self._loaded = float("-inf")

    def _get(self, endpoint: str, **params: str | int) -> dict[str, Any]:
        query = urllib.parse.urlencode(params)
        req = urllib.request.Request(
            f"{self.url}{endpoint}?{query}", headers={"Authorization": f'MediaBrowser Token="{self.key}"'}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            answer: dict[str, Any] = json.load(r)  # as Jellyfin sends it
        return answer

    def _load(self) -> None:
        ids, server, start = {}, "", 0
        while True:
            page = self._get(
                "/Items",
                Recursive="true",
                IncludeItemTypes=KINDS,
                Fields="Path",
                EnableImages="false",
                EnableUserData="false",
                StartIndex=start,
                Limit=PAGE,
            )
            items = page.get("Items", [])
            for item in items:
                if item.get("Path"):
                    ids[item["Path"]] = item["Id"]
                    server = item.get("ServerId", server)
            start += len(items)
            if not items or start >= page.get("TotalRecordCount", 0):
                break
        self._ids, self._server, self._loaded = ids, server, time.monotonic()

    def link(self, path: str) -> str | None:
        """The page of this video in Jellyfin's web client, if Jellyfin has it."""
        theirs = self.their_path(path)
        with self._lock:
            age = time.monotonic() - self._loaded
            if age > self.refresh or (theirs not in self._ids and age > UNLISTED):
                try:
                    self._load()
                except (OSError, ValueError) as e:
                    self._loaded = time.monotonic()
                    self.warn_once(e)
            item = self._ids.get(theirs)
        if not item:
            return None
        return f"{self.url}/web/#/details?id={item}" + (f"&serverId={self._server}" if self._server else "")
