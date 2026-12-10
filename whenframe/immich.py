"""Links from whenframe's results to the same videos and photos in an Immich server.

`whenframe serve --immich URL`, with an API key (Immich: Account Settings, API
Keys, with the asset.read permission) in $IMMICH_API_KEY, adds an "Open in
Immich" link to each moment whose file Immich also has, in an external library
or its own uploads. Immich often sees the files under another path, inside its
container: `--immich-path /srv/videos=/mnt/media` says that /srv/videos/a.mp4
here is /mnt/media/a.mp4 there.

Each file is looked up once, by its path (POST /api/search/metadata with
originalPath, which Immich matches as a part of the path, so the answer is
checked for the exact one); a file Immich did not have is asked about again
after ten minutes. When Immich cannot be reached, it is not asked again for ten
minutes either, so that a search does not wait on it for every result.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any

from .links import MediaServer

MATCHES = 50  # assets asked for per path: Immich matches a part of the path


class Immich(MediaServer):
    name = "Immich"

    def __init__(self, url: str, key: str, paths: list[tuple[str, str]] | None = None, retry: float = 600.0):
        super().__init__(url, key, paths)
        self.retry = retry
        self._ids: dict[str, tuple[str | None, float]] = {}  # their path -> (asset id or None, when asked)
        self._down_since = float("-inf")

    def _post(self, endpoint: str, body: dict[str, object]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}{endpoint}",
            data=json.dumps(body).encode(),
            method="POST",
            headers={"x-api-key": self.key, "Content-Type": "application/json", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            answer: dict[str, Any] = json.load(r)  # as Immich sends it
        return answer

    def _find(self, theirs: str) -> str | None:
        page = self._post("/api/search/metadata", {"originalPath": theirs, "size": MATCHES, "withDeleted": False})
        items = (page.get("assets") or {}).get("items") or []
        return next((a["id"] for a in items if a.get("originalPath") == theirs), None)

    def link(self, path: str) -> str | None:
        """The page of this video or photo in Immich's web client, if Immich has it."""
        theirs = self.their_path(path)
        with self._lock:
            now = time.monotonic()
            found, when = self._ids.get(theirs, (None, float("-inf")))
            if found is None and now - when > self.retry and now - self._down_since > self.retry:
                try:
                    found = self._find(theirs)
                except (OSError, ValueError, KeyError) as e:
                    self._down_since = now
                    self.warn_once(e)
                self._ids[theirs] = (found, now)
        return f"{self.url}/photos/{found}" if found else None
