"""Paths shared by the links to Jellyfin and Immich: the same file is often seen under another folder there."""

from __future__ import annotations


def path_pairs(specs: list[str] | None) -> list[tuple[str, str]]:
    """["/srv/videos=/media", ...] -> [("/srv/videos", "/media"), ...]"""
    pairs = []
    for spec in specs or []:
        here, sep, there = spec.partition("=")
        if not sep or not here or not there:
            raise ValueError(f"expected HERE=THERE, got {spec!r}")
        pairs.append((here, there))
    return pairs


def their_path(path: str, pairs: list[tuple[str, str]]) -> str:
    """Where the other server sees a file whenframe indexed."""
    for here, there in pairs:
        if path == here or path.startswith(here + "/"):
            return there + path[len(here) :]
    return path
