"""The Creative Commons licence of each DiDeMo video, from YFCC100M's metadata (results/didemo_licences.json).

DiDeMo's videos come from YFCC100M, each under the licence its author chose on Flickr; some of them allow
commercial use (CC BY, CC BY-SA), others not (the NC licences). whenframe's open models are trained only on the
first (scripts/temporal.py train --licences by,by-sa).

YFCC100M's metadata is one SQLite file of 65 GB on the dataset's public copy (multimedia-commons on AWS), keyed by
the Flickr id that DiDeMo's video names carry; it is read in place, a few 64 KiB blocks for each id, nothing kept.

    pip install apsw
    python scripts/licences.py      # the videos of results/cache/didemo_all_openvino.npz and didemo_train.npz
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import threading
import urllib.request
from collections import Counter
from pathlib import Path

import apsw
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results" / "didemo_licences.json"
URL = "https://multimedia-commons.s3-us-west-2.amazonaws.com/tools/etc/yfcc100m_dataset.sql"
SIZE = 65_644_027_904
BLOCK = 1 << 16


def flickr_id(name: str) -> int:
    """DiDeMo names a video after its author and Flickr id: 100233434@N08_9622921646_c39ac10ea3."""
    return int(name.split("_")[1])


def licence(url: str) -> str:
    """http://creativecommons.org/licenses/by-nc-sa/2.0/ -> by-nc-sa."""
    return url.rstrip("/").split("/")[-2]


class RemoteFile:
    """The metadata file as SQLite reads it, block by block over HTTP, each block fetched once."""

    blocks: dict[int, bytes] = {}
    lock = threading.Lock()

    def block(self, i: int) -> bytes:
        with self.lock:
            if i in self.blocks:
                return self.blocks[i]
        req = urllib.request.Request(URL, headers={"Range": f"bytes={i * BLOCK}-{(i + 1) * BLOCK - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed host)
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
        with self.lock:
            self.blocks[i] = data
        return data

    def xRead(self, amount: int, offset: int) -> bytes:  # noqa: N802 (apsw's names)
        out = b""
        while len(out) < amount:
            i, skip = divmod(offset + len(out), BLOCK)
            out += self.block(i)[skip : skip + amount - len(out)]
        return out

    def xFileSize(self) -> int:  # noqa: N802
        return SIZE

    def xSectorSize(self) -> int:  # noqa: N802
        return 4096

    def xDeviceCharacteristics(self) -> int:  # noqa: N802
        return 0

    def xCheckReservedLock(self) -> bool:  # noqa: N802
        return False

    def xFileControl(self, op, ptr) -> bool:  # noqa: N802
        return False

    def xLock(self, level) -> None:  # noqa: N802
        pass

    def xUnlock(self, level) -> None:  # noqa: N802
        pass

    def xClose(self) -> None:  # noqa: N802
        pass


class RemoteVFS(apsw.VFS):
    def __init__(self) -> None:
        super().__init__("yfcc100m", "")

    def xOpen(self, name, flags) -> RemoteFile:  # noqa: N802
        return RemoteFile()


def lookup(ids: list[int]) -> dict[int, dict]:
    vfs = RemoteVFS()  # noqa: F841 (registered while it lives)
    local = threading.local()

    def chunk(part: list[int]) -> list[tuple]:
        if not hasattr(local, "db"):
            local.db = apsw.Connection("file:yfcc100m?immutable=1", vfs="yfcc100m",
                                       flags=apsw.SQLITE_OPEN_READONLY | apsw.SQLITE_OPEN_URI)  # fmt: skip
        marks = ",".join("?" * len(part))
        return list(local.db.execute(f"SELECT photoid, uid, licenseurl FROM yfcc100m_dataset "  # noqa: S608
                                     f"WHERE photoid IN ({marks})", part))  # fmt: skip

    found = {}
    with cf.ThreadPoolExecutor(16) as pool:
        for rows in pool.map(chunk, [ids[i : i + 50] for i in range(0, len(ids), 50)]):
            found |= {photo: {"author": uid, "licence": licence(url)} for photo, uid, url in rows}
    return found


def main() -> None:
    names = [n for f in ("didemo_all_openvino.npz", "didemo_train.npz") for n in np.load(CACHE / f)["names"].tolist()]
    ids = sorted({flickr_id(n) for n in names})
    found = lookup(ids)
    missing = [i for i in ids if i not in found]
    assert not missing, f"not in YFCC100M's metadata: {missing[:5]}"
    OUT.write_text(json.dumps({str(k): found[k] for k in ids}, indent=0))
    counts = Counter(v["licence"] for v in found.values())
    tally = ", ".join(f"{n} {k}" for k, n in counts.most_common())
    print(f"wrote {OUT.relative_to(ROOT)}: {len(ids)} videos, {tally}")


if __name__ == "__main__":
    main()
