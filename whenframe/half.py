"""float16 embeddings to float32, a block at a time.

The frames' embeddings are stored as float16. numpy converts float16 one value at a
time, about ten times slower than ONNX Runtime's Cast, which a one-node model shipped
with the package (data/cast16.onnx) runs instead.
"""

from __future__ import annotations

import functools
import os
import sys
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np

from .encoder import ort_session

if TYPE_CHECKING:
    import onnxruntime as ort

BLOCK = 1 << 16  # rows converted at a time: 200 MB of float32 for 768 dimensions
FALLBACK_BUDGET = 2e9  # bytes, when the machine's memory cannot be read


def to_float32(x: np.ndarray) -> np.ndarray:
    """A float32 copy of a 2-D array; float16 goes through ONNX Runtime's Cast."""
    if x.dtype != np.float16 or x.ndim != 2 or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    out: np.ndarray = _cast().run(None, {"half": np.ascontiguousarray(x)})[0]
    return out


@functools.cache
def _cast() -> ort.InferenceSession:
    return ort_session(resources.files("whenframe.data").joinpath("cast16.onnx").read_bytes())


def float32_copy(x: np.ndarray) -> np.ndarray:
    """The whole array as float32, converted a block at a time into one array (no second copy)."""
    out = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), BLOCK):
        out[i : i + BLOCK] = to_float32(x[i : i + BLOCK])
    return out


def memory_budget() -> float:
    """Bytes of float32 embeddings a search may keep in memory: $WHENFRAME_MEMORY gigabytes, else a quarter
    of the machine's memory."""
    if os.environ.get("WHENFRAME_MEMORY"):
        return float(os.environ["WHENFRAME_MEMORY"]) * 1e9
    total = _physical_memory()
    return total / 4 if total else FALLBACK_BUDGET


def _physical_memory() -> int:
    """The machine's memory in bytes, 0 when it cannot be read."""
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong),
                ("available", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong),
                ("page_available", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong),
                ("virtual_available", ctypes.c_ulonglong),
                ("extended", ctypes.c_ulonglong),
            ]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0
