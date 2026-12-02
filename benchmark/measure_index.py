"""Instrument the released indexer at its existing calculation boundaries."""
import ctypes
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from inventory import write


def peak_working_set():
    if sys.platform != "win32":
        return None
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("page_faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "quota_peak_paged", "quota_paged",
                "quota_peak_nonpaged", "quota_nonpaged", "pagefile", "peak_pagefile")]
    stats = Counters()
    stats.size = ctypes.sizeof(stats)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    api = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    api.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    handle = kernel.GetCurrentProcess()
    return stats.peak_working_set if api(handle, ctypes.byref(stats), stats.size) else None


if __name__ == "__main__":
    indexer, report = map(Path, sys.argv[1:3])
    indexer = indexer.resolve()
    sys.path[:0] = [str(indexer.parent), str(indexer.parent.parent / "vendor/P2_24")]
    from if16_research import nominate
    sys.argv = [str(indexer), *sys.argv[3:]]
    with patch.object(nominate, "register", wraps=nominate.register) as align, patch.object(
            nominate, "pair_metrics", wraps=nominate.pair_metrics) as pairs:
        runpy.run_path(str(indexer), run_name="__main__")
    write(report, {"actual_registration_calls": align.call_count, "actual_adjacent_pairs": pairs.call_count,
                   "indexer_own_peak_working_set_bytes":peak_working_set(),
                   "scope": "calls in this execution; resumed windows use prior checkpoints"})
