"""Conservative Linux cgroup v2 admission for request-local D5 window overlap."""
from pathlib import Path, PurePosixPath
import sys

MIB = 1 << 20


def d5_parallel_budget(groups, size, dual_formats):
    width, height = size
    pixels = sorted(len(frames) * width * height for frames in groups.values())
    # Every selected window can remain in the request raster pool. Two concurrent
    # foregrounds also hold private BGR, gray, float32 color, and spatial scratch.
    raster_bytes = (6 if dual_formats else 3) * sum(pixels)
    worker_bytes = 24 * sum(pixels[-2:]) + 2 * 64 * MIB
    return raster_bytes + worker_bytes + 256 * MIB


def _nonnegative(text):
    value = int(text)
    if value < 0:
        raise ValueError("Negative cgroup memory counters are invalid")
    return value


def cgroup_memory_headroom():
    """Return the smallest usable visible finite headroom, or None if unknown."""
    if sys.platform != "linux":
        return None
    root = Path("/sys/fs/cgroup")
    try:
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        if not any(row.partition(" - ")[0].split()[3:5] == ["/", str(root)]
                   and row.partition(" - ")[2].startswith("cgroup2 ") for row in mounts):
            return None
        memberships = [line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                       if line.startswith("0::")]
        if len(memberships) != 1:
            return None
        cgroup = PurePosixPath(memberships[0])
        if not cgroup.is_absolute() or ".." in cgroup.parts:
            return None
        group = root.joinpath(*cgroup.parts[1:])
        headroom = []
        while True:
            current = _nonnegative((group / "memory.current").read_text().strip())
            for name in ("memory.max", "memory.high"):
                limit = (group / name).read_text().strip()
                if limit != "max":
                    headroom.append(max(0, _nonnegative(limit) - current))
            if group == root:
                break
            group = group.parent
        return min(headroom, default=None)
    except (OSError, ValueError):
        return None
