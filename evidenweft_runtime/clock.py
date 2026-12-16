"""Full-source real-clock probing, SHA-256 digests, and passthrough raster decoding."""

from bisect import bisect_left
from hashlib import file_digest
from itertools import groupby
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def digest(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def frame_id(source_sha: str, source_frame: int, pts: int, time_base: str) -> str:
    """Construct canonical source-bound frame identifier."""
    return f"{source_sha}:{source_frame}:{pts}:{time_base}"


def pt_from_frame_id(fid: str) -> int:
    """Extract integer source PTS from canonical frame_id."""
    return int(fid.split(":")[2])


def probe_source(video_path: str | Path) -> tuple[dict, list[dict]]:
    """Probe video stream metadata and exact monotonic source PTS clock via ffprobe."""
    video = Path(video_path).resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Source video not found: {video}")
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_streams",
            "-show_entries",
            "frame=pts,pts_time,duration_time,pkt_duration_time:stream=width,height,time_base",
            "-of",
            "json",
            str(video),
        ]
    )
    parsed = json.loads(raw)
    streams = parsed.get("streams") or []
    frames = parsed.get("frames") or []
    if not streams or not frames:
        raise ValueError(f"No video stream or frames found in {video}")
    stream = streams[0]
    if any("pts" not in f or "pts_time" not in f for f in frames):
        raise ValueError("Source stream is missing original integer PTS or pts_time")
    clock = [
        {
            "frame": i,
            "pts": int(row["pts"]),
            "seconds": float(row["pts_time"]),
            "duration": float(row.get("duration_time") or row.get("pkt_duration_time") or 0.0),
        }
        for i, row in enumerate(frames)
    ]
    if any(b["pts"] <= a["pts"] or b["seconds"] <= a["seconds"] for a, b in zip(clock, clock[1:])):
        raise ValueError("Non-monotonic or duplicate source PTS detected")
    if clock[-1]["duration"] <= 0:
        if len(clock) > 1:
            clock[-1]["duration"] = float(np.median(np.diff([r["seconds"] for r in clock])))
        else:
            raise ValueError("Missing last-frame duration on single-frame source")
    stream_info = {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "time_base": str(stream["time_base"]),
        "sha256": digest(video),
        "start": clock[0]["seconds"],
        "end": clock[-1]["seconds"] + clock[-1]["duration"],
        "source_frame_count": len(clock),
    }
    return stream_info, clock


def _select_expressions(ordinals: list[int]):
    spans = []
    for _, group in groupby(enumerate(ordinals), lambda item: item[1] - item[0]):
        values = [value for _, value in group]
        spans.append((values[0], values[-1]))
    for start in range(0, len(spans), 48):
        chunk = spans[start : start + 48]
        expression = "+".join(
            f"eq(n\\,{a})" if a == b else f"between(n\\,{a}\\,{b})" for a, b in chunk
        )
        selected_count = sum(b - a + 1 for a, b in chunk)
        yield expression, selected_count


def raster_stream(video_path: str | Path, size: tuple[int, int], expected_count: int, *, pix_fmt: str = "bgr24", ordinals: list[int] | None = None):
    """Yield exact passthrough decoded frames matching the probed source clock count."""
    width, height = size
    length = width * height * 3
    filters = f"scale={width}:{height},format={pix_fmt}"
    if ordinals is None:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-noautorotate",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ]
        yield from _read_rasters(cmd, expected_count, width, height, length)
        return

    if len(ordinals) != expected_count or ordinals != sorted(set(ordinals)) or not ordinals or ordinals[0] < 0:
        raise ValueError("Invalid selection of source raster ordinals")
    # Collapse contiguous ordinals before bounding FFmpeg expression depth.
    for expression, selected_count in _select_expressions(ordinals):
        chunk_filters = f"select={expression},{filters}"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-noautorotate",
            "-i",
            str(video_path),
            "-map",
            "0:v:0",
            "-vf",
            chunk_filters,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            str(selected_count),
            "-f",
            "rawvideo",
            "-",
        ]
        yield from _read_rasters(cmd, selected_count, width, height, length)


def dual_raster_stream(video_path: str | Path, size: tuple[int, int], expected_count: int, *, ordinals: list[int] | None = None):
    """Single compressed video decode pass emitting bit-exact (rgb24, bgr24) frames."""
    from tempfile import NamedTemporaryFile

    width, height = size
    length = width * height * 3
    if ordinals is not None:
        if len(ordinals) != expected_count or ordinals != sorted(set(ordinals)) or not ordinals or ordinals[0] < 0:
            raise ValueError("Invalid selection of source raster ordinals")
        batches = list(_select_expressions(ordinals))
    else:
        batches = [(None, expected_count)]

    for expr, count in batches:
        prefix = f"[0:v:0]select={expr}," if expr is not None else "[0:v:0]"
        graph = f"{prefix}split=2[s1][s2];[s1]scale={width}:{height},format=rgb24[ro];[s2]scale={width}:{height},format=bgr24[bo]"
        with NamedTemporaryFile(suffix=".bgr24", delete=False) as tmp:
            bgr_path = Path(tmp.name)
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-filter_threads",
                "1",
                "-noautorotate",
                "-i",
                str(video_path),
                "-filter_complex",
                graph,
                "-map",
                "[ro]",
                "-fps_mode",
                "passthrough",
                *(["-frames:v", str(count)] if expr is not None else []),
                "-f",
                "rawvideo",
                "pipe:1",
                "-map",
                "[bo]",
                "-fps_mode",
                "passthrough",
                *(["-frames:v", str(count)] if expr is not None else []),
                "-f",
                "rawvideo",
                str(bgr_path),
            ]
            rgb_list = list(_read_rasters(cmd, count, width, height, length))
            bgr_bytes = bgr_path.read_bytes()
            if len(bgr_bytes) != count * length:
                raise ValueError(f"Dual BGR stream length mismatch: expected {count * length}, got {len(bgr_bytes)}")
            for idx, rgb_arr in enumerate(rgb_list):
                bgr_arr = np.frombuffer(bgr_bytes, dtype=np.uint8, count=length, offset=idx * length).reshape(height, width, 3).copy()
                yield rgb_arr, bgr_arr
        finally:
            bgr_path.unlink(missing_ok=True)


def _read_rasters(cmd, expected_count, width, height, length):
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        try:
            for i in range(expected_count):
                raw = reader.stdout.read(length)
                if len(raw) != length:
                    raise ValueError(f"Raster clock mismatch at index {i}")
                yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            if reader.stdout.read(1) or reader.wait():
                raise ValueError("Raster clock did not terminate cleanly")
        finally:
            if reader.poll() is None:
                reader.kill()


def time_pool(frames: list[dict], *, fps: float = 5.0) -> list[int]:
    """Select canonical periodic time anchors from exact clock frames (default 5 Hz + end)."""
    if not frames:
        return []
    t0 = frames[0].get("t", frames[0].get("seconds"))
    result: list[int] = []
    tick = t0
    for f in frames:
        t = f.get("t", f.get("seconds"))
        if t + 1e-9 >= tick:
            result.append(int(f["pts"]))
            tick = t0 + (int((t - t0 + 1e-8) * fps) + 1) / fps
    last_pts = int(frames[-1]["pts"])
    if result[-1] != last_pts:
        result.append(last_pts)
    return result


def _nearest(clock_seconds: list[float], i: int, j: int, span: float) -> int:
    wanted = clock_seconds[j] - span
    k = bisect_left(clock_seconds, wanted, i, j)
    return min({max(i, k - 1), min(k, j - 1)}, key=lambda p: (abs(clock_seconds[p] - wanted), p))


def _coarse_indices(clock_seconds: list[float], fps: float) -> list[int]:
    chosen = [0]
    t = clock_seconds[0] + 1.0 / fps
    for i, sec in enumerate(clock_seconds[1:], 1):
        if sec + 1e-9 >= t:
            chosen.append(i)
            t = clock_seconds[0] + len(chosen) / fps
            while t <= sec + 1e-9:
                t += 1.0 / fps
    if chosen[-1] != len(clock_seconds) - 1:
        chosen.append(len(clock_seconds) - 1)
    return chosen


def comparison_plan(rows: list[dict], profile: str = "scale") -> dict[str, list[tuple[int, int]]]:
    """Generate source-clock comparison index pairs for 'near' or 'scale' profiles."""
    profiles = {"near": ("near",), "scale": ("5fps", "10fps", "adjacent", "near", "long")}
    if profile not in profiles:
        raise ValueError(f"Unsupported comparison profile {profile!r}")
    clock = [float(r["seconds"]) for r in rows]
    window = [int(t // 30) for t in clock]
    plan: dict[str, list[tuple[int, int]]] = {m: [] for m in profiles[profile]}
    for mode in plan:
        if mode in ("5fps", "10fps", "adjacent"):
            picked = _coarse_indices(clock, int(mode[:-3])) if mode != "adjacent" else list(range(len(rows)))
            plan[mode] = [(i, j) for i, j in zip(picked, picked[1:]) if window[i] == window[j]]
            continue
        span = 0.20 if mode == "near" else 0.45
        earliest = 0
        for j in range(1, len(clock)):
            if window[j] != window[j - 1]:
                earliest = j
            if clock[j] - clock[earliest] < span * 0.75 - 1e-8:
                continue
            i = _nearest(clock, earliest, j, span)
            plan[mode].append((i, j))
    return plan
