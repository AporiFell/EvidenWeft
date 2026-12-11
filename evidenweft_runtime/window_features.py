"""Experimental cache of exact global-window foreground and adjacent motion data."""
from hashlib import sha256
import json
from time import perf_counter_ns
import zlib

from .demand import write_bytes_atomic


class WindowFeatures:
    def __init__(self, storage, window, frames, size, encoding, telemetry, *, defer_writes=False):
        # The parent cache is already bound to source, runtime and decoder identity.
        # The exact supporting clock still matters: local sample indices address this window.
        addresses = [(r["source_frame"], r["pts"], r["time_base"]) for r in frames]
        support = sha256(json.dumps(["global-rgb24-v1", size, addresses]).encode()).hexdigest()
        self.prefix = storage / "features" / f"{window}-{support}"
        self.encoding = encoding
        self.telemetry = telemetry
        self.pending = [] if defer_writes else None

    def path(self, name):
        return self.prefix.with_name(f"{self.prefix.name}-{name}.{self.encoding}")

    def __call__(self, name, compute):
        path = self.path(name)
        started = perf_counter_ns()
        try:
            return self.read(path, name, started)
        except FileNotFoundError:
            state = "miss"
        except (OSError, ValueError, zlib.error):
            state = "recovered"
        before_compute = perf_counter_ns()
        value = compute()
        after_compute = perf_counter_ns()
        body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
        raw = zlib.compress(body, 1) if self.encoding == "zlib" else body
        payload = sha256(raw).digest() + raw
        record = {"feature": name, "status": state,
                  "read_ns": before_compute - started,
                  "compute_ns": after_compute - before_compute,
                  "encode_write_ns": 0, "bytes": len(payload)}
        if self.pending is None:
            write_bytes_atomic(path, payload)
        else:
            self.pending.append((path, payload, record))
        record["encode_write_ns"] = perf_counter_ns() - after_compute
        self.telemetry.append(record)
        return value

    def publish(self):
        for path, payload, record in self.pending:
            started = perf_counter_ns()
            write_bytes_atomic(path, payload)
            record["encode_write_ns"] += perf_counter_ns() - started
        self.pending.clear()

    def read(self, path, name, started):
        data = path.read_bytes()
        checksum, raw = data[:32], data[32:]
        if sha256(raw).digest() != checksum:
            raise ValueError("Corrupt window feature entry")
        value = json.loads(zlib.decompress(raw) if self.encoding == "zlib" else raw)
        if name == "motion":
            value = {int(i): item for i, item in value.items()}
        self.telemetry.append({"feature": name, "status": "hit",
                               "read_ns": perf_counter_ns() - started, "bytes": len(data)})
        return value
