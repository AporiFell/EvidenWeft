"""Offline arithmetic replay over supplied synthetic records; not a locator."""
from bisect import bisect_left
from collections import defaultdict, deque
from fractions import Fraction
from struct import Struct
import sys
from time import perf_counter_ns as clock

HEAD, ROW, QUERY, RESULT = (Struct("<" + str(n) + "q") for n in (2, 16, 15, 7))
CAP = 2048 * 1024
MAX_PTS = (1 << 62) - 1
MAX = (1 << 31) - 1


def check(valid):
    if not valid:
        raise ValueError("outside pilot domain")


def box(b):
    x, y, w, h = b
    check(0 <= x and 0 <= y and w > 0 and h > 0 and x+w <= 65536 and y+h <= 65536)


def pts(n, d):
    check(-MAX_PTS <= n <= MAX_PTS and 1 <= d <= MAX)
    return Fraction(n, d)


def encode(rows, queries):
    return HEAD.pack(len(rows), len(queries)) + b"".join(
        ROW.pack(*r) for r in rows) + b"".join(QUERY.pack(*q) for q in queries)


def parse(data):
    n, k = HEAD.unpack_from(data)
    check(0 <= n <= 8192 and 1 <= k <= 32)
    end = HEAD.size + ROW.size*n
    check(len(data) == end + QUERY.size*k)
    mv = memoryview(data)
    return list(ROW.iter_unpack(mv[HEAD.size:end])), list(QUERY.iter_unpack(mv[end:]))


def geometry(a, b):
    x, y, w, h = a
    u, v, s, t = b
    common = max(0, min(x+w, u+s)-max(x, u))*max(0, min(y+h, v+t)-max(y, v))
    return common, w*h + s*t - common


def solve(rows, queries):
    # Original immutable request is the address dictionary. Only exact duplicate
    # records share one computation, using the first ordinal.
    check(len(rows) <= 8192 and 1 <= len(queries) <= 32)
    seen, index = set(), []
    for i, r in enumerate(rows):
        check(len(r) == 16 and all(0 <= v <= MAX for v in (*r[:3], *r[9:12])))
        check(all(-3 <= v <= 1000 for v in r[12:]))
        box(r[5:9])
        stamp = pts(*r[3:5])
        if r not in seen:
            index.append((r[:3], stamp, r[5:10], i))
            seen.add(r)
    index.sort()
    out = []
    for j, q in enumerate(queries):
        check(len(q) == 15 and all(0 <= v <= MAX for v in q[:3]))
        a, b = pts(*q[3:5]), pts(*q[5:7])
        box(q[7:11])
        check(a < b and all(1 <= v <= 3 for v in q[11:14]) and 0 <= q[14] <= 8192)
        lo = bisect_left(index, (q[:3], a))
        hi = bisect_left(index, (q[:3], b))
        lanes = defaultdict(list)
        for rank in range(lo, hi):
            i = index[rank][3]
            r = rows[i]
            num = den = mask = 0
            for c, (v, w) in enumerate(zip(r[12:15], q[11:14])):
                if v >= 0:
                    num += w*v
                    den += w
                    mask |= 1 << c
            # LCM of 1..9: exact per-mask integer key, never an unknown-as-zero score.
            score = num * (2520 // den) if den else -1
            common, union = geometry(r[5:9], q[7:11])
            value = (j, i, num, den, common, union)
            lanes[(r[10], mask)].append((-score, rank, value))
            if r[15] >= 0:
                lanes[(r[10], 8)].append((-r[15], rank, value))
        # AMR ticket arithmetic only. Preserve deferred rows and both queues.
        queues = deque(deque(sorted(lanes[key])) for key in sorted(lanes))
        chosen = set()
        while queues:
            lane = queues.popleft()
            _, _, item = lane.popleft()
            if lane:
                queues.append(lane)
            if item[1] not in chosen:
                out.append((*item, int(len(chosen) < q[14])))
                chosen.add(item[1])
    return out


def worker():
    if sys.argv[1:] == ["noop"]:
        return
    data = sys.stdin.buffer.read(CAP + 1)
    check(len(data) <= CAP)
    if sys.argv[1:] == ["echo"]:
        sys.stdout.buffer.write(data)
        return
    t0 = clock()
    rows, queries = parse(data)
    t1 = clock()
    result = solve(rows, queries)
    t2 = clock()
    wire = b"".join(RESULT.pack(*r) for r in result)
    t3 = clock()
    sys.stdout.buffer.write(wire)
    with open("/proc/self/status") as f:
        hwm = next(int(line.split()[1]) for line in f if line.startswith("VmHWM:"))
    print(t1-t0, t2-t1, t3-t2, hwm, file=sys.stderr)


if __name__ == "__main__":
    worker()
