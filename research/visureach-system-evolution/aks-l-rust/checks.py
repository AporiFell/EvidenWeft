"""Correctness gates: run without an executable first, then with one."""
from fractions import Fraction
from random import Random
import subprocess
import sys
from reference import MAX, MAX_PTS, RESULT, solve, parse, encode

R = (7, 2, 1, 1, 3, 2, 2, 4, 4, 0, 0, 9, 0, -1, -2, -3)
Q = (7, 2, 1, 1, 3, 2, 3, 4, 4, 4, 4, 1, 2, 3, 1)


def change(t, i, v):
    return t[:i] + (v,) + t[i+1:]


def sample(n, k, seed=72):
    rng = Random(seed)
    rows = []
    for i in range(n):
        if i and i % 17 == 0:
            rows.append(rows[-1])
            continue
        x, y = rng.randrange(200), rng.randrange(200)
        channels = tuple(rng.choice((-1, -2, -3, 0, rng.randrange(1001),
                                     rng.randrange(1001))) for _ in range(4))
        rows.append((7+int(i%11 == 0), 2+int(i%13 == 0), 1+int(i%7 == 0),
                     rng.randint(-n, n), rng.choice((24, 50, 90_000)), x, y,
                     rng.randrange(1, 33), rng.randrange(1, 33), i%5, i%4, i, *channels))
    qq = [(7, 2, 1, -n-1, 48, n+1, 48, j*3, j*2, 100, 100, 1+j%3,
           1+(j+1)%3, 1+(j+2)%3, 8+j) for j in range(k)]
    return rows, qq


def oracle(rows, queries, out):
    # Independent linear scan and pixel-set overlap; no use of the time index.
    for j, q in enumerate(queries):
        t0, t1 = Fraction(*q[3:5]), Fraction(*q[5:7])
        ids = {rows.index(r) for r in rows
               if r[:3] == q[:3] and t0 <= Fraction(*r[3:5]) < t1}
        answers = [a for a in out if a[0] == j]
        assert len(answers) == len(ids) and {a[1] for a in answers} == ids
        for pos, (_, i, num, den, inter, union, ticket) in enumerate(answers):
            r = rows[i]
            pairs = [(w, c) for w, c in zip(q[11:14], r[12:15]) if c >= 0]
            assert num == sum(w*c for w, c in pairs) and den == sum(w for w, c in pairs)
            x, y, w, h = r[5:9]
            u, v, s, t = q[7:11]
            overlap = sum(u <= a < u+s and v <= b < v+t
                          for a in range(x, x+w) for b in range(y, y+h))
            assert inter == overlap and union == w*h+s*t-overlap
            assert ticket == (pos < q[14])


def test(exe=None):
    def verify(rows, queries, order=None):
        data = encode(rows, queries)
        assert parse(data) == (rows, queries)
        out = solve(rows, queries)
        assert out == solve(rows, queries)
        oracle(rows, queries, out)
        if order is not None:
            assert [a[1] for a in out] == order
        if exe:
            p = subprocess.run([exe], input=data, capture_output=True, check=True)
            assert list(RESULT.iter_unpack(p.stdout)) == out
        return out

    def bad(data):
        try:
            solve(*parse(data))
        except (ValueError, __import__("struct").error):
            pass
        else:
            raise AssertionError("bad packet accepted")
        if exe:
            p = subprocess.run([exe], input=data, capture_output=True)
            assert p.returncode == 2 and not p.stdout

    verify([], [Q], [])
    verify([R, R, change(R, 3, 2), change(R, 0, 8), change(R, 1, 3),
            change(R, 2, 0), change(R, 11, 8), change(R, 10, 1)], [Q], [0, 7, 6])
    v = verify([R, change(R, 12, -1), change(R, 12, -2), change(R, 12, -3)],
               [Q], [1, 0, 2, 3])
    assert v[0][2:4] == (0, 0) and v[1][2:4] == (0, 1)
    verify([R, change(R, 12, 1000), change(R, 15, 999)], [Q], [1, 2, 0])
    verify([change(R, 5, 8), change(R, 5, 1), R], [change(Q, 14, 0)], [1, 2, 0])
    # Near-equal rational instants, indistinguishable as doubles.
    r = R[:3]+(MAX_PTS-1, MAX)+R[5:]
    q = Q[:3]+(MAX_PTS-1, MAX, MAX_PTS, MAX)+Q[7:]
    verify([r, change(r, 3, MAX_PTS)], [q], [0])
    verify([change(R, 3, -1), R], [change(Q, 3, -1)], [0, 1])
    verify([R[:3]+(2, 6)+R[5:], R], [Q], [0, 1])
    for seed in range(24):
        verify(*sample(seed*4+1, 1+seed%5, seed))
    base = encode([R], [Q])
    for data in (b"", base[:-1], base+b"x", encode([], [])):
        bad(data)
    for i, x in ((4, 0), (3, MAX_PTS+1), (4, MAX+1), (0, -1), (7, 0),
                 (8, 65536), (15, -4), (12, 1001), (11, -1)):
        bad(encode([change(R, i, x)], [Q]))
    for i, x in ((11, 0), (12, 4), (3, 2), (6, -1), (14, -1), (9, 0)):
        bad(encode([R], [change(Q, i, x)]))
    print("PASS", "Python+Rust" if exe else "Python", "32 valid, 19 invalid cases")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    test(*sys.argv[1:])
