// Offline bounded arithmetic replay. No video, model, or evidence operations.
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::io::{self, Read, Write};
use std::time::Instant;

type Row = [i64; 16];
type Query = [i64; 15];
type Record = [i64; 7];
type Checked<T> = Result<T, ()>;
const MAX: i64 = i32::MAX as i64;
const CAP: u64 = 2 * 1024 * 1024;
fn require(ok: bool) -> Checked<()> {
    if ok {
        Ok(())
    } else {
        Err(())
    }
}

fn unpack<const N: usize>(src: &mut &[u8]) -> Checked<[i64; N]> {
    let mut values = [0; N];
    for v in &mut values {
        let bytes = src.get(..8).ok_or(())?;
        *v = i64::from_le_bytes(bytes.try_into().map_err(|_| ())?);
        *src = &src[8..];
    }
    Ok(values)
}
fn parse(mut src: &[u8]) -> Checked<(Vec<Row>, Vec<Query>)> {
    let [n, k] = unpack::<2>(&mut src)?;
    require((0..=8192).contains(&n) && (1..=32).contains(&k))?;
    require(src.len() == (16 * n + 15 * k) as usize * 8)?;
    let rows = (0..n).map(|_| unpack(&mut src)).collect::<Checked<_>>()?;
    let queries = (0..k).map(|_| unpack(&mut src)).collect::<Checked<_>>()?;
    Ok((rows, queries))
}

// Bounds checked before any arithmetic. Products need at most 93 magnitude bits.
fn stamp(t: &[i64]) -> Checked<()> {
    let limit = (1_i64 << 62) - 1;
    require((-limit..=limit).contains(&t[0]) && (1..=MAX).contains(&t[1]))
}
fn compare(a: &[i64], b: &[i64]) -> Ordering {
    (a[0] as i128 * b[1] as i128).cmp(&(b[0] as i128 * a[1] as i128))
}
fn validate_box(b: &[i64]) -> Checked<()> {
    require(
        b.iter().all(|n| (0..=65536).contains(n))
            && b[2] > 0
            && b[3] > 0
            && b[0] + b[2] <= 65536
            && b[1] + b[3] <= 65536,
    )
}
fn geometry(a: &[i64], b: &[i64]) -> (i64, i64) {
    let overlap = |i: usize| ((a[i] + a[i + 2]).min(b[i] + b[i + 2]) - a[i].max(b[i])).max(0);
    let common = overlap(0) * overlap(1);
    (common, a[2] * a[3] + b[2] * b[3] - common)
}
fn identity(ids: &[i64]) -> Checked<()> {
    require(ids.iter().all(|n| (0..=MAX).contains(n)))
}

fn solve(rows: &[Row], queries: &[Query]) -> Checked<Vec<Record>> {
    let mut seen = HashSet::new();
    let mut index = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        identity(&r[..3])?;
        identity(&r[9..12])?;
        require(r[12..].iter().all(|v| (-3..=1000).contains(v)))?;
        validate_box(&r[5..9])?;
        stamp(&r[3..5])?;
        if seen.insert(r) {
            index.push(i);
        }
    }
    index.sort_by(|&i, &j| {
        let (a, b) = (&rows[i], &rows[j]);
        a[..3]
            .cmp(&b[..3])
            .then_with(|| compare(&a[3..5], &b[3..5]))
            .then_with(|| a[5..10].cmp(&b[5..10]))
            .then(i.cmp(&j))
    });
    let mut out = Vec::new();
    for (j, q) in queries.iter().enumerate() {
        identity(&q[..3])?;
        stamp(&q[3..5])?;
        stamp(&q[5..7])?;
        validate_box(&q[7..11])?;
        require(
            compare(&q[3..5], &q[5..7]).is_lt()
                && q[11..14].iter().all(|w| (1..=3).contains(w))
                && (0..=8192).contains(&q[14]),
        )?;
        let bound = |target: &[i64]| {
            index.partition_point(|&i| {
                let r = &rows[i];
                r[..3]
                    .cmp(&q[..3])
                    .then_with(|| compare(&r[3..5], target))
                    .is_lt()
            })
        };
        let mut lanes: BTreeMap<(i64, i64), Vec<(_, _, Record)>> = BTreeMap::new();
        for rank in bound(&q[3..5])..bound(&q[5..7]) {
            let i = index[rank];
            let r = &rows[i];
            let (mut num, mut den, mut mask) = (0, 0, 0);
            for c in 0..3 {
                if r[12 + c] >= 0 {
                    num += r[12 + c] * q[11 + c];
                    den += q[11 + c];
                    mask |= 1 << c;
                }
            }
            let score = if den > 0 { num * (2520 / den) } else { -1 };
            let (common, union) = geometry(&r[5..9], &q[7..11]);
            let item = [j as i64, i as i64, num, den, common, union, 0];
            lanes
                .entry((r[10], mask))
                .or_default()
                .push((-score, rank, item));
            if r[15] >= 0 {
                lanes
                    .entry((r[10], 8))
                    .or_default()
                    .push((-r[15], rank, item));
            }
        }
        let mut queues: VecDeque<_> = lanes
            .into_values()
            .map(|mut x| {
                x.sort();
                VecDeque::from(x)
            })
            .collect();
        let mut chosen = HashSet::new();
        while let Some(mut lane) = queues.pop_front() {
            let (_, _, mut item) = lane.pop_front().ok_or(())?;
            if !lane.is_empty() {
                queues.push_back(lane);
            }
            if chosen.insert(item[1]) {
                item[6] = i64::from(chosen.len() <= q[14] as usize);
                out.push(item);
            }
        }
    }
    Ok(out)
}
fn run() -> Checked<()> {
    let mode = std::env::args().nth(1);
    if mode.as_deref() == Some("noop") {
        return Ok(());
    }
    let mut data = Vec::new();
    io::stdin()
        .take(CAP + 1)
        .read_to_end(&mut data)
        .map_err(|_| ())?;
    require(data.len() as u64 <= CAP)?;
    if mode.as_deref() == Some("echo") {
        return io::stdout().write_all(&data).map_err(|_| ());
    }
    let t0 = Instant::now();
    let (rows, queries) = parse(&data)?;
    let t1 = Instant::now();
    let out = solve(&rows, &queries)?;
    let t2 = Instant::now();
    let mut wire = Vec::with_capacity(56 * out.len());
    for a in &out {
        for v in a {
            wire.extend_from_slice(&v.to_le_bytes());
        }
    }
    let t3 = Instant::now();
    io::stdout().write_all(&wire).map_err(|_| ())?;
    let status = std::fs::read_to_string("/proc/self/status").map_err(|_| ())?;
    let rss = status
        .lines()
        .find(|s| s.starts_with("VmHWM:"))
        .ok_or(())?
        .split_whitespace()
        .nth(1)
        .ok_or(())?;
    eprintln!(
        "{} {} {} {}",
        (t1 - t0).as_nanos(),
        (t2 - t1).as_nanos(),
        (t3 - t2).as_nanos(),
        rss
    );
    Ok(())
}
fn main() {
    if run().is_err() {
        std::process::exit(2)
    }
}
