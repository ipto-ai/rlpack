"""Small synthetic rollout benchmark. From the repo with .[lance] installed:

    python bench/workloads.py --output bench/workloads.json

One timed write from the same in-memory Arrow table per format, including JSON
serialization and RLPack validation/signing/sync. File sizes include metadata,
exclude the separately provisioned keys. IPC and Parquet use the same row group
size as RLPack; Vortex and Lance use stock layouts. Parquet is a baseline only.

Reward scans reopen and sum only reward (JSONL must decompress and parse the
stream). Episode reads reuse open readers with no application cache. RLPack
looks up the ID; all baselines get exact start and length for free. JSONL seeks
back and skips lines in a single Zstd stream. Sample uniformly over episodes
without replacement, using identical requests across formats. Check every
result outside the timer, plus an untimed full RLPack round trip, audit and
checks of episodes spanning groups. Record frame bytes before and after Zstd
for the upper median sampled length, excluding the index and reconstruction.

Warm local files; library caches and thread pools can affect results. Buffer
sizes count whole Arrow buffers referenced by the returned episode, including
unused portions of slices. They exclude scratch space and are not peak RSS.
"""

import argparse
import io
import json
import math
import platform
import random
import tempfile
from contextlib import ExitStack
from importlib.metadata import version
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.json as pj
import pyarrow.parquet as pq
import vortex as vx
import zstandard as zstd
from lance.file import LanceFileReader, LanceFileWriter

from rlpack.core import GROUP, Reader, decision, keygen, schema, write_batches

SEED = 2026
ROWS = 98_304
WARMUP = 5
READS = 100
SCANS = 5
SPEC = schema()


def grid():
    """16x16 grid, random start/goal, epsilon-greedy shortest path, 24-step cap."""
    rng = random.Random(SEED)
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    rows = []
    episode = 0
    while len(rows) < ROWS:
        start, goal = rng.sample(range(256), 2)
        x, y = divmod(start, 16)
        gx, gy = divmod(goal, 16)
        for step in range(24):
            best = (0 if x < gx else 1) if x != gx else (2 if y < gy else 3)
            action = rng.randrange(4) if rng.random() < 0.2 else best
            obs = (16 * x + y) * 256 + goal
            dx, dy = moves[action]
            x = min(15, max(0, x + dx))
            y = min(15, max(0, y + dy))
            done = (x, y) == (gx, gy)
            cut = not done and (step == 23 or len(rows) + 1 == ROWS)
            p = 0.85 if action == best else 0.05
            rows.append((episode, step, obs, action, 4, p, float(done), done, cut))
            if done or cut:
                break
        episode += 1
    return pa.Table.from_arrays(list(zip(*rows)), schema=SPEC)


def wide(dense):
    """Paired stress cases: same decisions and endings, only rewards differ."""
    rng = np.random.default_rng(SEED)
    lengths = np.minimum(rng.geometric(1 / 48, ROWS), 128)
    ends = lengths.cumsum()
    ends = ends[: ends.searchsorted(ROWS) + 1]
    ends[-1] = ROWS
    lengths = np.diff(ends, prepend=0)
    ids = np.repeat(np.arange(len(ends)), lengths)
    steps = np.arange(ROWS) - (ends - lengths)[ids]
    cut = np.zeros(ROWS, bool)
    cut[ends[lengths == 128] - 1] = True
    cut[-1] = True
    done = (steps + 1 == lengths[ids]) & ~cut
    obs = rng.integers(0, 2**64, ROWS, dtype=np.uint64)
    counts = rng.integers(257, 65537, ROWS)
    # One preferred action; spread the remaining mass uniformly over all others.
    best = rng.integers(counts)
    mass = rng.uniform(0.15, 0.95, ROWS)
    use_best = rng.random(ROWS) < mass
    other = rng.integers(counts - 1)
    action = np.where(use_best, best, other + (other >= best))
    probs = np.where(use_best, mass, (1 - mass) / (counts - 1))
    reward = (
        rng.standard_normal(ROWS) if dense else np.where(done, rng.choice([-1.0, 1.0], ROWS), 0.0)
    )
    return pa.Table.from_arrays(
        [ids, steps, obs, action, counts, probs, reward, done, cut], schema=SPEC
    )


def write_jsonl(path, table):
    with path.open("wb") as f, zstd.ZstdCompressor(level=17).stream_writer(f) as out:
        for batch in table.to_batches(max_chunksize=4096):
            for row in batch.to_pylist():
                out.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")


def read_lines(source, start, count):
    source.seek(0)
    stream = zstd.ZstdDecompressor().stream_reader(source, closefd=False)
    with io.BufferedReader(stream) as lines:
        rows = [json.loads(line) for line in islice(lines, start, start + count)]
    return pa.Table.from_pylist(rows, schema=SPEC)


def json_rewards(path):
    opts = pj.ParseOptions(
        explicit_schema=pa.schema([SPEC.field("reward")]), unexpected_field_behavior="ignore"
    )
    with pa.input_stream(str(path), compression="zstd") as source:
        return pj.read_json(source, parse_options=opts)


def write_ipc(path, table):
    opts = pa.ipc.IpcWriteOptions(compression="zstd")
    with pa.ipc.new_file(str(path), SPEC, options=opts) as w:
        w.write_table(table, max_chunksize=GROUP)


def write_lance(path, table):
    with LanceFileWriter(str(path), SPEC, version="2.2") as w:
        for batch in table.to_batches():
            w.write_batch(batch)


def grouped(read, start, count):
    first, offset = divmod(start, GROUP)
    last = (start + count - 1) // GROUP
    parts = [read(i) for i in range(first, last + 1)]
    return pa.concat_tables(parts).slice(offset, count)


def check_pack(reader, table, specialized, ends, lengths, sample):
    if not pa.Table.from_batches(reader.batches()).equals(table, check_metadata=True):
        raise AssertionError("RLPack round trip differs")
    reader.audit()
    # Inspect the actual decision frames after authentication, outside timing.
    lane = next(i for i, names in enumerate(reader.lanes) if "episode_id" in names)
    for *_, frames in reader.index["groups"]:
        pos, size, *_ = frames[lane]
        reader.f.seek(pos)
        raw = zstd.ZstdDecompressor().decompress(reader.f.read(size))
        if raw.startswith(decision.MAGIC) != specialized:
            raise AssertionError("unexpected decision encoding")
    for seam in reader.row_ends[:-1]:
        i = int(ends.searchsorted(seam))
        if ends[i] != seam:
            expected = table.slice(int(ends[i] - lengths[i]), int(lengths[i]))
            if not reader.episode(i).equals(expected):
                raise AssertionError(f"RLPack episode {i} differs across groups")
    episode = sorted(sample, key=lengths.__getitem__)[len(sample) // 2]
    compressed, decoded = reader.compressed_bytes, reader.decoded_bytes
    result = reader.episode(episode)
    return {
        "episode_id": episode,
        "steps": len(result),
        "compressed_frame_bytes": reader.compressed_bytes - compressed,
        "decompressed_frame_bytes": reader.decoded_bytes - decoded,
        "returned_arrow_bytes": result.nbytes,
    }


def run(root, name, table):
    private, public = root / "key", root / "pub"
    keygen(private, public)
    info = {
        "dataset": name,
        "vendor": "synthetic",
        "policy": "epsilon-greedy" if name == "grid" else "one-preferred",
        "environment": "grid" if name == "grid" else "wide",
        "terms": "benchmark only",
        "reward_spec": "normal" if name == "wide_dense" else "terminal",
        "seed": SEED,
        "split": "train",
        "training": False,
        "redistribution": False,
    }
    ends = np.flatnonzero(pc.or_(table["terminated"], table["truncated"]).to_numpy()) + 1
    lengths = np.diff(ends, prepend=0)
    sample = random.Random(SEED).sample(range(len(ends)), WARMUP + READS)
    expected = pc.sum(table["reward"]).as_py()
    results = {}

    def measure(fmt, write, project, open_reader):
        path = root / fmt
        start = perf_counter_ns()
        write(path)
        write_s = (perf_counter_ns() - start) / 1e9
        scans = []
        for _ in range(1 + SCANS):
            start = perf_counter_ns()
            rewards = project(path)
            total = pc.sum(rewards["reward"]).as_py()
            scans.append((perf_counter_ns() - start) / 1e6)
            if len(rewards) != ROWS or not math.isclose(
                total, expected, abs_tol=1e-9, rel_tol=1e-12
            ):
                raise AssertionError(f"{fmt} reward mismatch: {total}, expected {expected}")
            del rewards

        times, buffers = [], []
        with ExitStack() as stack:
            read = open_reader(path, stack)
            for episode in sample:
                count = int(lengths[episode])
                offset = int(ends[episode]) - count
                start = perf_counter_ns()
                result = read(episode, offset, count)
                times.append((perf_counter_ns() - start) / 1e6)
                if not result.equals(table.slice(offset, count)):
                    raise AssertionError(f"{fmt} episode {episode} differs")
                buffers.append(result.get_total_buffer_size())
                del result
        results[fmt] = {
            "bytes": path.stat().st_size,
            "write_s": round(write_s, 5),
            "reward_ms": round(median(scans[1:]), 4),
            "episode_p50_ms": round(median(times[WARMUP:]), 4),
            "episode_p95_ms": round(float(np.percentile(times[WARMUP:], 95)), 4),
            "episode_arrow_buffers_p50_bytes": median(buffers[WARMUP:]),
        }

    def pack_rewards(path):
        with Reader(path, public) as r:
            return pa.Table.from_batches(r.batches(["reward"]))

    def pack_reader(path, stack):
        r = stack.enter_context(Reader(path, public))
        return lambda i, s, n: r.episode(i)

    def vortex_reader(path, stack):
        file = vx.open(str(path))
        return lambda i, s, n: file.to_arrow(
            indices=vx.Array.from_range(range(s, s + n)), schema=SPEC
        ).read_all()

    def ipc_reader(path, stack):
        file = pa.ipc.open_file(str(path))
        return lambda i, s, n: grouped(lambda k: pa.Table.from_batches([file.get_batch(k)]), s, n)

    def lance_reader(path, stack):
        file = LanceFileReader(str(path))
        return lambda i, s, n: file.read_range(s, n).to_table()

    def parquet_reader(path, stack):
        file = stack.enter_context(pq.ParquetFile(path))
        return lambda i, s, n: grouped(file.read_row_group, s, n)

    def json_reader(path, stack):
        source = stack.enter_context(path.open("rb"))
        return lambda i, s, n: read_lines(source, s, n)

    measure(
        "rlpack",
        lambda p: write_batches(table.to_batches(), p, private, info),
        pack_rewards,
        pack_reader,
    )
    with Reader(root / "rlpack", public) as reader:
        example = check_pack(reader, table, name == "grid", ends, lengths, sample[WARMUP:])
    measure(
        "vortex",
        lambda p: vx.io.write(table, str(p)),
        lambda p: vx.open(str(p)).to_arrow(projection=["reward"]).read_all(),
        vortex_reader,
    )
    projection = pa.ipc.IpcReadOptions(included_fields=[SPEC.get_field_index("reward")])
    measure(
        "arrow_zstd",
        lambda p: write_ipc(p, table),
        lambda p: pa.ipc.open_file(str(p), options=projection).read_all(),
        ipc_reader,
    )
    measure(
        "lance22",
        lambda p: write_lance(p, table),
        lambda p: LanceFileReader(str(p), columns=["reward"]).read_all().to_table(),
        lance_reader,
    )
    measure(
        "parquet_zstd17",
        lambda p: pq.write_table(
            table, p, row_group_size=GROUP, compression="zstd", compression_level=17
        ),
        lambda p: pq.ParquetFile(p).read(columns=["reward"]),
        parquet_reader,
    )
    measure("jsonl_zstd17", lambda p: write_jsonl(p, table), json_rewards, json_reader)
    actions = table["action_id"].to_numpy()
    repeats = (actions[1:] == actions[:-1]) & (table["step"].to_numpy()[1:] != 0)
    return {
        "rows": len(table),
        "arrow_bytes": table.nbytes,
        "episodes": len(ends),
        "length_min_median_max": [
            int(lengths.min()),
            float(np.median(lengths)),
            int(lengths.max()),
        ],
        "terminated": pc.sum(table["terminated"]).as_py(),
        "truncated": pc.sum(table["truncated"]).as_py(),
        "distinct_observations": pc.count_distinct(table["observation_id"]).as_py(),
        "distinct_probabilities": pc.count_distinct(table["action_probability"]).as_py(),
        "action_count_range": list(pc.min_max(table["action_count"]).as_py().values()),
        "repeat_fraction": round(int(repeats.sum()) / (ROWS - len(ends)), 4),
        "nonzero_rewards": int(np.count_nonzero(table["reward"].to_numpy())),
        "reward_sum": expected,
        "rlpack_decisions": "specialized" if name == "grid" else "vortex",
        "rlpack_exact_and_audited": True,
        "rlpack_read_example": example,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = perf_counter_ns()
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "rlpack": version("ipto-rlpack"),
        "arrow": pa.__version__,
        "lance": lance.__version__,
        "numpy": np.__version__,
        "vortex": vx.__version__,
        "zstandard": zstd.__version__,
        "seed": SEED,
        "rlpack_ipc_parquet_group_rows": GROUP,
        "writes": 1,
        "reward_open_and_sum_median_runs": SCANS,
        "reward_warmups": 1,
        "episode_reads": READS,
        "episode_warmups": WARMUP,
        "episode_lookup": "RLPack by ID; baselines given exact row spans",
    }
    for name in ("grid", "wide_sparse", "wide_dense"):
        with tempfile.TemporaryDirectory() as d:
            table = grid() if name == "grid" else wide(name == "wide_dense")
            report[name] = run(Path(d), name, table)
    report["elapsed_s"] = round((perf_counter_ns() - start) / 1e9, 2)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
