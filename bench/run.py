"""Repeatable local benchmark; the baseline readers live only here."""

import argparse
import gzip
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import vortex as vx
import zstandard as zstd
from lance.file import LanceFileReader, LanceFileWriter

from rlpack.core import Reader, keygen, schema, verify, write_batches

INFO = dict(
    dataset="synthetic-v1",
    vendor="fictional",
    policy="epsilon-v1",
    environment="routing-v1",
    terms="benchmark only",
    reward_spec="sparse terminal outcome",
    seed=42,
    split="train",
    training=False,
    redistribution=False,
)


def generate(n, tokens, unique=False):
    rng = np.random.default_rng(42)
    a = np.arange(n)
    end = a % 16 == 15
    greedy = rng.random(n) < 0.8
    rewards = np.where(end, rng.choice([-1.0, 1.0], n), 0.0)
    observation = rng.integers(0, 50000, n)
    chosen = np.where(greedy, a % 8, rng.integers(0, 8, n))
    cols = [
        a // 16,
        a % 16,
        observation,
        chosen,
        np.full(n, 8),
        np.where(chosen == a % 8, 0.825, 0.025),
        rng.standard_normal(n) if unique else rewards,
        end,
        np.zeros(n, bool),
    ]
    if tokens:

        def lists(values):
            return pa.ListArray.from_arrays(
                np.arange(n + 1, dtype="int32") * values.shape[1], values.ravel()
            )

        prompts = rng.integers(0, 50000, (n if unique else 256, 96), dtype="uint32")
        completions = rng.integers(0, 50000, (n, 32), dtype="uint32")
        ids = np.column_stack([prompts[a % len(prompts)], completions])
        cols.extend(
            [lists(ids), np.full(n, 96), lists(-rng.exponential(1, (n, 32)).astype("float32"))]
        )
    return pa.Table.from_arrays(cols, schema=schema(tokens=tokens))


def run(root, n, tokens, unique=False):
    t = generate(n, tokens, unique)
    expected = pc.sum(t["reward"]).as_py()
    info = INFO | ({"tokenizer": "synthetic-v1"} if tokens else {})
    if unique:
        info["reward_spec"] = "dense normal reward"
    private, public = root / "key", root / "pub"
    keygen(private, public)
    results = {}

    def measure(name, write, scan=None):
        path = root / name
        start = time.perf_counter()
        write(path)
        record = {"bytes": path.stat().st_size, "write_s": round(time.perf_counter() - start, 4)}
        if scan:
            times = []
            for _ in range(4):
                start = time.perf_counter()
                assert abs(scan(path) - expected) < 1e-8
                times.append(time.perf_counter() - start)
            record["reward_ms"] = round(statistics.median(times[1:]) * 1000, 3)
        results[name] = record

    def jsonl(path):
        with path.open("wb") as out:
            for b in t.to_batches(max_chunksize=4096):
                for row in b.to_pylist():
                    out.write(json.dumps(row, separators=(",", ":")).encode() + b"\n")

    def gzip_file(path):
        with gzip.open(path, "wb", compresslevel=6) as out, (root / "jsonl").open("rb") as source:
            while block := source.read(1 << 20):
                out.write(block)

    def compress(path):
        with path.open("wb") as out, (root / "jsonl").open("rb") as source:
            zstd.ZstdCompressor(level=17).copy_stream(source, out)

    def ipc(path):
        with pa.ipc.new_file(
            str(path), t.schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
        ) as w:
            w.write_table(t)

    def lance_file(path):
        with LanceFileWriter(str(path), t.schema, version="2.2") as w:
            for b in t.to_batches():
                w.write_batch(b)

    def total(table):
        return pc.sum(table["reward"]).as_py()

    def scan_pack(path):
        with Reader(path, public) as r:
            return sum(total(b) for b in r.batches(["reward"]))

    measure("jsonl", jsonl)
    measure("gzip6", gzip_file)
    measure("jsonl_zstd17", compress)
    projection = pa.ipc.IpcReadOptions(included_fields=[t.schema.get_field_index("reward")])
    measure(
        "arrow_zstd", ipc, lambda p: total(pa.ipc.open_file(str(p), options=projection).read_all())
    )
    for codec, opts in [("snappy", {}), ("zstd", {"compression_level": 17})]:
        measure(
            "parquet_" + codec,
            lambda p, codec=codec, opts=opts: pq.write_table(t, p, compression=codec, **opts),
            lambda p: total(pq.ParquetFile(p).read(columns=["reward"])),
        )
    measure(
        "lance22",
        lance_file,
        lambda p: total(LanceFileReader(str(p), columns=["reward"]).read_all().to_table()),
    )
    measure(
        "vortex",
        lambda p: vx.io.write(t, str(p)),
        lambda p: total(vx.open(str(p)).to_arrow(projection=["reward"]).read_all()),
    )
    measure(
        "rlpack",
        lambda p: write_batches(t.to_batches(), p, private, info, tokens=tokens),
        scan_pack,
    )
    path = root / "rlpack"
    start = time.perf_counter()
    assert verify(path, public)["quality"]["rows"] == n
    results["rlpack"]["audit_s"] = round(time.perf_counter() - start, 4)
    with Reader(path, public) as r:
        episode = n // 32
        assert r.episode(episode).equals(t.slice(episode * 16, 16))
        results["rlpack"].update(
            episode_frame_bytes=r.compressed_bytes, episode_decoded_bytes=r.decoded_bytes
        )
        assert pa.Table.from_batches(r.batches()).equals(t)
    return dict(rows=n, arrow_memory=t.nbytes, results=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1048576)
    ap.add_argument("--token-rows", type=int, default=16384)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = dict(
        python=platform.python_version(),
        os=platform.system(),
        machine=platform.machine(),
        arrow=pa.__version__,
        lance=lance.__version__,
        numpy=np.__version__,
        vortex=vx.__version__,
        zstandard=zstd.__version__,
    )
    for name, n in (
        ("decisions", args.rows),
        ("tokens", args.token_rows),
        ("unique", args.token_rows),
    ):
        assert n % 16 == 0
        with tempfile.TemporaryDirectory() as d:
            result[name] = run(Path(d), n, name != "decisions", name == "unique")
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf8")
