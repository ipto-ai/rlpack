"""Measure one producer, verifier and learning pass per fresh process."""

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

from rlpack import Reader, minibatches, schema, targets, write_batches
from rlpack.core import keygen


def peak():
    if os.name == "nt":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def stream(groups):
    rng = np.random.default_rng(42)
    n = 32768
    for i in range(groups):
        x = np.arange(n) + n * i
        done = x % 16 == 15
        yield pa.record_batch(
            [
                x // 16,
                x % 16,
                rng.integers(0, 50000, n),
                rng.integers(0, 8, n),
                np.full(n, 8),
                np.full(n, 0.125),
                np.where(done, rng.choice([-1.0, 1.0], n), 0.0),
                done,
                np.zeros(n, bool),
            ],
            schema=schema(),
        )


def measure(root, groups):
    info = dict(
        dataset="stream",
        vendor="IPTO example",
        policy="uniform",
        environment="synthetic",
        reward_spec="terminal outcome",
        seed=42,
        split="train",
        training=True,
        redistribution=False,
        terms="benchmark only",
    )
    key, pub, path = root / "key", root / "pub", root / "data"
    keygen(key, pub)
    initial = peak()
    start = time.perf_counter()
    write_batches(stream(groups), path, key, info)
    write = time.perf_counter() - start
    writer_peak = peak()
    rows = 32768 * groups
    with Reader(path, pub, training=True) as reader:
        start = time.perf_counter()
        assert reader.audit()["quality"]["rows"] == rows
        audit = time.perf_counter() - start
        start = time.perf_counter()
        assert sum(len(b) for b in minibatches(reader, 4096, seed=7)) == rows
        shuffle = time.perf_counter() - start
        stream_peak = peak()
        start = time.perf_counter()
        y = targets(reader, values=np.zeros(rows), gae_lambda=1.0)
        elapsed = time.perf_counter() - start
        learning_peak = peak()
        np.testing.assert_allclose(y["return"][::16], y["advantage"][15::16] * 0.99**15)
    return dict(
        platform=platform.system(),
        rows=rows,
        bytes=path.stat().st_size,
        create_s=write,
        audit_s=audit,
        shuffle_s=shuffle,
        targets_s=elapsed,
        initial_peak=initial,
        writer_peak=writer_peak,
        stream_peak=stream_peak,
        learning_peak=learning_peak,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = json.dumps(measure(Path(tmp), args.groups), indent=2)
    print(result)
    if args.output:
        args.output.write_text(result + "\n", encoding="utf8")
