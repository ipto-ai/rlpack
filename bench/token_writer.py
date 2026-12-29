"""Profile one synthetic token write in a fresh process. See bench/README.md."""

import argparse
import json
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from bench.stream import peak
from rlpack import Reader, causal_tokens, core, write_batches

SMALL_GROUP = 1024
WRITER_BUDGET = 512 << 20


def choose_group(batch):
    """Try shorter frames only if the first group has no duplicate prompt."""
    if len(batch) <= SMALL_GROUP:
        return core.GROUP
    sample = core.prefix.encode(batch.slice(0, SMALL_GROUP))
    return SMALL_GROUP if len(sample["prefix_id"].unique()) == SMALL_GROUP else core.GROUP


def check_training(source, batches):
    """Compare the original rows and the exact next-token training inputs."""
    start = 0
    for actual in batches:
        expected = source.slice(start, len(actual))
        assert expected.equals(actual)
        left, right = causal_tokens(expected), causal_tokens(actual)
        for name in left:
            # Arrow equality alone allows e.g. +0.0 to replace -0.0.
            assert left[name].dtype == right[name].dtype
            assert left[name].tobytes() == right[name].tobytes(), name
        start += len(actual)
    assert start == len(source)


@contextmanager
def profile_writer():
    """Time the real writer without retaining its input buffers or changing its output."""
    seconds = Counter()

    def timed(name, function):
        def call(*args, **kwargs):
            start = perf_counter()
            result = function(*args, **kwargs)
            seconds[name] += perf_counter() - start
            return result

        return call

    # The same helper also transposes integer ID columns.
    planes = core.decision.planes
    probability_planes = timed("probability_planes", planes)

    def transpose(values):
        return probability_planes(values) if values.dtype == np.float32 else planes(values)

    compressor = core.zstd.ZstdCompressor

    def instrumented_compressor(**kwargs):
        instance = compressor(**kwargs)
        return SimpleNamespace(compress=timed("zstd", instance.compress))

    with (
        patch.object(core.prefix, "encode", timed("prefix", core.prefix.encode)),
        patch.object(core.decision, "planes", transpose),
        patch.object(core.vx.io, "write_to", timed("vortex", core.vx.io.write_to)),
        patch.object(core.zstd, "ZstdCompressor", instrumented_compressor),
        patch.object(core.os, "fsync", timed("fsync", core.os.fsync)),
    ):
        yield seconds


def measure(root, unique, adaptive):
    from bench.run import INFO, generate

    (batch,) = generate(16384, tokens=True, unique=unique).to_batches()
    info = INFO | {"tokenizer": "synthetic-v1"}
    if unique:
        info["reward_spec"] = "dense normal reward"
    private, public, path = root / "key", root / "pub", root / "rollouts"
    core.keygen(private, public)

    with profile_writer() as phases:
        start = perf_counter()
        group = choose_group(batch) if adaptive else core.GROUP
        write_batches([batch], path, private, info, tokens=True, group=group)
        elapsed = perf_counter() - start
        writer_peak = peak()
    if writer_peak > WRITER_BUDGET:
        raise MemoryError(f"writer peak {writer_peak} exceeds {WRITER_BUDGET} bytes")

    with Reader(path, public) as reader:
        check_training(batch, reader.batches(batch_size=SMALL_GROUP))
    phases["other"] = elapsed - sum(phases.values())
    return {
        "unique": unique,
        "adaptive": adaptive,
        "group": group,
        "rows": len(batch),
        "bytes": path.stat().st_size,
        "writer_peak_bytes": writer_peak,
        "steps_per_s": round(len(batch) / elapsed),
        "write_s": round(elapsed, 6),
        "phase_s": {name: round(value, 6) for name, value in phases.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unique", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(measure(Path(tmp), args.unique, args.adaptive), indent=2))
