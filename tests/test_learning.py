import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from rlpack import (
    Reader,
    bandit_estimates,
    causal_tokens,
    minibatches,
    schema,
    targets,
    write_batches,
)
from rlpack.core import keygen

INFO = json.loads((Path(__file__).parents[1] / "examples/vendor.json").read_bytes())


def make(root, lengths, group, *, wide=False):
    rows = []
    for ep, length in enumerate(lengths):
        for step in range(length):
            rows.append(
                dict(
                    episode_id=2**64 - 100 + ep * 2,
                    step=step,
                    observation_id=len(rows),
                    action_id=step % 3,
                    action_count=300 if wide else 3,
                    action_probability=0.25,
                    reward=float(step + 1),
                    terminated=ep % 2 == 0 and step == length - 1,
                    truncated=ep % 2 == 1 and step == length - 1,
                )
            )
    b = pa.RecordBatch.from_pylist(rows, schema=schema())
    keygen(root / "priv", root / "pub")
    write_batches([b], root / "out", root / "priv", INFO, group=group)
    return Reader(root / "out", root / "pub"), rows


@pytest.mark.parametrize("group,wide", [(1, False), (3, False), (4, True), (32, False)])
def test_recursive_targets(tmp_path, group, wide):
    reader, rows = make(tmp_path, [1, 9, 2, 8, 1], group, wide=wide)
    with reader as r:
        r.audit()
        assert pa.Table.from_batches(r.batches()).to_pylist() == rows
        with pytest.raises(ValueError, match="bootstrap"):
            targets(r)
        with pytest.raises(ValueError, match="one-step"):
            bandit_estimates(r, np.ones(len(rows)))
        v = np.linspace(-1.0, 1.0, len(rows))
        b = np.arange(len(rows)) * 0.13
        g, a = 0.0, 0.0
        expected = []
        for i in reversed(range(len(rows))):
            row = rows[i]
            end = row["truncated"] or row["terminated"]
            if end:
                g = b[i] if row["truncated"] else 0.0
                a = 0.0
            next_v = g if end else v[i + 1]
            g = row["reward"] + 0.9 * g
            a = row["reward"] + 0.9 * next_v - v[i] + 0.9 * 0.87 * a
            expected.append((g, a))
        gamma = np.array(0.9)
        actual = targets(r, gamma=gamma, values=v, gae_lambda=0.87, truncation_values=b)
        assert gamma == 0.9
        np.testing.assert_allclose(
            np.array(expected[::-1]), np.column_stack([actual["return"], actual["advantage"]])
        )


def test_shuffled_workers(tmp_path):
    reader, rows = make(tmp_path, [7, 9, 1, 2], 4)
    with reader as r:

        def collect(epoch, drop=False):
            ranks = []
            for rank in range(3):
                batches = list(
                    minibatches(
                        r,
                        3,
                        seed=42,
                        epoch=epoch,
                        rank=rank,
                        world_size=3,
                        columns=["observation_id"],
                        drop_last=drop,
                    )
                )
                assert all(len(b) == 3 for b in batches[:-1])
                ranks.append([v for b in batches for v in b["observation_id"].to_pylist()])
            return ranks

        ranks = collect(1)
        assert ranks == collect(1) and ranks != collect(2)
        assert sorted(sum(ranks, [])) == list(range(len(rows)))
        assert [len(s) for s in collect(2, True)] == [6, 6, 6]


def test_ips(tmp_path):
    r, _ = make(tmp_path, [1], 1)
    with r:
        assert bandit_estimates(r, [1e-250])["effective_samples"] == 1.0
        result = bandit_estimates(r, [0.75], clip=2)
        assert result == dict(
            ips=2, snips=1, effective_samples=1, max_raw_weight=3, clipped=1, steps=1
        )
        with pytest.raises(ValueError, match="mass"):
            bandit_estimates(r, [0])


def test_uniform_cutoff_and_alignment(tmp_path):
    r, _ = make(tmp_path, [100], 90)
    with r:
        counts = np.zeros(100)
        for epoch in range(300):
            for batch in minibatches(
                r, 30, seed=33, epoch=epoch, drop_last=True, include_indices=True
            ):
                ids = batch["__row__"].to_numpy()
                assert np.array_equal(batch["observation_id"].to_numpy(), ids)
                counts[ids] += 1
        assert counts.sum() == 27000
        assert abs(counts[:90].mean() - counts[90:].mean()) < 20


def test_sequence_boundaries():
    b = pa.table(
        {
            "tokens": [[5, 7, 1, 4], [1, 4, 10]],
            "prompt_length": [2, 1],
            "logprobs": [[-0.5, -0.1], [-0.7, -0.2]],
        }
    )
    out = causal_tokens(b)
    assert out["labels"].tolist() == [-100, 1, 4, 4, 10]
    assert out["input_ids"].tolist() == [5, 7, 1, 1, 4]
    assert out["position_ids"].tolist() == [0, 1, 2, 0, 1]
    assert out["cu_seqlens"].tolist() == [0, 3, 5]
    assert out["completion_logprobs"].tolist() == [-0.5, -0.1, -0.7, -0.2]
