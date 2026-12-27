"""End-to-end fictional exercises. All keys and artifacts are temporary."""

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa

from rlpack import (
    Reader,
    bandit_estimates,
    causal_tokens,
    minibatches,
    schema,
    targets,
    verify,
    write_batches,
)
from rlpack.__main__ import check_set
from rlpack.core import keygen

HERE = Path(__file__).parent
INFO = json.loads((HERE / "vendor.json").read_bytes())


def step(ep, t, obs, action, reward, *, done=True, timeout=False):
    return dict(
        episode_id=ep,
        step=t,
        observation_id=obs,
        action_id=action,
        action_count=2,
        action_probability=0.5,
        reward=reward,
        terminated=done,
        truncated=timeout,
    )


def seal(root, name, rows, *, group=32768, info=None, tokens=False):
    batch = pa.RecordBatch.from_pylist(rows, schema=schema(tokens=tokens))
    path = root / (name + ".rlpack")
    write_batches([batch], path, root / "private", info or INFO, group=group, tokens=tokens)
    verify(path, root / "vendor")
    return path


def warehouse(root):
    # One delivery succeeds, the other runs into a time budget with value left.
    rows = [
        step(10, 0, 11, 0, 0, done=False),
        step(10, 1, 12, 0, 0, done=False),
        step(10, 2, 13, 1, 1),
        step(11, 0, 21, 0, 0, done=False),
        step(11, 1, 22, 1, 0, done=False, timeout=True),
    ]
    path = seal(root, "warehouse", rows, group=2)
    with Reader(path, root / "vendor", training=True) as r:
        y = targets(r, gamma=0.9, values=np.zeros(5), gae_lambda=0.95, truncation_values=0.5)
        np.testing.assert_allclose(y["return"], [0.81, 0.9, 1, 0.405, 0.45])
        assert r.episode(10).to_pylist() == rows[:3]
        ranks = []
        for rank in range(2):
            batches = minibatches(r, 2, seed=19, epoch=2, rank=rank, world_size=2)
            ranks.append([i for b in batches for i in b["observation_id"].to_pylist()])
        assert sorted(sum(ranks, [])) == [11, 12, 13, 21, 22]
        return {
            "returns": y["return"].round(4).tolist(),
            "GAE": y["advantage"].round(4).tolist(),
            "observation_ids_by_worker": ranks,
        }


def completions(root):
    # Two candidates for the same prompt. The last token of row one must never
    # predict the first token of row two.
    prompt = [101, 311, 90]
    rows = [
        step(i, 0, 7, i, i)
        | dict(tokens=prompt + suffix, prompt_length=len(prompt), logprobs=[-0.7] * len(suffix))
        for i, suffix in enumerate([[5, 2], [6, 9, 2]])
    ]
    info = INFO | dict(
        tokenizer="synthetic-token-ids-v1",
        dataset="candidate-pairs",
        reward_spec="One point for the second candidate",
    )
    path = seal(root, "pairs", rows, tokens=True, info=info)
    with Reader(path, root / "vendor", training=True) as r:
        selected = r.take([1, 0])
        x = causal_tokens(selected)
        assert x["cu_seqlens"].tolist() == [0, 5, 9]
        assert x["labels"].tolist() == [-100, -100, 6, 9, 2, -100, -100, 5, 2]
        rewards = selected["reward"].to_numpy()
        centered = (rewards - rewards.mean()) / rewards.std()
        return {
            "relative_rewards": centered.tolist(),
            "loss_labels": x["labels"].tolist(),
            "sequence_offsets": x["cu_seqlens"].tolist(),
        }


def policy(root):
    # A uniform logging policy. Action 1 has reward 1, action 0 has reward 0.
    rows = [step(i, 0, i, i % 2, i % 2) for i in range(256)]
    path = seal(root, "policy", rows, info=INFO | {"reward_spec": "One point for action 1"})
    with Reader(path, root / "vendor") as r:
        candidate = np.array([0.75 if row["action_id"] else 0.25 for row in rows])
        result = bandit_estimates(r, candidate)
        assert result["ips"] == result["snips"] == 0.75
        return {"logged_mean": 0.5, **result}


def rejection(root):
    def reject(operation):
        try:
            operation()
        except ValueError as exc:
            return str(exc)
        raise AssertionError("unexpected acceptance")

    rows = [step(0, 0, 999, 1, 1)]
    train = seal(root, "training", rows)
    test = seal(root, "holdout", rows, info=INFO | {"split": "test", "training": False})
    pub = root / "vendor"
    cross = reject(lambda: check_set(SimpleNamespace(paths=[train, test], vendor_key=pub)))
    rights = reject(lambda: Reader(test, pub, training=True))
    raw = bytearray(train.read_bytes())
    raw[0] ^= 1
    altered = root / "altered.rlpack"
    altered.write_bytes(raw)
    return {"split": cross, "grant": rights, "tamper": reject(lambda: verify(altered, pub))}


def generator(root):
    # Arrow batches can end inside an episode. The producer never collects the
    # complete run in RAM. Reset state only where the environment says to.
    def worker():
        for offset in range(0, 65536, 4096):
            x = np.arange(offset, offset + 4096)
            end = x % 16 == 15
            yield pa.record_batch(
                [
                    x // 16,
                    x % 16,
                    x,
                    x % 2,
                    np.full(len(x), 2),
                    np.ones(len(x)),
                    end.astype("float64"),
                    end,
                    np.zeros(len(x), bool),
                ],
                schema=schema(),
            )

    path = root / "worker.rlpack"
    report = write_batches(worker(), path, root / "private", INFO | {"policy": "alternate-v1"})
    with Reader(path, root / "vendor") as r:
        assert r.audit()["quality"] == report["quality"]
        samples = r.take([65535, 42, 42], columns=["observation_id", "reward"])
        assert samples["observation_id"].to_pylist() == [65535, 42, 42]
        return {
            "steps": report["quality"]["rows"],
            "episodes": report["quality"]["episodes"],
            "groups": report["row_groups"],
            "sample_rewards": samples["reward"].to_pylist(),
        }


CASES = {f.__name__: f for f in (warehouse, completions, policy, rejection, generator)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["all", *CASES], nargs="?", default="all")
    case = parser.parse_args().case
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        keygen(root / "private", root / "vendor")
        for name, run in CASES.items():
            if case in ("all", name):
                print(json.dumps({name: run(root)}))
