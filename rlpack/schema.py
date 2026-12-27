"""RL step invariants. Validate whole Arrow batches, including episode seams."""

import json
import math

import numpy as np
import pyarrow as pa

BASE = {
    "episode_id": pa.uint64(),
    "step": pa.uint32(),
    "observation_id": pa.uint64(),
    "action_id": pa.uint32(),
    "action_count": pa.uint32(),
    "action_probability": pa.float64(),
    "reward": pa.float64(),
    "terminated": pa.bool_(),
    "truncated": pa.bool_(),
}
STUDIO = {"epoch": pa.uint32(), "explored": pa.bool_()}
TEXT = {"observation": pa.string(), "action": pa.string()}
TOKENS = {
    "tokens": pa.list_(pa.uint32()),
    "prompt_length": pa.uint32(),
    "logprobs": pa.list_(pa.float32()),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def load_json(raw):
    return json.loads(raw.decode("utf8"), object_pairs_hook=unique)


def schema(*, studio=False, text=False, tokens=False):
    fields = BASE.copy()
    if studio:
        fields.update(STUDIO)
    if text:
        fields.update(TEXT)
    if tokens:
        fields.update(TOKENS)
    return pa.schema([pa.field(k, t, nullable=False) for k, t in fields.items()])


def strict_row(row, spec):
    # Arrow can silently coerce numbers or ignore extra dict keys.
    require(row.keys() == set(spec.names), "missing or unexpected fields")
    for f in spec:
        v = row[f.name]
        if pa.types.is_list(f.type):
            require(isinstance(v, list), "expected token list")
            if f.name == "tokens":
                require(all(type(x) is int for x in v), "expected integer tokens")
            else:
                require(
                    all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in v),
                    "invalid token log probability",
                )
        elif pa.types.is_integer(f.type):
            require(type(v) is int, "expected integer")
        elif pa.types.is_floating(f.type):
            require(
                type(v) in (int, float) and (type(v) is float or abs(v) <= 2**53),
                "expected representable number",
            )
        elif pa.types.is_boolean(f.type):
            require(type(v) is bool, "expected boolean")
        else:
            require(isinstance(v, str), "expected text")


class Quality:
    def __init__(self, spec):
        self.spec = spec
        self.rows = self.episodes = self.truncated = 0
        self.last = None
        self.lo, self.hi = math.inf, -math.inf

    def add(self, batch):
        require(
            batch.schema.equals(self.spec) and batch.num_rows, "wrong step schema or empty batch"
        )
        require(not any(c.null_count for c in batch.columns), "null step fields")

        def col(k):
            return batch.column(k).to_numpy(zero_copy_only=False)

        ids, steps = col("episode_id"), col("step")
        term, trunc = col("terminated"), col("truncated")
        end = term | trunc
        require(not np.any(term & trunc), "ambiguous episode ending")
        if self.last is None:
            require(steps[0] == 0, "first episode must start at step zero")
        else:
            i, step, closed = self.last
            require(
                (int(ids[0]) > i and steps[0] == 0)
                if closed
                else (int(ids[0]) == i and int(steps[0]) == step + 1),
                "invalid batch seam",
            )
        changed = ids[1:] != ids[:-1]
        require(
            np.all(ids[1:] >= ids[:-1]) and np.array_equal(changed, end[:-1]),
            "episode IDs must increase exactly at boundaries",
        )
        require(
            np.array_equal(steps[1:], np.where(changed, 0, steps[:-1].astype("int64") + 1)),
            "missing, duplicate or reordered step",
        )
        require(np.all(col("action_id") < col("action_count")), "action out of range")
        p, r = col("action_probability"), col("reward")
        require(
            np.all((p > 0) & (p <= 1)) and np.all(np.isfinite(r)), "invalid propensity or reward"
        )
        if "epoch" in self.spec.names:
            require(
                np.all(steps == 0) and np.all(term) and np.all(col("epoch") > 0),
                "invalid RL-studio bandit trace",
            )
        if "tokens" in self.spec.names:
            tokens, logs = batch.column("tokens"), batch.column("logprobs")
            n, m = tokens.value_lengths().to_numpy(), logs.value_lengths().to_numpy()
            require(
                np.all(m > 0) and np.all(n == m.astype("int64") + col("prompt_length")),
                "completion probabilities must align with tokens",
            )
            require(not tokens.flatten().null_count and not logs.flatten().null_count, "null token")
            lp = logs.flatten().to_numpy()
            require(np.all(np.isfinite(lp) & (lp <= 0)), "invalid completion log probability")
        self.rows += len(batch)
        self.episodes += int(end.sum())
        self.truncated += int(trunc.sum())
        self.last = int(ids[-1]), int(steps[-1]), bool(end[-1])
        self.lo, self.hi = min(self.lo, float(r.min())), max(self.hi, float(r.max()))

    def finish(self):
        require(self.last and self.last[2], "empty shard or unfinished episode")
        return dict(
            rows=self.rows,
            episodes=self.episodes,
            truncated=self.truncated,
            reward_min=self.lo,
            reward_max=self.hi,
        )
