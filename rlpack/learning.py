"""Rollout operations over authenticated projections. All positions are shard-local."""

import numpy as np
import pyarrow as pa

from .schema import require


def _vector(values, n):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (n,) and np.isfinite(a).all(), "expected one finite value per step")
    return a


def _reverse_scan(delta, closed, discount, carry):
    """Segmented parallel prefix by doubling; never divide by a vanishing discount."""
    out = delta.copy()
    if not closed[-1]:
        out[-1] += discount * carry
    stride = 1
    valid = ~closed
    while stride < len(out) and discount and valid[:-stride].any():
        out[:-stride] += np.where(valid[:-stride], discount * out[stride:], 0.0)
        valid[:-stride] &= valid[stride:]
        discount *= discount
        stride *= 2
    return out


def targets(reader, *, gamma=0.99, values=None, gae_lambda=0.95, truncation_values=None):
    """Discounted returns and optional GAE, retaining continuation across group seams."""
    gamma, gae_lambda = float(gamma), float(gae_lambda)
    require(0 <= gamma <= 1 and 0 <= gae_lambda <= 1, "discount and lambda must be in [0,1]")
    n = int(reader.row_ends[-1])
    baseline = None if values is None else _vector(values, n)
    if truncation_values is not None:
        bootstrap = np.asarray(truncation_values, dtype="float64")
        require(bootstrap.shape in ((), (n,)) and np.isfinite(bootstrap).all(), "invalid bootstrap")
    results = {"return": np.empty(n)}
    if baseline is not None:
        results["advantage"] = np.empty(n)
    for i in reversed(range(len(reader.ends))):
        end = int(reader.row_ends[i])
        start = int(reader.row_ends[i - 1]) if i else 0
        table = reader._group(i, ["reward", "terminated", "truncated"])
        tr = table["truncated"].to_numpy()
        closed = table["terminated"].to_numpy() | tr
        require(end < n or closed[-1], "unfinished shard")
        adjusted = table["reward"].to_numpy().copy()
        if tr.any():
            require(
                truncation_values is not None, "explicit bootstrap required for truncated episodes"
            )
            adjusted[tr] += gamma * (bootstrap if bootstrap.ndim == 0 else bootstrap[start:end][tr])

        returns = results["return"]
        returns[start:end] = _reverse_scan(
            adjusted, closed, gamma, returns[end] if end < n else 0.0
        )
        if baseline is not None:
            delta = adjusted - baseline[start:end]
            following = baseline[start + 1 : min(end + 1, n)]
            delta[: len(following)] += gamma * np.where(closed[: len(following)], 0.0, following)
            advantages = results["advantage"]
            advantages[start:end] = _reverse_scan(
                delta, closed, gamma * gae_lambda, advantages[end] if end < n else 0.0
            )
    require(all(np.isfinite(a).all() for a in results.values()), "nonfinite learning target")
    return results


def bandit_estimates(reader, target_probabilities, *, clip=None):
    """IPS, self-normalized IPS and effective sample size for terminal one-step data."""
    n = int(reader.row_ends[-1])
    target = _vector(target_probabilities, n)
    require(((target >= 0) & (target <= 1)).all(), "invalid target probabilities")
    require(clip is None or (np.isfinite(clip) and clip > 0), "invalid weight cap")
    pos = clipped = 0
    mass = squares = weighted = largest = scale = 0.0
    for batch in reader.batches(["action_probability", "reward", "step", "terminated"]):
        require(
            not batch.column("step").to_numpy().any()
            and batch.column("terminated").to_numpy(zero_copy_only=False).all(),
            "bandit estimator requires terminal one-step episodes",
        )
        w = target[pos : pos + len(batch)] / batch.column("action_probability").to_numpy()
        pos += len(batch)
        largest = max(largest, float(w.max()))
        if clip is not None:
            clipped += int((w > clip).sum())
            w = np.minimum(w, clip)
        # Normalize before squaring. Effective sample size is scale-invariant.
        next_scale = max(scale, float(w.max()))
        if next_scale == 0:
            continue
        require(np.isfinite(largest), "nonfinite importance ratio")
        factor = scale / next_scale
        mass *= factor
        weighted *= factor
        squares *= factor * factor
        scale = next_scale
        w = w / scale
        weighted += float((w * batch.column("reward").to_numpy()).sum())
        mass += float(w.sum())
        squares += float((w * w).sum())
    require(
        mass > 0 and squares > 0 and np.isfinite([mass, squares, weighted, largest]).all(),
        "no usable weight mass or nonfinite estimates",
    )
    ips = (weighted / n) * scale
    require(np.isfinite(ips), "nonfinite IPS estimate")
    return {
        "ips": ips,
        "snips": weighted / mass,
        "effective_samples": min(float(n), (mass / squares) * mass),
        "max_raw_weight": largest,
        "clipped": clipped,
        "steps": pos,
    }


def minibatches(
    reader,
    batch_size,
    *,
    seed,
    epoch=0,
    rank=0,
    world_size=1,
    columns=None,
    drop_last=False,
    include_indices=False,
):
    """Shuffle groups and their rows deterministically; partition one permutation among workers."""
    require(reader.index["provenance"]["training"], "training not permitted")
    require(
        batch_size > 0 and 0 <= rank < world_size and min(seed, epoch) >= 0,
        "invalid sampler options",
    )
    names = columns or reader.schema.names
    require(set(names) <= set(reader.schema.names), "unknown projection")
    total = n = int(reader.row_ends[-1])
    origin = 0
    if drop_last:
        n -= n % (world_size * batch_size)
        # Rotate the cutoff uniformly over rows. Otherwise small groups are
        # disproportionately likely to disappear when they happen to be last.
        origin = int(np.random.default_rng([seed, epoch, 2]).integers(total))
    lo, hi = n * rank // world_size, n * (rank + 1) // world_size
    start_row = (origin + lo) % total
    stop_row = start_row + hi - lo
    ranges = [(start_row, min(total, stop_row))]
    if stop_row > total:
        ranges.append((0, stop_row - total))
    offset = pending = 0
    parts = []
    for i in np.random.default_rng([seed, epoch]).permutation(len(reader.ends)):
        size = reader.index["groups"][i][2]
        slices = [
            slice(max(0, a - offset), min(size, z - offset))
            for a, z in ranges
            if a < offset + size and z > offset and a < z
        ]
        offset += size
        if not slices:
            continue
        group = reader._group(i, names)
        if include_indices:
            group = group.append_column(
                "__row__", pa.array(np.arange(size) + reader.row_ends[i] - size)
            )
        shuffled = np.random.default_rng([seed, epoch, int(i), 1]).permutation(size)
        order = np.concatenate([shuffled[s] for s in slices])
        for start in range(0, len(order), batch_size):
            chunk = group.take(order[start : start + batch_size])
            count = min(batch_size - pending, len(chunk))
            parts.append(chunk.slice(0, count))
            pending += count
            if pending == batch_size:
                yield pa.concat_tables(parts).combine_chunks()
                rest = chunk.slice(count)
                parts = [rest] if len(rest) else []
                pending = len(rest)
    if parts and not drop_last:
        yield pa.concat_tables(parts).combine_chunks()


def causal_tokens(batch):
    """Create packed next-token examples. Use cu_seqlens for block-diagonal attention."""

    def col(name):
        c = batch.column(name)
        return c.combine_chunks() if isinstance(c, pa.ChunkedArray) else c

    tokens = col("tokens")
    lengths = tokens.value_lengths().to_numpy().astype("int64")
    prompts = col("prompt_length").to_numpy()
    require(
        len(tokens) and np.all((prompts > 0) & (prompts < lengths)),
        "expected prompts and completions",
    )
    flat = tokens.flatten().to_numpy()
    offsets = np.insert(np.cumsum(lengths - 1), 0, 0)
    require(offsets[-1] < 2**31, "packed batch too large")
    rows = np.repeat(np.arange(len(lengths)), lengths - 1)
    positions = np.arange(len(rows)) - offsets[rows]
    source = np.arange(len(rows)) + rows
    mask = positions + 1 >= prompts[rows]
    logs = col("logprobs").flatten().to_numpy()
    require(
        np.array_equal(col("logprobs").value_lengths().to_numpy(), lengths - prompts),
        "invalid completion lengths",
    )
    return {
        "input_ids": flat[source],
        "labels": np.where(mask, flat[source + 1].astype("int64"), -100),
        "position_ids": positions.astype("int32"),
        "cu_seqlens": offsets.astype("int32"),
        "completion_logprobs": logs,
    }
