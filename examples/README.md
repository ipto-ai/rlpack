# Six runnable RLPack examples

Run from the checkout in a Python 3.12 virtual environment. The programs create temporary keys, sign and verify fictional data, assert the expected results and remove the temporary files. The first five examples run entirely offline. The sixth uses a local TCP socket.

```sh
python -m pip install -e .
python examples/showcase.py
python examples/loopback.py --approve
```

## 1. A warehouse agent runs out of time

`python examples/showcase.py warehouse`

A three-step delivery earns one point on completion. A second episode stops at a time limit. At discount 0.9 the first episode's returns are `[0.81, 0.9, 1]`. The unfinished delivery has an estimated continuation value of 0.5, yielding `[0.405, 0.45]`. The example forces an episode across storage groups, computes generalized advantage estimates (GAE) and verifies two workers cover all five steps exactly once.

`targets` requires an explicit bootstrap for truncations. Supply a scalar or a shard-length vector with the value of the final next state at each truncated step. Terminal states always bootstrap with zero. The optional `values` vector holds current-state predictions. Outputs are shard-length float64 arrays. Smaller shards reduce peak memory.

```python
from rlpack import Reader, minibatches, targets

with Reader("run.rlpack", "vendor.pem", training=True) as r:
    r.audit()
    y = targets(r, gamma=0.9, truncation_values=0.5)
    for batch in minibatches(r, 128, seed=42, epoch=1, include_indices=True):
        aligned = y["return"][batch["__row__"].to_numpy()]
```

Every rank must use the same seed, epoch, batch size and world size. Group-local shuffling improves locality; rows from the same group can remain correlated. With `drop_last=False` ranks can have unequal batch counts. For synchronized updates use `drop_last=True`: the sampler rotates the cutoff over rows and keeps equal full batches on every rank.

## 2. Two completions share a prompt

`python examples/showcase.py completions`

Compare two suffixes for one prompt. The example gathers them in reverse order, centers their rewards and builds next-token targets. `-100` masks predictions inside the prompt. Packed sequence boundaries are `[0, 5, 9]`; the last token of one example never predicts the next prompt. Pass `cu_seqlens` to an attention implementation that enforces these boundaries. `causal_tokens` requires nonempty prompts and completions and returns already shifted labels. `completion_logprobs` aligns with unmasked labels only.

## 3. Estimate a different policy's reward

`python examples/showcase.py policy`

The 256 balanced one-step observations have a logged mean reward of 0.5. A proposed policy chooses the rewarding action with probability 0.75. Inverse propensity scoring (IPS) and self-normalized IPS both give 0.75. Effective sample size falls to 204.8. This controlled example illustrates the importance-weight calculation. Use reliable logged propensities and ensure the logging policy covers every action the candidate could take. Clipping can reduce variance and introduce bias. These estimates do not support multi-step trajectories.

## 4. Refuse a bad delivery

`python examples/showcase.py rejection`

The lab catches an observation ID in both train and test, blocks training on an evaluation-only grant and detects one changed byte. This checks exact ID overlap within a shared namespace. It cannot identify paraphrases or verify consent.

## 5. Stream a generator into one shard

`python examples/showcase.py generator`

Generate 65,536 decisions across 4,096 episodes directly as Arrow batches. Read a shuffled selection including a repeated index. For a larger version, see the [16.8-million-step test](../bench/stream.py).

## 6. Verify a protected delivery

`python examples/loopback.py --approve`

Two ephemeral identities establish mutual TLS on loopback. The receiver pins the expected SHA-256, verifies the vendor's signature and checks all rows before publishing a new path. The program checks that both endpoints saw identical bytes. For physical machines see the [transfer guide](../docs/transfer.md).

**More examples:** [five RL-studio domains with and without observation text](../bench/studio.json), [JSONL input](steps.jsonl), [signing metadata](vendor.json), [training code](showcase.py) and [transfer code](loopback.py).
