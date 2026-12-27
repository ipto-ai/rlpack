# RLPack v1 alpha

One immutable file represents one dataset namespace, environment, policy, seed, reward specification and split. A producer can stream Arrow batches from a rollout worker. Seal at completed episode boundaries, rotate files and assign disjoint observation IDs to disjoint cases. Episode IDs are local to a shard. For concurrent workers use separate shards. The writer never reopens a sealed file to append.

## Logical schema

Each step is a row. All fields are required and non-null within the selected schema. See [`schema.py`](../rlpack/schema.py). JSONL accepts at most 4 MiB per line and rejects duplicate keys and extra fields. For high throughput call `write_batches` with typed Arrow batches. Text and token features are opt-in. A metadata record is required; see [example](../examples/vendor.json).

| Column | Type | Rule |
|---|---|---|
| `episode_id`, `observation_id` | uint64 | Episode IDs increase across boundaries. Assign stable observation IDs across splits. |
| `step` | uint32 | Starts at zero; increments by one. |
| `action_id`, `action_count` | uint32 | Discrete action in `[0, action_count)`. |
| `action_probability` | float64 | Behavior policy propensity in `(0,1]`. |
| `reward` | float64 | Finite. Preserve the reward scale. |
| `terminated`, `truncated` | bool | Mutually exclusive. Exactly one on the last row of each episode. Keep truncation distinct for bootstrapping. |
| `observation`, `action` | optional pair of UTF-8 strings | Both require `--include-text`. |
| `tokens`, `prompt_length`, `logprobs` | optional list<uint32>, uint32, list<float32> | `--tokens` needs `tokenizer` in metadata. Store prompt followed by completion. One finite, nonpositive log probability per completion token. |
| `epoch`, `explored` | RL-studio uint32, bool | One-step `ipto.trace.v1` import; policy, split and seed must match. |

JSONL numeric input is normalized to these types, including float32 for token log probabilities. Compression preserves the typed values. No automatic precision reduction at read time. JSON field order, whitespace and decimal spelling may change on export. Direct Arrow input has no JSONL source digest. Set optional `parent_sha256` to track the upstream artifact.

## Wire layout

Little-endian. Contiguous frames in group order, then the exact UTF-8 JSON index, a 64-byte Ed25519 signature over `b"ipto.rlpack.v1\x00" + index_bytes`, a uint32 index length (maximum 16 MiB) and the eight ASCII bytes `RLPACK01`. The verifier uses an external public key. The index includes version, codec, level, feature flags, vendor public key SHA-256 (raw key), provenance, optional SHA-256 of input JSONL bytes, quality counts and reward range, payload `bytes` and `groups`. The writer sorts JSON keys and omits whitespace. Verify the exact serialized bytes before interpreting the index.

Each group is `[first_episode,last_episode,row_count,frames]`. Each frame is `[absolute_offset,compressed_bytes,decoded_bytes,sha256_hex]`. The digest covers the compressed bytes. No gaps or overlapping ranges. Every frame is a separate Zstandard level 17 stream with content size and checksum. Decoded frame limit 192 MiB. Fixed order:

1. **Outcomes:** `n` little-endian float64 rewards, followed by `ceil(n/8)` bytes each for termination and truncation, least-significant bit first, zero padded. Decoded buffers become Arrow arrays without copying.
2. **Decisions:** `RLD1` (below) or a complete [Vortex](https://docs.vortex.dev/) file containing the other required columns, plus any studio fields.
3. **Text** when present: when IDs determine strings exactly within this group, `RLT1` followed by the observation bank then action bank. For each bank, enumerate the corresponding distinct IDs in first-occurrence order. Store one uint32 byte length per distinct ID then concatenated UTF-8 bytes in that order. Otherwise use a Vortex file with both columns.
4. **Tokens** when present: uint32 byte length, then that many bytes of a Vortex file with a `prefix` list<uint32> bank in first-occurrence order padded with empty lists to `n` rows, `prefix_id` uint32 and `completion` list<uint32>. Append completion log probabilities in float32 byte planes, one value per completion token in row order. Concatenate `prefix[prefix_id]` with `completion` for a row. The bank resets per group. See [codec](../rlpack/prefix.py).

The reference implementation pins the Vortex writer and uses its default edition for general columns. A [Lance 2.2](https://lance.org/format/file/) file can be materialized for repeated local sampling. That export loses the signed envelope, including its provenance.

### RLD1 discrete policy encoding

`RLD1` is selected for groups with step indices below 4,096, at most 256 actions, and up to 16 distinct behavior probabilities where both codes fit one byte. See [reference codec](../rlpack/decision.py). Byte planes mean all low bytes, then all second bytes, continuing through the most significant byte.

- Header: `RLD1`, first step uint32, predictor length `k` uint16, action bit count `b` uint8, probability count `p` uint8.
- `k` uint8 modal actions indexed by step (lowest wins ties, zero for unseen steps), then `p` sorted float64 probabilities.
- `n` uint64 episode ID deltas in byte planes, starting from zero. Cumulative sums recover episode IDs. Begin at the header's first step, reset to zero on each later positive delta, otherwise increment.
- `n` bytes of `action_count - 1`, then `n` joint codes. The upper `8-b` bits index the probability table. XOR the lower `b` bits with the modal action for this step to recover the exact action ID.
- For studio data append `n` uint32 epochs in byte planes and the explored bitmap using outcome bit order. End with `n` uint64 observation IDs in byte planes.

## Cost model

The default group limit is 32,768 steps; the writer also breaks on input batch boundaries and about 16 MiB of JSONL input. Arrow groups are limited to 128 MiB before encoding. Pass smaller batches or `--group` for long contexts. Use large batches for compact delivery. Small groups pay more headers and signatures per byte. Readers load the index, binary search episode bounds, then authenticate and decompress only touched frames. Episode results can span groups and must fit in memory; use `batches()` for sequential scans. `Reader` uses a single file cursor: open one per worker. The writer and full audit hold a group plus compression, decoding and validation scratch space and the index. Worker memory grows with token counts. Keep local storage and RAM headroom.

`verify` audits every group and checks the signed quality summary. `check-set` uses temporary SQLite storage proportional to the number of distinct observation IDs. It rejects identical file bytes and IDs shared across splits in a single dataset and environment. Repeated observations within one split are allowed. Semantic near-duplicates and different identifiers for related subjects still need independent review.
