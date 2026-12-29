# RLPack

**1,048,576 reinforcement learning decisions in a 2.34 MB signed file.** On this synthetic rollout, RLPack used **36.8% fewer bytes than Vortex** and **16.6% fewer than Parquet with Zstd 17**. Verifying the signature and checking every record took 0.126 seconds on the test machine.

[IPTO](https://www.ipto.ai) built RLPack so a lab can verify the vendor’s signature, check the stated permissions and replay decisions before training. **All ten fictional [RL-studio traces](bench/studio.json) replayed byte for byte.** One finance trace went from 97,601 bytes of JSONL to 1,796 bytes signed.

## File sizes by workload

| Synthetic workload (steps) | Signed RLPack | Vortex | Lance 2.2 | Arrow IPC Zstd | Parquet Zstd 17 | JSONL Zstd 17 |
|---|---:|---:|---:|---:|---:|---:|
| Decisions (1,048,576) | **2.340** | 3.705 | 4.110 | 2.956 | 2.806 | 7.500 |
| Shared prompts (16,384) | **2.860** | 6.027 | 6.626 | 4.379 | 4.137 | 5.701 |
| Unique prompts (16,384) | **6.078** | 6.178 | 6.753 | 7.374 | 7.160 | 9.632 |
| Repeated grid actions (98,304) | **0.120** | 0.347 | 0.394 | 0.261 | 0.335 | 0.569 |
| Many possible actions, occasional rewards (98,304) | **1.985** | 1.997 | 2.101 | 2.065 | 2.642 | 2.930 |
| Many possible actions, frequent rewards (98,304) | 2.733 | **2.688** | 2.869 | 2.813 | 3.569 | 3.677 |

Sizes in decimal MB on Windows. Each format stores the same records. RLPack’s totals also include the signed index and source information. [See how we measured file size, write time and episode reads](bench/README.md).

**Generating multiple answers to the same prompt?** RLPack stores that prompt once per group and keeps each answer’s tokens, probabilities and reward. On the shared-prompt workload this used **52.5% fewer bytes than Vortex**.

[Try six examples](examples/README.md) · [Download v0.1.0-alpha.2 and the signed sample](https://github.com/ipto-ai/rlpack/releases/tag/v0.1.0-alpha.2) · [Peer transfer](docs/transfer.md) · [Trust model](SECURITY.md) · [IPTO roadmap](https://github.com/ipto-ai/.github/blob/main/ROADMAP.md) · [Open work](docs/readiness.md)

## What a lab can do with one file

- **Verify a delivery.** Check the vendor signature, compare the file with an agreed digest and confirm the declared training permission.
- **Inspect the results.** Sum rewards without loading prompt text, or look up one episode by ID to see the decisions that led to an outcome.
- **Prepare training batches.** Shuffle steps across workers, compute discounted returns or export a local Lance file for repeated sampling.

The [file format](docs/format.md) combines specialized decision and reward encodings with Vortex and Zstandard level 17 by default.

![Verified RL-studio finance trace: 432 decisions, 97,601 bytes of JSONL, 1,796 bytes packaged, exact replay](docs/replay.png)

## Five experiments in one command

```sh
python -m pip install -e .
python examples/showcase.py
```

Walk through [warehouse returns and distributed sampling, shared-prompt training, off-policy evaluation, rejected deliveries and streaming generation](examples/README.md). Try `python examples/loopback.py --approve` for a separate two-peer transfer on one machine.

## Run a local delivery

Use Python 3.12 in a virtual environment and a private working directory outside any synced folder. From a checkout:

```sh
python -m pip install -e ".[lance]"
rlpack keygen private.pem vendor.pem
rlpack pack examples/steps.jsonl run.rlpack --metadata examples/vendor.json --sign private.pem
rlpack verify run.rlpack --vendor-key vendor.pem --source examples/steps.jsonl --for-training
rlpack export run.rlpack replay.jsonl --vendor-key vendor.pem
rlpack export run.rlpack replay.lance --lance --vendor-key vendor.pem
```

The [wheel](https://github.com/ipto-ai/rlpack/releases/tag/v0.1.0-alpha.2) also installs the CLI and Python API. Install `pylance>=15` for optional Lance export. Keep `private.pem` private. These example permissions apply only to the fictional fixture. For real data, document the grant, policy revision, environment, reward definition, split, seed and upstream fingerprint in your [metadata](examples/vendor.json). Set `training` and `redistribution` independently. Review the original agreement.

## Prepare an IPTO Network listing

Use a trusted vendor public key and check the original grant. `network-listing` audits the signature, every frame and the rollout structure locally. It requires signed `redistribution: true` even for a preview. Training permission is independent. You must also have authority to list the dataset.

```sh
rlpack network-listing run.rlpack --vendor-key vendor.pem
```

For `examples/steps.jsonl` the entire preview is:

```json
{"name":"RLPack rollouts","kind":"dataset","modality":"trajectories","volume":"3","volume_unit":"steps"}
```

Only the step count varies. The listing excludes paths, vendor and dataset labels, fingerprints, terms, traces, text and rewards. If you’ve reviewed these fields and have permission, save a new file in a private folder:

```sh
rlpack network-listing run.rlpack --vendor-key vendor.pem --output listing.json --approve
```

RLPack repeats verification, refuses to overwrite an existing file and makes no network request. With a [DMT CLI](https://github.com/ipto-ai/dmt-cli) version that supports `network`, run `dmt-cli network draft listing.json` to preview the saved JSON locally. Check that `sent` is `false` and the five fields match your review.

Local preview works now. Connected supplier API rollout is pending. Once enabled, follow the login command’s browser instructions with your supplier account or invite. Check your organization and matches:

```sh
dmt-cli network login
dmt-cli network me
dmt-cli network matches
```

Only if you want to send the reviewed metadata to your supplier organization, run `dmt-cli network draft listing.json --confirm`. Pass only `listing.json`. Keep the package, keys and audit report private. Complete the rights and privacy review on the supplier website before submitting. Creating a draft grants no access to the rollout. DMT CLI manages credentials separately.

## Protected peer transfer

Each endpoint has a separate identity. Exchange public certificates and the vendor public key over an independently authenticated channel. Example on one machine:

```sh
rlpack peer-init owner
rlpack peer-init reader
rlpack send run.rlpack --identity owner --peer-cert reader/cert.pem --vendor-key vendor.pem --approve
```

In a second terminal:

```sh
rlpack receive copy.rlpack --host 127.0.0.1 --identity reader --peer-cert owner/cert.pem --vendor-key vendor.pem
```

The sender approves one file for one pinned peer. Both endpoints authenticate with TLS 1.3. The receiver verifies the transfer digest, vendor signature, frame hashes and RL structure before publishing a new file. Use `--sha256` to bind the receipt to a specific agreed delivery. [Two-machine setup, size limits and interrupted transfers](docs/transfer.md).

## Process a rollout

```python
from rlpack import Reader

with Reader("run.rlpack", "vendor.pem", training=True) as run:
    report = run.audit()  # verify the complete delivery once
    episode = run.episode(1)
    sample = run.take([2, 0, 2], columns=["action_id", "reward"])
    for batch in run.batches(["reward", "terminated", "truncated"]):
        print(batch.num_rows)
```

For parallel generation, use one writer per worker with `write_batches(batches, output, private_key, info)` and Arrow `RecordBatch` inputs matching `rlpack.schema()`. Seal each shard at an episode boundary. Keep signing keys at a controlled publishing step. [See the generator](bench/run.py) and [field definitions](docs/format.md). For token batches use `schema(tokens=True)`, `write_batches(..., tokens=True)` and specify the tokenizer revision. JSONL ingestion requires `--tokens` or `--include-text` to admit those fields.

Before combining train and evaluation shards, run `rlpack check-set train.rlpack test.rlpack --vendor-key vendor.pem`. It rejects identical deliveries and shared observation IDs across splits within one dataset and environment. Check related subjects and near-duplicates separately.

## Reproduce the finance replay

With [RL-studio](https://github.com/ipto-ai/RL-studio) installed and its fictional `examples/finance.csv` copied locally:

```sh
rl-studio trace finance.csv --allow-training --out finance.jsonl
rlpack pack finance.jsonl finance.rlpack --studio --sign private.pem --metadata examples/studio.json
rlpack verify finance.rlpack --vendor-key vendor.pem --source finance.jsonl
rlpack export finance.rlpack decisions.jsonl --vendor-key vendor.pem
rl-studio replay finance.csv --allow-training --trace decisions.jsonl
```

The 432-decision finance exercise reproduced the original JSONL byte for byte. Other producers may use different numeric spelling or whitespace. `export` reports whether the bytes match. [DMT CLI](https://github.com/ipto-ai/dmt-cli) can independently fingerprint shards within its 64 MiB limit. This project is a standalone CLI and library. Desktop and mobile approvals are unchanged.

## Scope

Experimental, discrete-action step schema. No automatic sales, relay, NAT traversal, key revocation or encrypted storage at rest. Protect unencrypted data and keys. A signature ties bytes and assertions to the trusted key; check identity, consent, labeling, training rights and model impact independently. Keep originals as the format evolves. [Security](SECURITY.md) · [Contribute](CONTRIBUTING.md) · [MIT](LICENSE)

Maintainer: [Dipankar Sarkar](https://github.com/dipankar).
