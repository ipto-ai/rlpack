# Is a specialized rollout format worth it?

RLPack stored 1,048,576 decisions in 2.34 MB, including the signature and provenance. The tests below measure how many bytes a lab downloads, how long verification takes and how much data a reader loads to retrieve one episode. [Raw results](optimized.json) · [Initial Vortex-based prototype](windows.json) · [Benchmark](run.py) · [Format](../docs/format.md)

## Same logical rows, different encodings

Total file sizes in decimal MB, including RLPack's signature and metadata. Other files have the same logical step columns without a signed delivery record. Parquet appears only as a comparison in this benchmark.

| Format | 1,048,576 decisions | 16,384 repeated-prompt steps | 16,384 unique-prompt steps |
|---|---:|---:|---:|
| JSONL | 168.770 | 25.977 | 26.228 |
| JSONL gzip 6 | 9.084 | 11.015 | 11.202 |
| JSONL Zstd 17 | 7.500 | 5.701 | 9.632 |
| Arrow IPC Zstd | 2.956 | 4.379 | 7.374 |
| Parquet Snappy | 3.388 | 7.375 | 7.533 |
| Parquet Zstd 17 | 2.806 | 4.137 | 7.160 |
| Lance 2.2 | 4.110 | 6.626 | 6.753 |
| Vortex default | 3.705 | 6.027 | 6.178 |
| Earlier RLPack prototype | 2.637 | 2.873 | 6.117 |
| **RLPack v1 alpha** | **2.340** | **2.860** | **6.078** |

For decisions, RLPack used 2.23 bytes per step and 16.6% less space than Parquet Zstd 17. Repeated prompts saved 31% against that baseline; unique prompts saved 15%. With unique prompts the signed file was 1.6% smaller than native Vortex. Writing it took 1.505 seconds for RLPack and 0.026 seconds for Vortex.

## Processing and read amplification

On the million-step input, writing from Arrow took 0.539 s, including validation, compression, signing and file sync. A full independent audit took 0.126 s. The median warm reward sum took 5.73 ms for RLPack, 4.09 ms for Vortex, 2.73 ms for Arrow IPC and 9.60 ms for Parquet Zstd 17. Native Vortex wrote in 0.052 s. For projected RLPack reads the signature and only the relevant frames were checked. A reward scan avoids Vortex decoding entirely.

One indexed 16-step episode in the million-step file read 72,882 compressed frame bytes and expanded 860,204 bytes, plus the index. The repeated-prompt file fits in one default group. Retrieving one complete episode there reads almost the whole file. The same workload with different `group=` values in `write_batches` gave:

| Maximum steps per group | File bytes | Frame bytes read for episode 512 | Frame bytes after Zstd |
|---:|---:|---:|---:|
| 1,024 | 3,649,999 | 227,828 | 279,356 |
| 4,096 | 3,024,779 | 755,679 | 950,972 |
| 32,768 | 2,860,039 | 2,859,114 | 3,646,116 |

Frame sizes exclude reconstructed token arrays and other working memory. For shuffled minibatches, `Reader.take()` groups requested rows, decodes each touched group once, and restores caller order, including repeats. Use `rlpack export --lance` if training repeatedly samples individual long contexts from many groups.

## Variable-length trajectories

A [second benchmark](workloads.py) checks three other 98,304-step distributions. All passed exact reconstruction and audit. It times 100 warm episode requests per workload. RLPack looks up the episode and verifies touched frames. Baselines receive exact row offsets, so this comparison favors those readers. [Raw timings and memory details](workloads.json).

| Workload | Signed bytes | Size vs default Vortex | Episode p50 / p95 |
|---|---:|---:|---:|
| Repeated discrete grid actions | 120,024 | 65.4% smaller | 2.99 / 3.93 ms |
| Wide actions, sparse rewards | 1,985,165 | 0.6% smaller | 3.60 / 3.81 ms |
| Wide actions, dense rewards | 2,733,402 | 1.7% larger | 4.75 / 5.73 ms |

On these three workloads, writing a signed file took 6–17 times as long as writing native Vortex. Looking up and verifying one episode took 10–14 times as long at the median as reading an already located episode in Vortex. RLPack decompresses the groups that contain the requested steps. The [group size experiment](#processing-and-read-amplification) shows how to reduce the bytes each request reads.

## Generation and replay

The [streaming test](stream.py) generates uniform random actions in 32,768-row batches. Comparing [1,048,576 steps](stream-1m.json) and [16,777,216 steps](stream-16m.json) in fresh Windows processes, peak working set through generation, audit and shuffled loading rose from 95.65 to 95.89 MB. The larger shard measured 40.70 MB. Generation took 9.50 s, audit 1.47 s and shuffle 2.39 s. Computing full-length returns and GAE with zero baselines took 0.68 s and raised the process peak to 495 MB. These are cumulative process peaks including the interpreter and loaded libraries.

[RL-studio](https://github.com/ipto-ai/RL-studio/tree/cc92d6b30f855046454b11c4a10e1105afaa0211) generated ten policy traces across five fictional domains with and without text. All [ten reconstructed inputs](studio.json) replayed byte for byte. Finance with text compressed from 204,275 bytes to 5,094 bytes including the signature (6,027 bytes for plain Zstd 17). Without text it went from 97,601 to 1,796 bytes (1,874 for Zstd 17). These examples use a real policy implementation on fictional cases.

## Where does token writing spend its time?

The [token writer profile](token_writer.py) uses the two 16,384-step inputs
from `run.py`. The trial samples the first 1,024 prompts. If all are distinct,
it writes groups of 1,024. Otherwise it keeps the default limit of 32,768.
Both use the existing v1 writer and Zstd level 17. Selection time is included.

| Prompts | Group limit | File bytes | Median steps/s | Write ms (median / p95 / max) | Peak MiB |
|---|---:|---:|---:|---:|---:|
| Shared, default | 32,768 | 2,860,039 | 48,761 | 336 / 382 / 407 | 255.5 |
| Shared, trial | 32,768 | 2,860,039 | 49,876 | 328 / 390 / 392 | 255.0 |
| Unique, default | 32,768 | 6,077,540 | 26,080 | 628 / 706 / 734 | 290.1 |
| Unique, trial | 1,024 | 6,118,310 | 51,129 | 320 / 398 / 693 | 183.0 |

On unique prompts, the median time in Zstd fell from 586 to 243 ms.
Vortex encoding rose from 11 to 36 ms. The file grew by 0.67%.
Repeated prompts benefit from a larger shared dictionary. Treat the small
timing difference on shared prompts as noise. A distinct first group can
also miss later repetition, so the trial leaves the library default alone.

The [80 samples](token-writer.json) come from 20 rounds on an Apple M1 Max
with 64 GiB RAM, macOS, an internal APFS SSD and Python 3.12.16. Other tests
ran on the same machine. Each round ran these commands in separate processes,
reversing the order on alternate rounds. Install the Lance extra and, on
Windows, psutil. Run from the repository root.

```sh
python -m bench.token_writer
python -m bench.token_writer --adaptive
python -m bench.token_writer --unique
python -m bench.token_writer --unique --adaptive
```

P95 uses nearest rank. Peak is the maximum process high-water mark through
the write, including imports and data generation. Runs above 512 MiB fail
the budget check. The timer covers the whole write, with separate wall times
for prefix construction, float32 probability planes, Vortex, Zstd and file
sync. The remainder includes validation, framing and other I/O. Outside the
timer, every decoded row and the bytes of the packed training arrays are
checked, including sequence boundaries, masked labels and log probabilities.

## Reproduce

```sh
python -m pip install -e ".[lance]"
python bench/run.py --output local.json
python bench/workloads.py --output variable.json
python -m pip install psutil
python bench/stream.py --groups 32
python bench/stream.py --groups 512
python bench/studio.py rl-studio ../RL-studio/examples
```

Windows x86-64, Intel Core i7-8850H, Python 3.12.16. Versions are in the results file. Synthetic data, NumPy seed 42, 16-step episodes, eight actions and epsilon 0.2. The decision workload has sparse ±1 terminal rewards. The repeated-prompt workload adds 96-token prompts drawn cyclically from 256 templates, 32 random completion tokens and float32 log probabilities. The unique workload uses independently generated prompts and dense float64 normal rewards. Token vocabulary size is 50,000.

All columnar writers start from the same Arrow table. JSONL compression timings exclude JSON serialization. Stock defaults except specified versions/codecs. Exact Arrow equality is checked for all RLPack rows and a selected episode. The projected reward sums are validated for each columnar file. One timed write per format; three timed open-and-sum passes after one warm-up. Timings include runtime and file cache effects. This is one local machine, synthetic distributions and single-process I/O; it does not measure network throughput, concurrent GPU training, cold storage, real vendor corpora or peak memory. [Contribute more distributions](https://github.com/ipto-ai/rlpack/issues/2).
