# Evidence required before broad integration

RLPack is an experimental delivery format. The measurements so far support further testing for discrete rollouts and repeated prompts. They do not establish general leadership. External adapter rollout and outreach remain on hold.

| Check | Evidence required | Current state |
|---|---|---|
| Fidelity | Exact typed reconstruction across compact and fallback paths, a portable signed fixture, independent reader and scalar RL reference agreement within 1e-9 | Python tests and ten RL-studio replays; independent decoder pending |
| Data delivery | Mismatched certificate, unauthorized redistribution, damage and interruption tests; independent receipt on two physical machines | Loopback tested; [field test](https://github.com/ipto-ai/rlpack/issues/1) pending |
| Size | At least 10% median savings against the smallest tuned baseline per advertised specialty, with identical rows and explicit verification overhead | Synthetic results vary; high-entropy transfers need more evidence |
| Operations | Five independent runs reporting median and p95 ingest, audit, projected scans, shuffled and random reads, peak memory and storage amplification | Local measurements; production throughput and independent replication pending |
| Representativeness | Three independently sourced, authorized workload families including variable trajectories and long-context completions. Check end-to-end training equivalence. | Synthetic fixtures and fictional RL-studio domains only |
| Lifecycle | Corrections, trusted key rotation, retention and an independent security review | [Open design work](https://github.com/ipto-ai/rlpack/issues/4) |

## Integration sequence once the evidence supports it

1. **Generation:** Gymnasium, Minari, RLDS, Ray RLlib and rollout workers. Map environment versions, terminal versus truncated transitions, action spaces, ownership and seeds. Reject lossy conversions. Continuous and multimodal spaces require a schema decision first.
2. **Training:** PyTorch, TorchRL, JAX, TRL, OpenRLHF and verl. Prove row, loss-mask, log-probability and reward alignment against a fixed training step. Measure GPU input stalls. Prevent attention across packed examples.
3. **Analysis:** Hugging Face Datasets, Polars, DuckDB, Ray Data, Lance and Vortex. Preserve the signed source reference on exports and verify projection equivalence. Arrow batches and local Lance file export already provide a starting point.
4. **Distribution:** DMT desktop, CLI, mobile and object stores. Preserve explicit approval, immutable receipts, replay protection, quotas and correction handling. Avoid exposing records through discovery or agent tools.

Each adapter should start with a public fixture and a loss report. Before contacting a project, check its contribution policy, existing feature requests and preferred channel. Share one reproducible comparison relevant to that project. Avoid bulk posts, unsolicited tags and performance claims beyond the measured workload.
