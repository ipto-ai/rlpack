# Evidence required before broad integration

RLPack is an experimental delivery format. The measurements so far support further testing for discrete rollouts and repeated prompts. They do not establish general leadership. External adapter rollout and outreach remain on hold.

[IPTO delivery tracker](https://github.com/ipto-ai/.github/issues/10) · [Readiness decision](https://github.com/ipto-ai/rlpack/issues/14) · [Shared roadmap](https://github.com/ipto-ai/.github/blob/main/ROADMAP.md)

| Check | Evidence required | Current state |
|---|---|---|
| Fidelity | Exact typed reconstruction across compact and fallback paths, a portable signed fixture, independent reader and scalar RL reference agreement within 1e-9 | Python tests and ten RL-studio replays; independent decoder pending |
| Data delivery | Mismatched certificate, unauthorized redistribution, damage and interruption tests; independent receipt on two physical machines | Loopback tested; [field test](https://github.com/ipto-ai/rlpack/issues/1) pending |
| Size | At least 10% median savings against the smallest tuned baseline per advertised specialty, with identical rows and explicit verification overhead | Synthetic results vary; high-entropy transfers need more evidence |
| Operations | Five independent runs reporting median and p95 ingest, audit, projected scans, shuffled and random reads, peak memory and storage amplification | Local measurements; production throughput and independent replication pending |
| Representativeness | Three independently sourced, authorized workload families including variable trajectories and long-context completions. Check end-to-end training equivalence. | Synthetic fixtures and fictional RL-studio domains only |
| Lifecycle | Corrections, trusted key rotation, retention and an independent security review | [Open design work](https://github.com/ipto-ai/rlpack/issues/4) |

### Evidence still needed

- **Format:** [cross-language decoder](https://github.com/ipto-ai/rlpack/issues/3), [published fixtures and compatibility rules](https://github.com/ipto-ai/rlpack/issues/10) and [training equivalence](https://github.com/ipto-ai/rlpack/issues/11).
- **Measurement:** [held-out distributions](https://github.com/ipto-ai/rlpack/issues/2), [five-run comparison](https://github.com/ipto-ai/rlpack/issues/6), [independent workloads](https://github.com/ipto-ai/rlpack/issues/12) and [accelerator input](https://github.com/ipto-ai/rlpack/issues/5).
- **Performance:** [dense rewards and wide actions](https://github.com/ipto-ai/rlpack/issues/7), [unique-prompt writes](https://github.com/ipto-ai/rlpack/issues/8) and [random episode reads](https://github.com/ipto-ai/rlpack/issues/9).
- **Distribution:** [two physical machines](https://github.com/ipto-ai/rlpack/issues/1), [corrections and key rotation](https://github.com/ipto-ai/rlpack/issues/4) and [independent review](https://github.com/ipto-ai/rlpack/issues/13).

## Integration sequence once the evidence supports it

1. **Generation:** [Gymnasium and Minari](https://github.com/ipto-ai/rlpack/issues/15), [RLDS](https://github.com/ipto-ai/rlpack/issues/16), [Ray RLlib and Ray Data](https://github.com/ipto-ai/rlpack/issues/17). Map environment versions, terminal versus truncated transitions, action spaces, ownership and seeds. Reject lossy conversions. Continuous and multimodal spaces require a schema decision first.
2. **Training:** [PyTorch and TorchRL](https://github.com/ipto-ai/rlpack/issues/18), [JAX](https://github.com/ipto-ai/rlpack/issues/19), [TRL](https://github.com/ipto-ai/rlpack/issues/20), [OpenRLHF and verl](https://github.com/ipto-ai/rlpack/issues/21). Prove row, loss-mask, log-probability and reward alignment against a fixed training step. Measure GPU input stalls. Prevent attention across packed examples.
3. **Analysis:** [Hugging Face Datasets](https://github.com/ipto-ai/rlpack/issues/22), [Polars and DuckDB](https://github.com/ipto-ai/rlpack/issues/23), [Lance and Vortex](https://github.com/ipto-ai/rlpack/issues/24). Preserve the signed source reference on exports and verify projection equivalence. Arrow batches and local Lance file export already provide a starting point.
4. **Distribution:** [DMT desktop](https://github.com/ipto-ai/dmt/issues/80), [CLI](https://github.com/ipto-ai/dmt-cli/issues/46), [mobile](https://github.com/ipto-ai/dmt-mobile/issues/65) and [object stores](https://github.com/ipto-ai/rlpack/issues/25). Preserve explicit approval, immutable receipts, replay protection, quotas and correction handling. Avoid exposing records through discovery or agent tools.

Each adapter should start with a public fixture and a loss report. Before [contacting a project](https://github.com/ipto-ai/rlpack/issues/26), check its contribution policy, existing feature requests and preferred channel. Share one reproducible comparison relevant to that project. Avoid bulk posts, unsolicited tags and performance claims beyond the measured workload.
