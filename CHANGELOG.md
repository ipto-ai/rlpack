# Changelog

[Upcoming milestones](RELEASES.md)

## Unreleased

## [v0.1.0-alpha.2](https://github.com/ipto-ai/rlpack/releases/tag/v0.1.0-alpha.2) — 2026-12-29

- Added `network-listing` for verified rollouts with signed redistribution permission. Preview five fields locally or explicitly approve saving JSON for DMT CLI. Connected supplier API rollout is pending.
- Profiled token writes and compared adaptive grouping on shared and unique prompts in [PR #27](https://github.com/ipto-ai/rlpack/pull/27).

- Added a six-workload size comparison and links to the timing measurements, shared IPTO roadmap and adapter review.

Thanks to [Pybsama](https://github.com/Pybsama) for the token benchmarks, [Abhishek Krishna](https://github.com/abhicris) for merging them and [Dipankar Sarkar](https://github.com/dipankar) for the listing workflow and documentation.

## [v0.1.0-alpha.1](https://github.com/ipto-ai/rlpack/releases/tag/v0.1.0-alpha.1) — 2026-12-27

First experimental release. Introduces the signed, indexed RLPack shard, Zstandard 17 compression, Vortex decision and token storage, a dedicated reward stream, Arrow generation and processing, RL-studio import, Lance export, cross-split checks and direct mutual TLS delivery. Includes synthetic benchmarks. Keep originals: the alpha format may change.

Includes the RLD1 discrete decision codec, ID-indexed text banks, prompt reuse, shuffled worker partitions, discounted targets, GAE, one-step policy estimates, packed causal labels and [six executable examples](examples/README.md).
