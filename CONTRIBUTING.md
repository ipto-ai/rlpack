# Contribute

Maintainer: [Dipankar Sarkar](https://github.com/dipankar). Powered by [IPTO](https://www.ipto.ai).

Use Python 3.12 and `python -m pip install -e ".[test,lance]"`. Run `python -m pytest -q` and `ruff check --select E4,E7,E9,F .`. Pick a [milestone](RELEASES.md) and link the issue in your pull request.

Use synthetic or explicitly redistributable examples only. Never commit keys, private locations, user text or real customer traces. Changes to storage should include a round-trip test, an invalid-input test, a versioning note and measurements from `bench/run.py`. Report the workload, storage, CPU, memory and comparison settings, including regressions. See [security guidance](SECURITY.md).
