"""Run the actual RL-studio generator and replay checker against fictional source cases."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import zstandard as zstd
from rlpack import pack, verify
from rlpack.__main__ import export
from rlpack.core import keygen


def exercise(cli, cases, root, name, text):
    info = json.loads((Path(__file__).parents[1] / "examples/studio.json").read_bytes())
    info.update(dataset="fictional-" + name, environment="RL-studio " + name + " exercise")
    base = [str(cases / (name + ".csv")), "--allow-training"]
    if text:
        base.append("--include-text")
    trace = root / "trace"
    run = json.loads(subprocess.check_output([cli, "trace", *base, "--out", str(trace)]))
    key, pub = root / "key", root / "pub"
    keygen(key, pub)
    path = root / "data"
    pack(trace, path, key, info, studio=True, text=text)
    report = verify(path, pub)
    assert report["source_sha256"] == run["delivery"]["hash"]
    restored = root / "out"
    result = export(SimpleNamespace(path=path, vendor_key=pub, output=restored, lance=False))
    assert result["byte_exact_source"]
    replay = json.loads(subprocess.check_output([cli, "replay", *base, "--trace", str(restored)]))
    assert replay["matches"]
    return dict(
        domain=name,
        text=text,
        steps=run["decisions"],
        replay=True,
        jsonl=trace.stat().st_size,
        rlpack=path.stat().st_size,
        zstd17=len(zstd.ZstdCompressor(level=17).compress(trace.read_bytes())),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cli")
    parser.add_argument("examples", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs = []
    for domain in ["creative", "engineering", "finance", "medical", "organization"]:
        for text in [False, True]:
            with tempfile.TemporaryDirectory() as d:
                runs.append(exercise(args.cli, args.examples, Path(d), domain, text))
    raw = json.dumps(runs, indent=2)
    print(raw)
    if args.output:
        args.output.write_text(raw + "\n", encoding="utf8")
