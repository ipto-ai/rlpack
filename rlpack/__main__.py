"""CLI for portable RL deliveries. Never print observations, actions or keys."""

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

from .core import GROUP, Reader, destination, keygen, pack, verify
from .schema import load_json, require


def generate(args):
    return keygen(args.private, args.public)


def create(args):
    require(args.metadata.stat().st_size <= 65536, "metadata exceeds 64 KiB")
    report = pack(
        args.source,
        args.output,
        args.sign,
        load_json(args.metadata.read_bytes()),
        studio=args.studio,
        text=args.include_text,
        tokens=args.tokens,
        group=args.group,
    )
    return report | {"file_bytes": args.output.stat().st_size}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(args):
    with Reader(args.path, args.vendor_key, training=args.for_training) as reader:
        report = reader.audit()
        if args.source:
            require(report.get("source_sha256") == digest(args.source), "original input mismatch")
        reader.f.seek(0)
        sha = hashlib.file_digest(reader.f, "sha256").hexdigest()
        if args.sha256:
            require(sha == args.sha256, "delivery SHA-256 mismatch")
        return report | {"verified": True, "sha256": sha}


def network_listing(args):
    """Preview or save local supplier metadata. DMT CLI handles account access."""
    require(args.approve == (args.output is not None), "use --output and --approve together")
    try:
        report = verify(args.path, args.vendor_key)
    except Exception:
        # File and decoder errors can include paths or private input.
        raise ValueError("package verification failed; check the shard and vendor key") from None
    require(report["provenance"]["redistribution"] is True, "redistribution not permitted")
    rows = report["quality"]["rows"]
    require(type(rows) is int and rows > 0, "invalid step count")
    listing = {
        "name": "RLPack rollouts",
        "kind": "dataset",
        "modality": "trajectories",
        "volume": str(rows),
        "volume_unit": "steps",
    }
    if args.output is not None:
        try:
            with destination(args.output) as tmp:
                tmp.write_text(json.dumps(listing, indent=2) + "\n", encoding="utf-8")
        except OSError:
            raise ValueError(
                "cannot write listing; choose a new file in a writable folder"
            ) from None
    return listing


def check_set(args):
    """Disk-backed exact ID check. Repeats within a split are normal in RL."""
    db = sqlite3.connect("")
    try:
        db.execute("CREATE TABLE ids(id BLOB, split TEXT, PRIMARY KEY(id,split)) WITHOUT ROWID")
        seen = set()
        namespace = None
        rows = 0
        for path in args.paths:
            with Reader(path, args.vendor_key) as reader:
                report = reader.audit()
                info = report["provenance"]
                scope = (info["dataset"], info["environment"])
                require(
                    namespace is None or scope == namespace, "incomparable observation namespaces"
                )
                namespace = scope
                reader.f.seek(0)
                sha = hashlib.file_digest(reader.f, "sha256").digest()
                require(sha not in seen, "duplicate delivery")
                seen.add(sha)
                for b in reader.batches(["observation_id"]):
                    ids = b.column(0).unique().to_pylist()
                    db.executemany(
                        "INSERT OR IGNORE INTO ids VALUES (?,?)",
                        ((i.to_bytes(8, "big"), info["split"]) for i in ids),
                    )
                rows += report["quality"]["rows"]
        overlap = db.execute(
            "SELECT count(*) FROM (SELECT id FROM ids GROUP BY id HAVING count(*)>1)"
        ).fetchone()[0]
        require(not overlap, f"observation IDs that cross splits: {overlap}")
        return {
            "shards": len(seen),
            "rows": rows,
            "cross_split_ids": overlap,
            "observations": db.execute("SELECT count(*) FROM ids").fetchone()[0],
        }
    finally:
        db.close()


def studio_row(row, info):
    for k in ("episode_id", "step", "truncated"):
        del row[k]
    require(row["reward"] in (-1, 1), "unsupported bandit reward")
    row.update(
        format="ipto.trace.v1",
        reward=int(row["reward"]),
        **{k: info[k] for k in ("policy", "seed", "split")},
    )
    return row


def export(args):
    with Reader(args.path, args.vendor_key) as reader, destination(args.output) as tmp:
        report = reader.audit()
        if args.lance:
            from lance.file import LanceFileWriter

            with LanceFileWriter(str(tmp.resolve()), reader.schema, version="2.2") as writer:
                for b in reader.batches():
                    writer.write_batch(b)
        else:
            with tmp.open("wb") as out:
                for b in reader.batches(batch_size=1024):
                    for row in b.to_pylist():
                        if report["features"]["studio"]:
                            row = studio_row(row, report["provenance"])
                        out.write(
                            json.dumps(
                                row, sort_keys=True, ensure_ascii=False, separators=(",", ":")
                            ).encode()
                            + b"\n"
                        )
        result = {"rows": report["quality"]["rows"], "bytes": tmp.stat().st_size}
        if not args.lance and "source_sha256" in report:
            result["byte_exact_source"] = digest(tmp) == report["source_sha256"]
        return result


def parser():
    from . import peer

    cli = argparse.ArgumentParser(prog="rlpack", description="Signed RL rollouts, powered by IPTO")
    sub = cli.add_subparsers(required=True)
    gen = sub.add_parser("keygen", help="Create a private vendor signing key and public verifier")
    gen.add_argument("private", type=Path)
    gen.add_argument("public", type=Path)
    gen.set_defaults(handler=generate)
    make = sub.add_parser("pack", help="Seal validated JSONL as a compressed, signed shard")
    make.add_argument("source", type=Path)
    make.add_argument("output", type=Path)
    make.add_argument("--sign", type=Path, required=True)
    make.add_argument("--metadata", type=Path, required=True)
    make.add_argument(
        "--group", type=int, default=GROUP, help="Maximum steps per group (default 32768)"
    )
    make.add_argument("--studio", action="store_true", help="Import RL-studio ipto.trace.v1")
    make.add_argument(
        "--include-text", action="store_true", help="Allow observation and action text"
    )
    make.add_argument(
        "--tokens", action="store_true", help="Include token IDs, prompt lengths and logprobs"
    )
    make.set_defaults(handler=create)
    audit = sub.add_parser("verify", help="Authenticate every frame and recheck RL invariants")
    audit.add_argument("--source", type=Path, help="Check against the original JSONL")
    audit.add_argument("--sha256", help="Expected whole-file hash from the delivery agreement")
    audit.add_argument(
        "--for-training", action="store_true", help="Require declared training permission"
    )
    audit.set_defaults(handler=check)
    listing = sub.add_parser(
        "network-listing",
        allow_abbrev=False,
        help="Preview IPTO Network listing metadata locally after a full audit",
        description="Requires signed redistribution permission. Prints only the draft fields. "
        "No upload or account access.",
        epilog="Use dmt-cli network login and dmt-cli network matches separately. "
        "After reviewing the saved JSON, dmt-cli network draft FILE --confirm "
        "creates a supplier draft.",
    )
    listing.add_argument("--output", type=Path, help="Save the reviewed JSON to a new file")
    listing.add_argument(
        "--approve", action="store_true", help="Confirm authority to list and save with --output"
    )
    listing.set_defaults(handler=network_listing)
    compare = sub.add_parser(
        "check-set", help="Audit shards and reject observation IDs shared across splits"
    )
    compare.add_argument("paths", nargs="+", type=Path)
    compare.add_argument("--vendor-key", type=Path, required=True)
    compare.set_defaults(handler=check_set)
    output = sub.add_parser(
        "export", help="Verify and export JSONL or a Lance file for local replay"
    )
    for cmd in (audit, output, listing):
        cmd.add_argument("path", type=Path)
        cmd.add_argument("--vendor-key", type=Path, required=True)
    output.add_argument("output", type=Path)
    output.add_argument("--lance", action="store_true")
    output.set_defaults(handler=export)
    peer.register(sub)
    return cli


def main():
    args = parser().parse_args()
    try:
        print(json.dumps(args.handler(args), allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error": str(exc) or type(exc).__name__}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
