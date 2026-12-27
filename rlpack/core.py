"""RLPack v1: independent Vortex frames followed by an authenticated episode index."""

import hashlib
import io
import json
import os
import re
import struct
import tempfile
from bisect import bisect_left
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import vortex as vx
import zstandard as zstd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from . import decision, prefix
from .schema import TEXT, TOKENS, Quality, load_json, require, schema, strict_row

MAGIC = b"RLPACK01"
DOMAIN = b"ipto.rlpack.v1\x00"
LEVEL = 17
MAX_FRAME = 192 << 20
MAX_INDEX = 16 << 20
GROUP = 32768
OUTCOME = ["reward", "terminated", "truncated"]
HEX = re.compile("[a-f0-9]{64}")


def _new(path, data):
    with os.fdopen(
        os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600),
        "wb",
    ) as f:
        f.write(data)


def keygen(private, public):
    key = Ed25519PrivateKey.generate()
    require(not Path(public).exists(), "public key already exists")
    _new(private, key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    _new(
        public,
        key.public_key().public_bytes(ser.Encoding.PEM, ser.PublicFormat.SubjectPublicKeyInfo),
    )
    return {"vendor_key_sha256": fingerprint(key.public_key())}


def fingerprint(key):
    return hashlib.sha256(key.public_bytes_raw()).hexdigest()


@contextmanager
def destination(path):
    target = Path(path)
    require(not target.exists(), "refusing to overwrite output")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        name = Path(temp.name)
    try:
        yield name
        with name.open("r+b") as f:
            os.fsync(f.fileno())
        os.link(name, target)  # atomic publication, fails if target appeared in the meantime
    finally:
        name.unlink(missing_ok=True)


def metadata(info):
    labels = {"dataset", "vendor", "policy", "environment", "terms", "reward_spec"}
    keys = labels | {"seed", "split", "training", "redistribution", "tokenizer", "parent_sha256"}
    require(isinstance(info, dict) and labels <= info.keys() <= keys, "invalid provenance fields")
    for k in labels | ({"tokenizer"} & info.keys()):
        require(
            isinstance(info[k], str) and 0 < len(info[k].strip()) <= 1024,
            "missing provenance label",
        )
    require(info.get("split") in ("train", "validation", "test"), "invalid split")
    require(type(info.get("seed")) is int and 0 <= info["seed"] < 2**64, "invalid seed")
    require(
        type(info.get("training")) is bool and type(info.get("redistribution")) is bool,
        "explicit permission declarations required",
    )
    require(not info["training"] or info["split"] == "train", "cannot mark held-out data trainable")
    if "parent_sha256" in info:
        require(HEX.fullmatch(info["parent_sha256"]), "invalid parent dataset SHA-256")


def _json_batches(stream, info, spec, digest, group):
    rows, size, index = [], 0, 0
    while raw := stream.readline((4 << 20) + 1):
        require(len(raw) <= 4 << 20, "JSONL row exceeds 4 MiB")
        digest.update(raw)
        try:
            row = load_json(raw)
            require(isinstance(row, dict), "expected step object")
            if "epoch" in spec.names:
                require(
                    row.pop("format") == "ipto.trace.v1"
                    and row.pop("split") == info["split"] == "train"
                    and row.pop("policy") == info["policy"]
                    and type(row["seed"]) is int
                    and row.pop("seed") == info["seed"],
                    "trace provenance mismatch",
                )
                require(
                    not {"episode_id", "step", "truncated"}.intersection(row), "unexpected fields"
                )
                row.update(episode_id=index, step=0, truncated=False)
            strict_row(row, spec)
        except (KeyError, ValueError, TypeError, OverflowError) as e:
            raise ValueError(f"invalid record at line {index + 1}: {e}") from e
        rows.append(row)
        index += 1
        size += len(raw)
        if len(rows) >= group or size >= 16 << 20:
            yield pa.RecordBatch.from_pylist(rows, schema=spec)
            rows, size = [], 0
    if rows:
        yield pa.RecordBatch.from_pylist(rows, schema=spec)


def pack(source, output, private_key, info, *, studio=False, text=False, tokens=False, group=GROUP):
    """Stream JSONL; bind the byte-exact input digest to the vendor assertion."""
    digest = hashlib.sha256()
    with Path(source).open("rb") as stream:
        batches = _json_batches(
            stream, info, schema(studio=studio, text=text, tokens=tokens), digest, group
        )
        return write_batches(
            batches,
            output,
            private_key,
            info,
            studio=studio,
            text=text,
            tokens=tokens,
            group=group,
            _source=digest,
        )


def write_batches(
    batches,
    output,
    private_key,
    info,
    *,
    studio=False,
    text=False,
    tokens=False,
    group=GROUP,
    _source=None,
):
    """Direct generator API. Pass typed Arrow RecordBatches in episode/step order."""
    metadata(info)
    require(
        not tokens or ("tokenizer" in info and not studio), "token shards need tokenizer metadata"
    )
    require(not studio or info["split"] == "train", "studio traces must be training records")
    require(1 <= group <= 1 << 20, "invalid group size")
    key = ser.load_pem_private_key(Path(private_key).read_bytes(), password=None)
    require(isinstance(key, Ed25519PrivateKey), "expected Ed25519 signing key")
    spec = schema(studio=studio, text=text, tokens=tokens)
    quality, groups = Quality(spec), []
    index = dict(
        version=1,
        codec="vortex-zstd",
        level=LEVEL,
        provenance=info,
        vendor_key_sha256=fingerprint(key.public_key()),
        features=dict(studio=studio, text=text, tokens=tokens),
    )
    compressor = zstd.ZstdCompressor(level=LEVEL, write_checksum=True)
    with destination(output) as tmp:
        with tmp.open("wb") as f:
            for batch in batches:
                require(
                    isinstance(batch, pa.RecordBatch) and len(batch),
                    "expected nonempty RecordBatch",
                )
                for start in range(0, len(batch), group):
                    b = batch.slice(start, group)
                    require(b.nbytes <= 128 << 20, "split input batches below 128 MiB")
                    quality.add(b)
                    frames = []
                    for names in lanes(spec):
                        raw = None
                        if names == OUTCOME:
                            raw = encode_outcome(b)
                        elif "episode_id" in names:
                            raw = decision.encode(b)
                        elif "observation" in names:
                            raw = decision.text_bank(b)
                        if raw is None:
                            stream = io.BytesIO()
                            table = (
                                prefix.encode(b)
                                if "tokens" in names
                                else pa.Table.from_batches([b.select(names)])
                            )
                            vx.io.write_to(table, stream)
                            raw = stream.getbuffer()
                            if "tokens" in names:
                                logs = b.column("logprobs").flatten().to_numpy()
                                raw = (
                                    struct.pack("<I", len(raw))
                                    + raw.tobytes()
                                    + decision.planes(logs)
                                )
                        require(len(raw) <= MAX_FRAME, "Vortex frame too large")
                        encoded = compressor.compress(raw)
                        frames.append(
                            [f.tell(), len(encoded), len(raw), hashlib.sha256(encoded).hexdigest()]
                        )
                        f.write(encoded)
                    groups.append(
                        [b.column("episode_id")[0].as_py(), quality.last[0], len(b), frames]
                    )
                    require(len(groups) <= 200000, "too many row groups; seal smaller shards")
        index.update(quality=quality.finish(), groups=groups, bytes=tmp.stat().st_size)
        if _source is not None:
            index["source_sha256"] = _source.hexdigest()
        with tmp.open("ab") as f:
            raw = json.dumps(index, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            require(len(raw) <= MAX_INDEX, "index too large; seal smaller shards")
            f.write(raw + key.sign(DOMAIN + raw) + struct.pack("<I", len(raw)) + MAGIC)
    return summary(index)


def summary(index):
    return {k: v for k, v in index.items() if k != "groups"} | {
        "row_groups": len(index["groups"]),
        "frames": sum(len(g[3]) for g in index["groups"]),
    }


def encode_outcome(batch):
    # Arrow-compatible little-endian buffers. Repack sliced flags so padding never
    # includes the next episode's bits.
    r = batch.column("reward").to_numpy().astype("<f8", copy=False)
    return r.tobytes() + b"".join(
        np.packbits(batch.column(k).to_numpy(zero_copy_only=False), bitorder="little").tobytes()
        for k in OUTCOME[1:]
    )


def decode_outcome(buf, n):
    width = (n + 7) // 8
    require(len(buf) == 8 * n + 2 * width, "invalid outcome buffers")
    data = pa.py_buffer(buf)
    out = {"reward": pa.Array.from_buffers(pa.float64(), n, [None, data.slice(0, n * 8)])}
    for i, k in enumerate(OUTCOME[1:]):
        out[k] = pa.Array.from_buffers(pa.bool_(), n, [None, data.slice(n * 8 + i * width, width)])
    return out


def lanes(spec):
    cold = TEXT | TOKENS
    yield OUTCOME
    yield [n for n in spec.names if n not in cold and n not in OUTCOME]
    for fields in (TEXT, TOKENS):
        if set(fields) <= set(spec.names):
            yield list(fields)


def _index(f, public_key):
    key = ser.load_pem_public_key(Path(public_key).read_bytes())
    require(isinstance(key, Ed25519PublicKey), "expected vendor Ed25519 public key")
    end = f.seek(0, 2)
    require(end >= 76, "short shard")
    f.seek(-12, 2)
    size, magic = struct.unpack("<I8s", f.read(12))
    require(magic == MAGIC and 0 < size <= min(MAX_INDEX, end - 76), "invalid RLPack trailer")
    f.seek(end - 76 - size)
    raw = f.read(size)
    try:
        key.verify(f.read(64), DOMAIN + raw)
    except InvalidSignature as e:
        raise ValueError("vendor signature mismatch") from e
    idx = load_json(raw)
    require(
        idx["version"] == 1 and idx["vendor_key_sha256"] == fingerprint(key),
        "unsupported vendor index",
    )
    metadata(idx["provenance"])
    require(
        idx["codec"] == "vortex-zstd" and idx["level"] == LEVEL and idx["bytes"] == end - 76 - size,
        "payload size mismatch",
    )
    require(
        set(idx["features"]) == {"studio", "tokens", "text"}
        and all(type(v) is bool for v in idx["features"].values()),
        "invalid feature set",
    )
    require(
        not idx["features"]["tokens"]
        or ("tokenizer" in idx["provenance"] and not idx["features"]["studio"]),
        "invalid tokenizer",
    )
    require(
        not idx["features"]["studio"] or idx["provenance"]["split"] == "train",
        "invalid studio split",
    )
    return idx


class Reader:
    """Use as a context manager. Partial reads authenticate touched blocks only."""

    def __init__(self, path, vendor_key, *, training=False):
        self.f = Path(path).open("rb")
        try:
            self.index = _index(self.f, vendor_key)
            if training:
                require(self.index["provenance"]["training"], "training not permitted")
            self.compressed_bytes = self.decoded_bytes = 0
            self.schema = schema(**self.index["features"])
            groups = self.index["groups"]
            self.lanes = list(lanes(self.schema))
            offset, rows, last = 0, 0, 0
            for lo, hi, n, frames in groups:
                require(
                    last <= lo <= hi and 0 < n <= 1 << 20 and len(frames) == len(self.lanes),
                    "invalid row group",
                )
                rows += n
                last = hi
                for pos, length, raw, digest in frames:
                    require(
                        pos == offset
                        and 0 < length <= MAX_FRAME + (1 << 20)
                        and 0 < raw <= MAX_FRAME
                        and HEX.fullmatch(digest),
                        "invalid frame",
                    )
                    offset += length
            require(
                groups and rows == self.index["quality"]["rows"] and offset == self.index["bytes"],
                "incorrect index size",
            )
            self.ends = [g[1] for g in groups]
            self.row_ends = np.cumsum([g[2] for g in groups], dtype=np.int64)
        except BaseException:
            self.f.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.f.close()

    def _group(self, i, columns):
        arrays = {}
        _, _, n, frames = self.index["groups"][i]
        needed = set(columns)
        if needed.intersection(TEXT):
            needed.update(("observation_id", "action_id"))
        for names, (pos, length, raw, digest) in zip(self.lanes, frames, strict=True):
            projection = [k for k in names if k in needed]
            if not projection:
                continue
            self.f.seek(pos)
            data = self.f.read(length)
            require(hashlib.sha256(data).hexdigest() == digest, f"damaged frame at {pos}")
            require(zstd.frame_content_size(data) == raw, "incorrect frame size")
            buf = zstd.ZstdDecompressor(max_window_size=MAX_FRAME // 1024).decompress(
                data, max_output_size=raw, allow_extra_data=False
            )
            self.compressed_bytes += length
            self.decoded_bytes += len(buf)
            if names == OUTCOME:
                arrays.update(decode_outcome(buf, n))
                continue
            if "episode_id" in names and buf.startswith(decision.MAGIC):
                arrays.update(decision.decode(buf, n, self.index["features"]["studio"]))
                continue
            if "observation" in names and buf.startswith(decision.TEXT_MAGIC):
                decision.restore_text(buf, arrays)
                continue
            if "tokens" in names:
                size = struct.unpack_from("<I", buf)[0]
                require(4 + size < len(buf), "invalid token frame")
                logs = decision.unplanes(memoryview(buf)[4 + size :], "<f4")
                buf = memoryview(buf)[4 : 4 + size]
            source = io.BytesIO(buf)
            file = vx.open_readable(source)
            require(len(file) == n, "incorrect Vortex row count")
            if "tokens" in names:
                arrays.update(prefix.decode(file.to_arrow().read_all(), logs))
                continue
            spec = pa.schema([self.schema.field(k) for k in projection])
            table = file.to_arrow(projection=projection, schema=spec).read_all()
            require(len(table) == n and table.schema.equals(spec), "invalid Vortex columns")
            arrays.update(zip(projection, table.columns, strict=True))
        return pa.Table.from_arrays(
            [arrays[k] for k in columns], schema=pa.schema([self.schema.field(k) for k in columns])
        )

    def batches(self, columns=None, batch_size=GROUP):
        require(batch_size > 0, "positive batch size required")
        if columns is not None:
            require(columns and set(columns) <= set(self.schema.names), "unknown projection")
        for i in range(len(self.ends)):
            yield from self._group(i, columns or self.schema.names).to_batches(
                max_chunksize=batch_size
            )

    def take(self, indices, columns=None):
        """Gather shuffled step ordinals with replacement. Decode each touched group once."""
        names = columns or self.schema.names
        require(set(names) <= set(self.schema.names), "unknown projection")
        rows = np.asarray(indices)
        require(
            rows.ndim == 1
            and rows.size
            and rows.dtype.kind in "iu"
            and rows.min() >= 0
            and rows.max() < self.row_ends[-1],
            "invalid step indices",
        )
        rows = rows.astype(np.int64, copy=False)
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        groups = np.searchsorted(self.row_ends, sorted_rows, side="right")
        ids, starts = np.unique(groups, return_index=True)
        parts = []
        for i, start, stop in zip(ids, starts, [*starts[1:], len(rows)], strict=True):
            base = self.row_ends[i - 1] if i else 0
            parts.append(self._group(i, names).take(sorted_rows[start:stop] - base))
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(rows))
        return pa.concat_tables(parts).take(inverse)

    def episode(self, episode_id, columns=None):
        """Binary-search into the signed episode ranges, including cross-group episodes."""
        start = bisect_left(self.ends, episode_id)
        ids = []
        for i in range(start, len(self.ends)):
            if self.index["groups"][i][0] > episode_id:
                break
            ids.append(i)
        require(ids, "episode absent")
        names = columns or self.schema.names
        require(set(names) <= set(self.schema.names), "unknown projection")
        fields = list(dict.fromkeys(["episode_id", *names]))
        parts = []
        for i in ids:
            t = self._group(i, fields)
            parts.append(t.filter(pc.equal(t["episode_id"], pa.scalar(episode_id, pa.uint64()))))
        result = pa.concat_tables(parts)
        require(len(result), "episode absent")
        return result.select(names)

    def audit(self):
        quality = Quality(self.schema)
        for i, group in enumerate(self.index["groups"]):
            first, rows = None, 0
            for b in self._group(i, self.schema.names).to_batches():
                if first is None:
                    first = b.column("episode_id")[0].as_py()
                quality.add(b)
                rows += len(b)
            require(rows and group[:3] == [first, quality.last[0], rows], "incorrect episode index")
        require(quality.finish() == self.index["quality"], "incorrect quality summary")
        return summary(self.index)


def verify(path, vendor_key):
    with Reader(path, vendor_key) as reader:
        return reader.audit()
