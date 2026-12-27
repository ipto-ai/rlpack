"""A compact path for discrete policies. Wide or continuous alphabets use Vortex."""

import struct

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .schema import require

MAGIC = b"RLD1"
HEADER = struct.Struct("<4sIHBB")
TEXT_MAGIC = b"RLT1"


def text_bank(batch):
    """Use IDs already on disk as dictionary indices only when mapping is exact."""
    sections = [TEXT_MAGIC]
    for name in ("observation", "action"):
        ids = batch.column(name + "_id")
        codes = pc.dictionary_encode(ids)
        first = pc.index_in(codes.dictionary, value_set=ids)
        values = batch.column(name)
        bank = pc.take(values, first)
        if not pc.take(bank, codes.indices).equals(values):
            return None
        lengths = pc.binary_length(bank).to_numpy()
        sections.extend([lengths.tobytes(), bank.buffers()[2].to_pybytes()])
    return b"".join(sections)


def restore_text(buf, arrays):
    pos = len(TEXT_MAGIC)
    for name in ("observation", "action"):
        ids = arrays[name + "_id"]
        if isinstance(ids, pa.ChunkedArray):
            ids = ids.combine_chunks()
        codes = pc.dictionary_encode(ids)
        n = len(codes.dictionary)
        lengths = np.frombuffer(buf, dtype="<u4", count=n, offset=pos)
        pos += 4 * n
        require(int(lengths.sum()) <= len(buf) - pos, "invalid text bank size")
        expanded = lengths[codes.indices.to_numpy()].sum()
        require(expanded <= 128 << 20, "expanded text exceeds 128 MiB")
        offsets = np.insert(lengths.cumsum(dtype="int32"), 0, 0)
        size = int(offsets[-1])
        bank = pa.Array.from_buffers(
            pa.string(), n, [None, pa.py_buffer(offsets), pa.py_buffer(buf).slice(pos, size)]
        )
        bank.validate(full=True)
        arrays[name] = pc.take(bank, codes.indices)
        pos += size
    require(pos == len(buf), "invalid text frame")


def planes(values):
    return values.view("u1").reshape(-1, values.itemsize).T.tobytes()


def unplanes(buf, dtype):
    width = np.dtype(dtype).itemsize
    return np.frombuffer(buf, "u1").reshape(width, -1).T.copy().view(dtype).ravel()


def encode(b):
    # The predictor and probability dictionary are local to this group. No model
    # checkpoint is needed. Place the highest-entropy ID planes last.
    step = b.column("step").to_numpy()
    actions = b.column("action_id").to_numpy()
    counts = b.column("action_count").to_numpy()
    if step.max() >= 4096 or counts.max() > 256:
        return None
    bits = int(actions.max()).bit_length()
    p = b.column("action_probability").to_numpy()
    limit = min(16, 256 >> bits)
    if np.unique(p[:256]).size > limit:
        return None
    levels, indices = np.unique(p, return_inverse=True)
    if len(levels) > limit:
        return None
    width = 1 << bits
    histogram = np.bincount(
        step.astype("int64") * width + actions, minlength=(int(step.max()) + 1) * width
    ).reshape(-1, width)
    modal = histogram.argmax(axis=1).astype("u1")
    codes = (actions ^ modal[step]) | (indices.astype("uint32") << bits)
    ids = b.column("episode_id").to_numpy()
    delta = np.diff(ids, prepend=np.uint64(0))
    raw = [
        HEADER.pack(MAGIC, int(step[0]), len(modal), bits, len(levels)),
        modal.tobytes(),
        levels.astype("<f8", copy=False).tobytes(),
        planes(delta),
        (counts - 1).astype("u1").tobytes(),
        codes.astype("u1").tobytes(),
    ]
    if "epoch" in b.schema.names:
        raw.extend(
            [
                planes(b.column("epoch").to_numpy()),
                np.packbits(
                    b.column("explored").to_numpy(zero_copy_only=False), bitorder="little"
                ).tobytes(),
            ]
        )
    raw.append(planes(b.column("observation_id").to_numpy()))
    return b"".join(raw)


def decode(buf, n, studio):
    magic, first, k, bits, levels = HEADER.unpack_from(buf)
    require(
        magic == MAGIC
        and 0 < k <= 4096
        and bits <= 8
        and 0 < levels <= 16
        and levels << bits <= 256,
        "invalid decision header",
    )
    pos = HEADER.size

    def take(length):
        nonlocal pos
        pos += length
        require(pos <= len(buf), "short decision frame")
        return memoryview(buf)[pos - length : pos]

    modal = np.frombuffer(take(k), "u1")
    probs = np.frombuffer(take(levels * 8), "<f8")
    delta = unplanes(take(n * 8), "<u8")
    ids = np.cumsum(delta, dtype="uint64")
    require(np.all(ids[1:] >= ids[:-1]), "invalid episode delta")
    ordinal = np.arange(n, dtype="int64")
    origins = np.where(delta != 0, ordinal, -first)
    origins[0] = -first
    step = ordinal - np.maximum.accumulate(origins)
    require(step.max() < k, "invalid step predictor")
    counts = np.frombuffer(take(n), "u1").astype("uint32") + 1
    codes = np.frombuffer(take(n), "u1").astype("uint32")
    require((codes >> bits).max() < levels, "invalid probability code")
    out = {
        "episode_id": pa.array(ids),
        "step": pa.array(step.astype("uint32")),
        "action_count": pa.array(counts),
        "action_id": pa.array((codes & ((1 << bits) - 1)) ^ modal[step]),
        "action_probability": pa.array(probs[codes >> bits]),
    }
    if studio:
        out["epoch"] = pa.array(unplanes(take(n * 4), "<u4"))
        out["explored"] = pa.Array.from_buffers(
            pa.bool_(), n, [None, pa.py_buffer(take((n + 7) // 8))]
        )
    out["observation_id"] = pa.array(unplanes(take(n * 8), "<u8"))
    require(pos == len(buf), "trailing decision bytes")
    return out
