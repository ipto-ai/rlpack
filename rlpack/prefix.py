"""Store every distinct prompt once per token frame, in first-use order."""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .schema import require


def _binary(offsets, values):
    return pa.Array.from_buffers(
        pa.binary(), len(offsets) - 1, [None, pa.py_buffer(offsets * 4), pa.py_buffer(values)]
    )


def encode(batch):
    ids = batch.column("tokens")
    offsets = ids.offsets.to_numpy()
    lengths = np.diff(offsets)
    prompts = batch.column("prompt_length").to_numpy().astype("int32")
    end = np.repeat(offsets[:-1] + prompts, lengths)
    values = ids.flatten().to_numpy()
    mask = np.arange(len(values), dtype="int32") + offsets[0] < end
    # Arrow compares the complete prefix bytes, preserving token boundaries and exact IDs.
    starts = np.insert(prompts.cumsum(dtype="int32"), 0, 0)
    codes = pc.dictionary_encode(_binary(starts, values[mask]))
    bank = codes.dictionary
    unique = len(bank)
    bank_offsets = np.frombuffer(bank.buffers()[1], dtype="int32", count=unique + 1) // 4
    padded = np.pad(bank_offsets, (0, len(batch) - unique), mode="edge")
    prefix = pa.ListArray.from_arrays(
        padded, pa.array(np.frombuffer(bank.buffers()[2], dtype="<u4"))
    )
    tail = pa.ListArray.from_arrays(offsets - offsets[0] - starts, values[~mask])
    return pa.table(
        {
            "prefix": prefix,
            "prefix_id": codes.indices.cast(pa.uint32()),
            "completion": tail,
        }
    )


def decode(table, logs):
    bank = table["prefix"].combine_chunks()
    ids = table["prefix_id"].combine_chunks()
    tail = table["completion"].combine_chunks()
    require(len(logs) == len(tail.flatten()), "log probabilities do not match completion count")
    require(len(table) and pc.max(ids).as_py() < len(table), "invalid prompt index")
    lengths = pc.take(bank.value_lengths(), ids).to_numpy()
    sizes = lengths.astype("int64") + tail.value_lengths().to_numpy()
    require(sizes.sum() <= 32 << 20, "expanded token frame exceeds 128 MiB")
    offsets = np.insert(sizes.cumsum(dtype="int32"), 0, 0)
    mask = np.arange(offsets[-1], dtype="int32") < np.repeat(offsets[:-1] + lengths, sizes)
    values = np.empty(offsets[-1], dtype="uint32")
    values[mask] = pc.take(bank, ids).flatten().to_numpy()
    values[~mask] = tail.flatten().to_numpy()
    return {
        "tokens": pa.ListArray.from_arrays(offsets, values),
        "prompt_length": pa.array(lengths, type=pa.uint32()),
        "logprobs": pa.ListArray.from_arrays(tail.offsets, logs),
    }
