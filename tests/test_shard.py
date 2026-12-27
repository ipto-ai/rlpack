import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from rlpack import Reader, pack, verify
from rlpack.__main__ import check_set, export
from rlpack.core import keygen

EX = Path(__file__).parents[1] / "examples"
INFO = json.loads((EX / "vendor.json").read_bytes())
ROWS = [json.loads(s) for s in (EX / "steps.jsonl").read_bytes().splitlines()]


@pytest.fixture
def keys(tmp_path):
    private, public = tmp_path / "sign", tmp_path / "verify"
    keygen(private, public)
    return private, public


def write(root, keys, rows=ROWS, info=INFO, **opts):
    path = root / "out"
    source = root / "in"
    source.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    pack(source, path, keys[0], info, **opts)
    return path


def test_episode_seam_and_immutability(tmp_path, keys):
    path = write(tmp_path, keys, group=1)
    result = verify(path, keys[1])
    assert result["quality"] == dict(episodes=2, truncated=1, rows=3, reward_min=0, reward_max=1)
    assert result["source_sha256"] == hashlib.sha256((tmp_path / "in").read_bytes()).hexdigest()
    with Reader(path, keys[1], training=True) as r:
        assert r.episode(1).to_pylist() == ROWS[:2]
        assert r.take([2, 0, 2]).to_pylist() == [ROWS[2], ROWS[0], ROWS[2]]
        with pytest.raises(ValueError):
            r.take([3])
        assert r.episode(2, ["action_id"]).to_pylist() == [{"action_id": 1}]
        with pytest.raises(ValueError):
            r.episode(99)
    with pytest.raises(ValueError):
        write(tmp_path, keys)


@pytest.mark.parametrize(
    "patch",
    [
        {"reward": float("nan")},
        {"action_id": 2},
        {"action_probability": 0},
        {"step": True},
        {"observation": "unapproved"},
        {"episode_id": 2},
        {"step": 3},
        {"terminated": True},
    ],
)
def test_bad_input(tmp_path, keys, patch):
    with pytest.raises(ValueError):
        write(tmp_path, keys, [ROWS[0] | patch, *ROWS[1:]], group=1)
    assert not (tmp_path / "out").exists()


def test_reject_unfinished(tmp_path, keys):
    with pytest.raises(ValueError, match="unfinished"):
        write(tmp_path, keys, ROWS[:1])


def test_split_and_training_gate(tmp_path, keys):
    with pytest.raises(ValueError):
        write(tmp_path, keys, info=INFO | {"split": "test"})
    path = write(tmp_path, keys, info=INFO | {"split": "test", "training": False})
    with pytest.raises(ValueError, match="training"):
        Reader(path, keys[1], training=True)


def test_wrong_vendor_and_damaged_frames(tmp_path, keys):
    path = write(tmp_path, keys)
    keygen(tmp_path / "another", tmp_path / "other")
    with pytest.raises(ValueError, match="signature"):
        verify(path, tmp_path / "other")
    original = path.read_bytes()
    for i in [0, -77, -20, -1]:
        data = bytearray(original)
        data[i] ^= 1
        path.write_bytes(data)
        with pytest.raises(ValueError):
            verify(path, keys[1])


def test_token_prefixes_and_projection(tmp_path, keys):
    rows = [
        r
        | dict(tokens=[2, 4, i], prompt_length=2, logprobs=[-1.25], observation="test", action="a")
        for i, r in enumerate(ROWS)
    ]
    rows[2].update(tokens=[9], prompt_length=0)
    path = write(tmp_path, keys, rows, INFO | {"tokenizer": "test-v1"}, tokens=True, text=True)
    with Reader(path, keys[1]) as r:
        assert pa.Table.from_batches(r.batches(["reward"])).to_pylist() == [
            {"reward": row["reward"]} for row in rows
        ]
        assert r.compressed_bytes == r.index["groups"][0][3][0][1]
        assert pa.Table.from_batches(r.batches()).to_pylist() == rows
        r.audit()
        offset = r.index["groups"][0][3][-1][0]
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(data)
    with Reader(path, keys[1]) as r:
        assert len(list(r.batches(["reward"]))) == 1
        with pytest.raises(ValueError, match="damaged"):
            r.audit()


@pytest.mark.parametrize("fallback", [False, True])
def test_text_bank(tmp_path, keys, fallback):
    rows = [r | dict(observation="one", action="act", observation_id=7) for r in ROWS]
    if fallback:
        rows[-1]["observation"] = "another"
    path = write(tmp_path, keys, rows, text=True)
    with Reader(path, keys[1]) as reader:
        assert pa.Table.from_batches(reader.batches()).to_pylist() == rows
        assert reader.episode(2, ["observation"]).to_pylist() == [
            {"observation": rows[-1]["observation"]}
        ]


def test_token_alignment(tmp_path, keys):
    row = ROWS[-1] | dict(tokens=[1, 2], prompt_length=1, logprobs=[-1, -2])
    with pytest.raises(ValueError, match="align"):
        write(tmp_path, keys, [row], INFO | {"tokenizer": "demo"}, tokens=True)


def test_cross_split(tmp_path, keys):
    train = write(tmp_path, keys)
    args = SimpleNamespace(paths=[train, train], vendor_key=keys[1])
    with pytest.raises(ValueError, match="duplicate delivery"):
        check_set(args)
    meta = INFO | {"split": "test", "training": False}
    for n in (14, 2**64 - 1):
        root = tmp_path / str(n)
        root.mkdir()
        args.paths[1] = write(root, keys, [ROWS[-1] | {"observation_id": n}], meta)
        if n == 14:
            with pytest.raises(ValueError, match="cross splits"):
                check_set(args)
        else:
            assert check_set(args)["observations"] == 4


def test_studio_and_lance(tmp_path, keys):
    row = dict(
        format="ipto.trace.v1",
        terminated=True,
        explored=False,
        policy="uniform-v1",
        seed=42,
        split="train",
        epoch=1,
        reward=-1,
        action_count=2,
        action_id=0,
        action_probability=0.5,
        observation_id=3,
    )
    path = write(tmp_path, keys, [row], studio=True)
    cfg = SimpleNamespace(path=path, output=tmp_path / "trace", vendor_key=keys[1], lance=False)
    export(cfg)
    assert json.loads(cfg.output.read_bytes()) == row
    lf = pytest.importorskip("lance.file")
    cfg.lance = True
    cfg.output = tmp_path / "training.lance"
    export(cfg)
    assert lf.LanceFileReader(str(cfg.output)).read_all().to_table()["reward"].to_pylist() == [-1.0]
