import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from rlpack import pack
from rlpack.__main__ import main
from rlpack.core import keygen

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def shard(tmp_path):
    private, public = tmp_path / "sign", tmp_path / "private-vendor-name.pem"
    keygen(private, public)
    source = tmp_path / "private-source.jsonl"
    rows = [json.loads(line) for line in (EXAMPLES / "steps.jsonl").read_bytes().splitlines()]
    source.write_text(
        "".join(
            json.dumps(row | {"observation": "private text", "action": "go"}) + "\n" for row in rows
        ),
        encoding="utf-8",
    )
    info = json.loads((EXAMPLES / "vendor.json").read_bytes())

    def make(**changes):
        path = tmp_path / "private-data.rlpack"
        pack(source, path, private, info | changes, text=True, group=1)
        return path, public

    return make


def run(capsys, path, key, *options, error=None):
    argv = ["rlpack", "network-listing", str(path), "--vendor-key", str(key), *map(str, options)]
    with (
        patch.object(sys, "argv", argv),
        patch("socket.socket") as socket,
        patch("subprocess.Popen") as launch,
    ):
        assert main() == (2 if error else 0)
        socket.assert_not_called()
        launch.assert_not_called()
    out, err = capsys.readouterr()
    if error:
        assert not out
        assert error in json.loads(err)["error"]
        assert "private" not in err and str(path.parent) not in err
    else:
        assert not err
        return json.loads(out)


def test_preview_and_approved_file_contain_only_supplier_fields(shard, tmp_path, capsys):
    path, key = shard(training=False, vendor="private@example.invalid", dataset="private name")
    before = set(tmp_path.iterdir())
    listing = run(capsys, path, key)
    assert listing == {
        "name": "RLPack rollouts",
        "kind": "dataset",
        "modality": "trajectories",
        "volume": "3",
        "volume_unit": "steps",
    }
    assert set(tmp_path.iterdir()) == before
    output = tmp_path / "listing.json"
    run(capsys, path, key, "--output", output, error="--approve")
    assert not output.exists()
    assert run(capsys, path, key, "--output", output, "--approve") == listing
    assert json.loads(output.read_bytes()) == listing
    output.write_bytes(b"existing")
    run(capsys, path, key, "--output", output, "--approve", error="overwrite")
    assert output.read_bytes() == b"existing"


def test_training_permission_cannot_authorize_a_listing(shard, tmp_path, capsys):
    path, key = shard(redistribution=False)
    output = tmp_path / "listing.json"
    run(capsys, path, key, error="redistribution")
    run(capsys, path, key, "--output", output, "--approve", error="redistribution")
    assert not output.exists()


def test_requires_trusted_key_and_intact_frames(shard, tmp_path, capsys):
    path, key = shard()
    output = tmp_path / "listing.json"
    other = tmp_path / "other.pem"
    keygen(tmp_path / "other", other)
    options = ["--output", output, "--approve"]
    run(capsys, path, other, *options, error="verification failed")
    run(capsys, tmp_path / "private-missing", key, *options, error="verification failed")
    data = bytearray(path.read_bytes())
    data[0] ^= 1
    path.write_bytes(data)
    run(capsys, path, key, *options, error="verification failed")
    assert not output.exists()
