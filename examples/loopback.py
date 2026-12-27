"""Send only the packaged fictional fixture to an ephemeral local peer."""

import argparse
import hashlib
import json
import socket
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rlpack import pack, verify
from rlpack.core import keygen
from rlpack.peer import init_peer, send_file, receive_file


def run(root, approve):
    fixture = Path(__file__).parent
    key, pub = root / "key", root / "pub"
    keygen(key, pub)
    owner, lab = root / "owner", root / "lab"
    init_peer(owner)
    init_peer(lab)
    file = root / "data.rlpack"
    pack(fixture / "steps.jsonl", file, key, json.loads((fixture / "vendor.json").read_bytes()))
    expected = hashlib.sha256(file.read_bytes()).hexdigest()
    output = root / "received.rlpack"

    def audit(path):
        return verify(path, pub)

    with socket.create_server(("127.0.0.1", 0)) as listener, ThreadPoolExecutor(1) as pool:
        host, port = listener.getsockname()
        sent = pool.submit(
            send_file,
            file,
            listener,
            identity=owner,
            peer_cert=lab / "cert.pem",
            verify=audit,
            approve=approve,
            timeout=10,
        )
        result = receive_file(
            host,
            port,
            output,
            identity=lab,
            peer_cert=owner / "cert.pem",
            verify=audit,
            expected_sha256=expected,
            timeout=10,
        )
        assert sent.result()["sha256"] == result["sha256"] == expected
        assert output.read_bytes() == file.read_bytes()
    return {"verified": True, "bytes": result["bytes"], "sha256": expected}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--approve", action="store_true", required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(run(Path(tmp), args.approve)))
