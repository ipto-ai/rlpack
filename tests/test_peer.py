"""Exercise the transfer protocol over real loopback TLS sockets."""

import argparse
import hashlib
import json
import socket
import ssl
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr
from datetime import UTC, datetime, timedelta
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from rlpack import peer


class PeerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.owner = self.root / "owner"
        self.reader = self.root / "reader"
        self.other = self.root / "other"
        for identity in (self.owner, self.reader, self.other):
            peer.init_peer(identity)
        self.source = self.root / "source"
        self.output = self.root / "output"
        self.payload = bytes(range(256)) * 1500 + b"end"
        self.source.write_bytes(self.payload)
        self.verify = Mock(return_value={"verified": True})
        self.authorize = Mock(return_value={"provenance": {"redistribution": True}})

    @contextmanager
    def offering(self, task=None, client=None):
        with (
            socket.create_server(("127.0.0.1", 0)) as listener,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            listener.settimeout(5)
            self.host, self.port = listener.getsockname()
            if task is None:
                sender = pool.submit(
                    peer.send_file,
                    self.source,
                    listener,
                    identity=self.owner,
                    peer_cert=(client or self.reader) / "cert.pem",
                    approve=True,
                    verify=self.authorize,
                    timeout=5,
                )
            else:
                sender = pool.submit(task, listener)
            yield sender

    def receive(self, server=None, **options):
        return peer.receive_file(
            self.host,
            self.port,
            self.output,
            identity=self.reader,
            peer_cert=(server or self.owner) / "cert.pem",
            verify=self.verify,
            timeout=5,
            **options,
        )

    def assert_unpublished(self):
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".rlpack-*.part")), [])

    def test_stream_and_acknowledge_after_verification(self):
        def check(path):
            self.assertFalse(self.output.exists())
            self.assertEqual(path.read_bytes(), self.payload)
            return {"rows": 42}

        self.verify.side_effect = check
        with self.offering() as sender:
            result = self.receive(max_bytes=len(self.payload))
            sent = sender.result()
        self.assertEqual(sent["sha256"], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(sent["bytes"], len(self.payload))
        self.assertEqual(result["verification"], {"rows": 42})
        self.authorize.assert_called_once_with(self.source)
        self.assertEqual(self.output.read_bytes(), self.payload)
        self.assertFalse(self.verify.call_args.args[0].exists())

    def test_pinned_delivery_and_real_shard(self):
        from rlpack.core import keygen, pack, verify

        examples = Path(__file__).parents[1] / "examples"
        key, public = self.root / "sign", self.root / "pub"
        keygen(key, public)
        self.source = self.root / "data.rlpack"
        info = json.loads((examples / "vendor.json").read_bytes())
        pack(examples / "steps.jsonl", self.source, key, info)
        self.verify.side_effect = self.authorize.side_effect = lambda p: verify(p, public)
        with self.offering() as sender:
            with self.assertRaisesRegex(ValueError, "agreed"):
                self.receive(expected_sha256="0" * 64)
            with self.assertRaises((OSError, ValueError)):
                sender.result()
            self.assert_unpublished()
        with self.offering() as sender:
            sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
            self.receive(expected_sha256=sha)
            self.assertEqual(sender.result()["sha256"], sha)
            self.assertEqual(self.output.read_bytes(), self.source.read_bytes())

    def test_wrong_certificate_in_either_direction(self):
        for client, server in ((self.reader, self.other), (self.other, self.owner)):
            with self.subTest(client=client, server=server), self.offering(client=client) as sender:
                with self.assertRaises(OSError):
                    self.receive(server=server)
                with self.assertRaises(OSError):
                    sender.result()
                self.verify.assert_not_called()
                self.assert_unpublished()

    def test_tls_rejects_expired_pinned_certificate(self):
        self.owner = self.root / "expired"
        with patch.object(peer, "datetime") as clock:
            clock.now.return_value = datetime.now(UTC) - timedelta(days=370)
            peer.init_peer(self.owner)
        with self.offering() as sender:
            with self.assertRaises(ssl.SSLCertVerificationError) as error:
                self.receive()
            self.assertEqual(error.exception.verify_code, 10)  # X509_V_ERR_CERT_HAS_EXPIRED
            with self.assertRaises(OSError):
                sender.result()
        self.verify.assert_not_called()
        self.assert_unpublished()

    def test_owner_only_offers_regular_files_and_times_out(self):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            options = {
                "identity": self.owner,
                "peer_cert": self.reader / "cert.pem",
                "approve": True,
                "verify": self.authorize,
                "timeout": 0.02,
            }
            with self.assertRaisesRegex(ValueError, "regular file"):
                peer.send_file(self.root, listener, **options)
            with self.assertRaises(TimeoutError):
                peer.send_file(self.source, listener, **options)

    def test_exact_pin_checked_even_after_trusted_handshake(self):
        original = peer._context

        def different_pin(*args, server):
            ctx, pin = original(*args, server=server)
            return ctx, pin if server else b"different"

        with patch.object(peer, "_context", different_pin), self.offering() as sender:
            with self.assertRaisesRegex(ssl.SSLCertVerificationError, "pin"):
                self.receive()
            with self.assertRaises(OSError):
                sender.result()
        self.verify.assert_not_called()
        self.assert_unpublished()

    def test_size_rejected_before_body(self):
        with self.offering() as sender:
            with self.assertRaisesRegex(ValueError, "limit"):
                self.receive(max_bytes=len(self.payload) - 1)
            with self.assertRaises(OSError):
                sender.result()
        self.verify.assert_not_called()
        self.assert_unpublished()

    def test_verification_failure_does_not_publish_or_retain(self):
        self.verify.side_effect = ValueError("vendor signature rejected")
        with self.offering() as sender:
            with self.assertRaisesRegex(ValueError, "signature"):
                self.receive(keep_partial=True)
            with self.assertRaises(OSError):
                sender.result()
        self.assert_unpublished()

    def test_staged_content_changed_by_verifier(self):
        def change(path):
            path.write_bytes(b"x" * len(self.payload))
            return {}

        self.verify.side_effect = change
        with self.offering() as sender:
            with self.assertRaisesRegex(ValueError, "changed"):
                self.receive()
            with self.assertRaises(OSError):
                sender.result()
        self.assert_unpublished()

    def test_no_overwrite_even_if_destination_appears_during_verification(self):
        def race(path):
            self.output.write_bytes(b"existing")
            return {}

        self.verify.side_effect = race
        with self.offering() as sender:
            with self.assertRaises(FileExistsError):
                self.receive()
            with self.assertRaises(OSError):
                sender.result()
        with self.assertRaises(FileExistsError):
            self.receive()
        self.assertEqual(self.output.read_bytes(), b"existing")
        self.assertEqual(list(self.root.glob(".rlpack-*.part")), [])

    def scripted_sender(self, data):
        def task(listener):
            ctx, pin = peer._context(self.owner, self.reader / "cert.pem", server=True)
            raw, _ = listener.accept()
            with raw:
                raw.settimeout(5)
                with ctx.wrap_socket(raw, server_side=True) as conn:
                    peer._authenticate(conn, pin)
                    self.assertEqual(conn.version(), "TLSv1.3")
                    conn.sendall(peer._LENGTH.pack(len(self.payload)))
                    self.assertEqual(peer._exact(conn, 8), bytes(8))
                    conn.sendall(data)

        return task

    def test_bad_digest(self):
        with self.offering(self.scripted_sender(self.payload + bytes(32))) as sender:
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                self.receive(keep_partial=True)
            sender.result()
        self.verify.assert_not_called()
        self.assert_unpublished()

    def test_interruption_and_verified_resume(self):
        prefix = self.payload[:12345]
        for keep in (False, True):
            with self.offering(self.scripted_sender(prefix)) as sender:
                with self.assertRaises(OSError):
                    self.receive(keep_partial=keep)
                sender.result()
            self.verify.assert_not_called()
            self.assertFalse(self.output.exists())
            if not keep:
                self.assert_unpublished()
        (partial,) = self.root.glob(".rlpack-*.part")
        self.assertEqual(partial.read_bytes(), prefix)
        with self.offering() as sender:
            result = self.receive(resume_from=partial)
            self.assertEqual(sender.result()["resumed_bytes"], len(prefix))
        self.assertEqual(result["resumed_bytes"], len(prefix))
        self.assertEqual(self.output.read_bytes(), self.payload)
        self.assertEqual(partial.read_bytes(), prefix)
        self.verify.assert_called_once()

    def test_mismatched_prefix_rejected(self):
        prefix = self.root / "prefix"
        prefix.write_bytes(b"wrong prefix")
        with self.offering() as sender:
            with self.assertRaisesRegex(ValueError, "prefix does not match"):
                self.receive(resume_from=prefix)
            with self.assertRaises(OSError):
                sender.result()
        self.verify.assert_not_called()
        self.assert_unpublished()

    def test_cli_vendor_key_required_and_passed_to_verifier(self):
        parser = argparse.ArgumentParser()
        peer.register(parser.add_subparsers())
        with self.offering() as sender:
            argv = [
                "receive",
                str(self.output),
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--timeout",
                "5",
                "--identity",
                str(self.reader),
                "--peer-cert",
                str(self.owner / "cert.pem"),
            ]
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(argv)
            args = parser.parse_args([*argv, "--vendor-key", "vendor.pem"])
            with patch("rlpack.core.verify", self.verify):
                result = args.handler(args)
            self.assertEqual(result["sha256"], sender.result()["sha256"])
        self.assertEqual(self.verify.call_args.args[1], Path("vendor.pem"))
        self.assertEqual(result["verification"], {"verified": True})

    def test_sender_requires_approval_and_signed_permission_before_listening(self):
        parser = argparse.ArgumentParser()
        peer.register(parser.add_subparsers())
        argv = [
            "send",
            str(self.source),
            "--identity",
            str(self.owner),
            "--peer-cert",
            str(self.reader / "cert.pem"),
        ]
        key = ["--vendor-key", "vendor.pem"]
        for missing in (key, ["--approve"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*argv, *missing])
        args = parser.parse_args([*argv, *key, "--approve"])
        with (
            patch("rlpack.core.verify", self.authorize),
            patch.object(socket, "create_server") as listen,
        ):
            args.approve = False
            with self.assertRaisesRegex(PermissionError, "approval"):
                args.handler(args)
            self.authorize.assert_not_called()
            args.approve = True
            for permission in (False, None, 1, "yes"):
                self.authorize.return_value = {"provenance": {"redistribution": permission}}
                with self.assertRaisesRegex(PermissionError, "redistribution"):
                    args.handler(args)
                self.authorize.assert_called_with(self.source, Path("vendor.pem"))
            self.authorize.return_value = {}
            with self.assertRaises(PermissionError):
                args.handler(args)
            self.authorize.side_effect = ValueError("bad vendor signature")
            with self.assertRaisesRegex(ValueError, "signature"):
                args.handler(args)
            listen.assert_not_called()

    def test_source_changed_during_approval_is_not_served(self):
        def change(path):
            path.write_bytes(b"replacement")
            return {"provenance": {"redistribution": True}}

        with patch.object(socket, "create_server") as listen:
            with self.assertRaisesRegex(ValueError, "source changed"):
                peer.send_file(
                    self.source,
                    identity=self.owner,
                    peer_cert=self.reader / "cert.pem",
                    verify=change,
                    approve=True,
                )
            listen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
