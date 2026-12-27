"""Direct, single-file transfers between two pinned TLS identities."""

import argparse
import hashlib
import hmac
import math
import os
import socket
import ssl
import stat
import struct
import tempfile
from collections.abc import Callable
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

DEFAULT_PORT = 8443
DEFAULT_MAX_BYTES = 1 << 30
DEFAULT_TIMEOUT = 60.0
_CHUNK = 128 * 1024
_LENGTH = struct.Struct("!Q")
_PROTOCOL = "rlpack/1"


def init_peer(identity: Path) -> dict:
    """Create a fresh identity. Only cert.pem is meant to be shared."""
    identity.mkdir(mode=0o700)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "rlpack peer")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage(
                [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    key_path = identity / "key.pem"
    with open(key_path, "xb", opener=_private_opener) as out:
        out.write(
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            )
        )
    cert_path = identity / "cert.pem"
    with cert_path.open("xb") as out:
        out.write(cert.public_bytes(serialization.Encoding.PEM))
    return {"certificate": str(cert_path), "sha256": cert.fingerprint(hashes.SHA256()).hex()}


def _private_opener(path, flags):
    return os.open(path, flags, 0o600)


def _context(identity: Path, peer_cert: Path, *, server: bool) -> tuple[ssl.SSLContext, bytes]:
    (peer,) = x509.load_pem_x509_certificates(peer_cert.read_bytes())
    expected = peer.public_bytes(serialization.Encoding.DER)
    own = x509.load_pem_x509_certificate((identity / "cert.pem").read_bytes())
    if own == peer:
        raise ValueError("use a distinct identity for each peer")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER if server else ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    if server:
        ctx.num_tickets = 0
    else:
        # Identity is the exact pinned certificate, independent of host/IP.
        ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cadata=peer.public_bytes(serialization.Encoding.PEM).decode("ascii"))
    ctx.load_cert_chain(identity / "cert.pem", identity / "key.pem", password=b"")
    ctx.set_alpn_protocols([_PROTOCOL])
    return ctx, expected


def _authenticate(conn: ssl.SSLSocket, expected: bytes) -> None:
    if not hmac.compare_digest(conn.getpeercert(binary_form=True) or b"", expected):
        raise ssl.SSLCertVerificationError("peer certificate does not match pin")
    if conn.selected_alpn_protocol() != _PROTOCOL:
        raise ssl.SSLError("unexpected transfer protocol")


def _exact(conn: ssl.SSLSocket, size: int) -> bytes:
    data = bytearray()
    while len(data) < size:
        block = conn.recv(size - len(data))
        if not block:
            raise ConnectionError("incomplete transfer")
        data.extend(block)
    return bytes(data)


def _regular(path: Path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"expected a regular file: {path}")
    stream = path.open("rb")
    if not os.path.samestat(info, os.fstat(stream.fileno())):
        stream.close()
        raise ValueError(f"file changed while opening: {path}")
    return stream


def _copy(stream, length: int, digest, write=None) -> None:
    while length:
        block = stream.read(min(length, _CHUNK))
        if not block:
            raise ValueError("file truncated during transfer")
        digest.update(block)
        if write is not None:
            write(block)
        length -= len(block)


def _check_timeout(timeout: float) -> None:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")


def _check_source(before: os.stat_result, current: os.stat_result) -> None:
    if (
        not os.path.samestat(before, current)
        or before.st_size != current.st_size
        or before.st_mtime_ns != current.st_mtime_ns
        or before.st_ctime_ns != current.st_ctime_ns
    ):
        raise ValueError("source changed since approval")


def send_file(
    source: Path,
    listener: socket.socket | None = None,
    *,
    identity: Path,
    peer_cert: Path,
    verify: Callable[[Path], dict],
    approve: bool,
    bind: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    """Verify redistribution rights before opening the one-shot listener."""
    if approve is not True:
        raise PermissionError("explicit approval required to send")
    _check_timeout(timeout)
    with _regular(source) as stream:
        before = os.fstat(stream.fileno())
        report = verify(source)
        provenance = report.get("provenance") if isinstance(report, dict) else None
        if not isinstance(provenance, dict) or provenance.get("redistribution") is not True:
            raise PermissionError("signed provenance does not permit redistribution")
        if not os.path.samestat(before, source.lstat()):
            raise ValueError("source replaced during verification")
        _check_source(before, os.fstat(stream.fileno()))
        ctx, pin = _context(identity, peer_cert, server=True)
        family = socket.AF_INET6 if ":" in bind else socket.AF_INET
        server = (
            socket.create_server((bind, port), family=family, backlog=1)
            if listener is None
            else nullcontext(listener)
        )
        with server as sock:
            sock.settimeout(timeout)
            raw, _ = sock.accept()
        size = before.st_size
        with raw:
            raw.settimeout(timeout)
            with ctx.wrap_socket(raw, server_side=True) as conn:
                _authenticate(conn, pin)
                _check_source(before, os.fstat(stream.fileno()))
                conn.sendall(_LENGTH.pack(size))
                (offset,) = _LENGTH.unpack(_exact(conn, _LENGTH.size))
                if offset > size:
                    raise ValueError("invalid resume offset")
                digest = hashlib.sha256()
                if offset:
                    _copy(stream, offset, digest)
                    conn.sendall(digest.digest())
                _copy(stream, size - offset, digest, conn.sendall)
                _check_source(before, os.fstat(stream.fileno()))
                conn.sendall(digest.digest())
                if _exact(conn, 1) != b"\x01":
                    raise ValueError("publication was not acknowledged")
    return {"bytes": size, "sha256": digest.hexdigest(), "resumed_bytes": offset}


def _download(
    conn, out, size: int, resume_from: Path | None, keep_partial: bool
) -> tuple[int, bytes]:
    digest = hashlib.sha256()
    offset = 0
    if resume_from is not None:
        with _regular(resume_from) as prefix:
            offset = os.fstat(prefix.fileno()).st_size
            if offset > size:
                raise ValueError("resume prefix exceeds source size")
            _copy(prefix, offset, digest, out.write)
    conn.sendall(_LENGTH.pack(offset))
    if offset and not hmac.compare_digest(_exact(conn, 32), digest.digest()):
        raise ValueError("resume prefix does not match source")
    remaining = size - offset
    while remaining:
        try:
            block = conn.recv(min(remaining, _CHUNK))
            if not block:
                raise ConnectionError("incomplete transfer")
        except OSError as exc:
            if keep_partial and out.tell() > offset:
                raise _Interrupted("transfer interrupted") from exc
            raise
        out.write(block)
        digest.update(block)
        remaining -= len(block)
    if not hmac.compare_digest(_exact(conn, 32), digest.digest()):
        raise ValueError("transfer digest mismatch")
    return offset, digest.digest()


class _Interrupted(ConnectionError):
    """Transport failure after receiving new bytes, before completing the body."""


def receive_file(
    host: str,
    port: int,
    output: Path,
    *,
    identity: Path,
    peer_cert: Path,
    verify: Callable[[Path], dict],
    max_bytes: int = DEFAULT_MAX_BYTES,
    timeout: float = DEFAULT_TIMEOUT,
    resume_from: Path | None = None,
    keep_partial: bool = False,
    expected_sha256: str | None = None,
) -> dict:
    """Verify a private staging file, then atomically publish without replacement."""
    _check_timeout(timeout)
    if not isinstance(max_bytes, int) or not 0 < max_bytes < 1 << 63:
        raise ValueError("max_bytes must be a positive signed 64-bit integer")
    if os.path.lexists(output):
        raise FileExistsError(f"destination already exists: {output}")
    ctx, pin = _context(identity, peer_cert, server=False)
    with (
        socket.create_connection((host, port), timeout=timeout) as raw,
        ctx.wrap_socket(raw) as conn,
    ):
        _authenticate(conn, pin)
        (size,) = _LENGTH.unpack(_exact(conn, _LENGTH.size))
        if size > max_bytes:
            raise ValueError(f"file exceeds receive limit of {max_bytes} bytes")
        path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=output.parent, prefix=".rlpack-", suffix=".part", delete=False
            ) as staged:
                path = Path(staged.name)
                try:
                    offset, expected = _download(conn, staged, size, resume_from, keep_partial)
                    if expected_sha256 is not None and expected.hex() != expected_sha256:
                        raise ValueError("delivery differs from agreed SHA-256")
                except _Interrupted as exc:
                    path = None  # Leave only explicitly requested, interrupted downloads.
                    raise ConnectionError(
                        f"interrupted; unverified prefix saved at {staged.name}"
                    ) from exc
                staged.flush()
                os.fsync(staged.fileno())
            result = verify(path)
            if not isinstance(result, dict):
                raise TypeError("verifier did not return a verification report")
            with _regular(path) as checked:
                if os.fstat(checked.fileno()).st_size != size or not hmac.compare_digest(
                    hashlib.file_digest(checked, "sha256").digest(), expected
                ):
                    raise ValueError("staged file changed during verification")
            os.link(path, output)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        try:
            conn.sendall(b"\x01")
        except OSError:
            # The verified file is already visible; an ACK failure cannot undo it.
            pass
    return {
        "path": str(output),
        "bytes": size,
        "sha256": expected.hex(),
        "resumed_bytes": offset,
        "verification": result,
    }


def _send(args: argparse.Namespace) -> dict:
    from .core import verify

    return send_file(
        args.file,
        identity=args.identity,
        peer_cert=args.peer_cert,
        verify=lambda path: verify(path, args.vendor_key),
        approve=args.approve,
        bind=args.bind,
        port=args.port,
        timeout=args.timeout,
    )


def _receive(args: argparse.Namespace) -> dict:
    from .core import verify

    return receive_file(
        args.host,
        args.port,
        args.output,
        identity=args.identity,
        peer_cert=args.peer_cert,
        verify=lambda path: verify(path, args.vendor_key),
        max_bytes=args.max_bytes,
        timeout=args.timeout,
        resume_from=args.resume_from,
        keep_partial=args.keep_partial,
        expected_sha256=args.sha256,
    )


def register(subparsers) -> None:
    init = subparsers.add_parser("peer-init", help="create a new private peer identity directory")
    init.add_argument("identity", type=Path)
    init.set_defaults(handler=lambda args: init_peer(args.identity))
    send = subparsers.add_parser(
        "send", allow_abbrev=False, help="offer one file to one pinned peer"
    )
    send.add_argument("file", type=Path)
    send.add_argument(
        "--approve", action="store_true", required=True, help="authorize this one transfer"
    )
    send.add_argument("--bind", default="127.0.0.1", help="local address (default: 127.0.0.1)")
    send.set_defaults(handler=_send)
    receive = subparsers.add_parser("receive", help="receive and verify one file")
    receive.add_argument("output", type=Path)
    receive.add_argument("--host", required=True)
    receive.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    receive.add_argument("--sha256", help="Expected delivery SHA-256 from an independent agreement")
    receive.add_argument(
        "--resume-from", type=Path, help="read a local prefix without modifying it"
    )
    receive.add_argument(
        "--keep-partial", action="store_true", help="keep interrupted body for resume"
    )
    receive.set_defaults(handler=_receive)
    for parser in (send, receive):
        parser.add_argument(
            "--vendor-key", required=True, type=Path, help="trusted vendor public PEM"
        )
        parser.add_argument("--identity", required=True, type=Path, help="local identity directory")
        parser.add_argument(
            "--peer-cert", required=True, type=Path, help="pinned remote certificate PEM"
        )
        parser.add_argument("--port", type=int, default=DEFAULT_PORT)
        parser.add_argument(
            "--timeout", type=float, default=DEFAULT_TIMEOUT, help="socket timeout in seconds"
        )
