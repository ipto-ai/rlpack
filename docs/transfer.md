# Send one signed file directly

The owner selects one regular file and listens for one connection. The receiver
chooses the output path locally. The peers need a direct TCP route; there is no
discovery, relay, account, upload service, or remote directory listing.

## Establish trust

Create a separate identity on each machine in a **new** directory under a
private, local, non-synced parent. For a loopback test, run both commands on
one machine:

```sh
rlpack peer-init owner
rlpack peer-init reader
```

Each command prints the path to `cert.pem` and its SHA-256 fingerprint. Exchange
only `cert.pem` through an authenticated channel. Check the fingerprint with
the other person over a trusted channel before using the certificate. To
compute the same fingerprint from a received PEM:

```sh
python -c "import hashlib,ssl,sys; print(hashlib.sha256(ssl.PEM_cert_to_DER_cert(open(sys.argv[1], encoding='ascii').read())).hexdigest())" owner/cert.pem
```

`key.pem` is an unencrypted private key. Restrict access to the account
running rlpack, including the parent directory's ACL on Windows. Never send
this key or commit the identity directory. Certificates expire after 365 days.
Rotate by generating a fresh identity and exchanging and checking the new
certificate. If a key is lost or compromised, stop using its pin immediately.

Both peers also need the vendor's **public signing key** (`vendor.pem`),
obtained and authenticated independently. Pinning a peer identifies the other
endpoint; the vendor signature authenticates the signed data.

## Transfer

Start with a signed `run.rlpack` whose vendor explicitly permits redistribution.
Check the intended file and peer, then approve this single transfer on the owner:

```sh
rlpack send run.rlpack --identity owner --peer-cert reader/cert.pem --vendor-key vendor.pem --approve
```

`send` requires `--approve` on every invocation. Before opening the listener it
verifies the selected shard with `--vendor-key` and requires the signed
`provenance.redistribution` field to be the boolean `true`. Missing permission,
an invalid signature, or a failed audit stops the offer. Approval cannot
override vendor restrictions.

In a second terminal, receive into a new filename:

```sh
rlpack receive copy.rlpack --host 127.0.0.1 --identity reader --peer-cert owner/cert.pem --vendor-key vendor.pem --max-bytes 1073741824
```

Add `--sha256 HEX` to `receive` to require a specific delivery agreed independently,
for example the file fingerprint from a DMT offer. A signature alone can also
authenticate an older file from the same vendor.

These commands use loopback TCP port `8443`. For separate machines, replace
each `--peer-cert` with the local copy of the other endpoint's certificate.
Set `send --bind` to the owner's reachable interface address and `receive
--host` to that address. Restrict inbound access to the intended peer. Change
`--port` on both ends if needed. The first connection consumes the offer,
even when authentication fails. Run `send` again for each retry.

Both commands use `--timeout 60` seconds by default for blocking socket
operations, including the owner's wait for a connection. Increase this value
for slow links, large resume prefixes, or lengthy vendor verification. The
total transfer time may exceed this timeout. The sender waits for
acknowledgment after publication. If the connection breaks at that point,
check the receiver's result before retrying.

## Publication and resume

- TLS 1.3 requires certificates on both sides. Each side trusts only the
  configured PEM, validates it with TLS, then checks the exact DER certificate
  and the `rlpack/1` application protocol before exchanging file data. The
  certificate pin authenticates the endpoint independently of the IP or DNS name.
- The receiver rejects an advertised size above `--max-bytes` (default
  1 GiB) before staging any bytes. The limit covers the complete file, including
  any resumed prefix. The transfer streams blocks of at most 128 KiB.
- Use a private destination directory on a filesystem supporting hard links.
  Keep the source and destination directory under trusted local control during
  the transfer. The receiver writes a random `.rlpack-*.part` beside the
  destination, checks SHA-256, runs full vendor verification, and rechecks the
  bytes before linking the verified file into place. Existing paths are never
  replaced, including paths created during verification. No files are extracted.
- By default the receiver removes incomplete staging files on handled errors.
  To keep a prefix after a network interruption during the file body, add
  `--keep-partial` to `receive`. The error reports the saved path. Treat
  `.part` files as unverified, including any left by a crash.

To resume, restart the same `send` command, then use the actual saved path:

```sh
rlpack receive copy.rlpack --host 127.0.0.1 --identity reader --peer-cert owner/cert.pem --vendor-key vendor.pem --resume-from .rlpack-example.part
```

The receiver copies the prefix into fresh staging and compares its SHA-256
with the sender's hash of the same byte range before appending the remaining
bytes. A mismatch aborts the transfer. The original prefix stays untouched;
allow space for the full new file and remove the prefix yourself after success.
The same whole-file and vendor checks apply on every resume.
