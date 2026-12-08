"""Ed25519 signing and verification (RFC 8032 section 5.1), plus the key file forms attest reads.

Signatures go through the ``cryptography`` package when it is installed. Without it this module
computes them from the curve arithmetic of RFC 8032 (twisted Edwards curve over GF(2^255 - 19),
extended coordinates). Ed25519 is deterministic, so both give the same 64 bytes for the same key
and message; tests/test_attest.py checks that, and the RFC 8032 section 7.1 test vectors.

The arithmetic path is for hosts without ``cryptography``: Python integers are not constant time,
so a signing key used there should not live on a shared machine. Verification has no secret.
"""

from __future__ import annotations

import base64
import hashlib
import os
from typing import Optional, Tuple

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)

# DER prefixes of the two PEM forms (RFC 8410): PKCS #8 private key and SubjectPublicKeyInfo
_PRIV_DER = bytes.fromhex("302e020100300506032b657004220420")
_PUB_DER = bytes.fromhex("302a300506032b6570032100")


class KeyFormatError(ValueError):
    """A key file or key string is not an Ed25519 key in a form attest reads (TS2124)."""


def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)


def _recover_x(y: int, sign: int) -> Optional[int]:
    if y >= _P:
        return None
    u = (y * y - 1) % _P
    v = (_D * y * y + 1) % _P
    x2 = u * _inv(v) % _P
    if x2 == 0:
        return None if sign else 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P:
        x = x * _SQRT_M1 % _P
    if (x * x - x2) % _P:
        return None
    if x & 1 != sign:
        x = _P - x
    return x


_BY = 4 * _inv(5) % _P
_BX = _recover_x(_BY, 0)
_B = (_BX, _BY, 1, _BX * _BY % _P)
_ZERO = (0, 1, 1, 0)


def _add(p, q):
    """Point sum in extended coordinates (X, Y, Z, T), x = X/Z, y = Y/Z, xy = T/Z; a = -1."""
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = (y1 - x1) * (y2 - x2) % _P
    b = (y1 + x1) * (y2 + x2) % _P
    c = 2 * t1 * t2 * _D % _P
    d = 2 * z1 * z2 % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _mul(s: int, p):
    q = _ZERO
    while s:
        if s & 1:
            q = _add(q, p)
        p = _add(p, p)
        s >>= 1
    return q


def _same(p, q) -> bool:
    return (p[0] * q[2] - q[0] * p[2]) % _P == 0 and (p[1] * q[2] - q[1] * p[2]) % _P == 0


def _encode(p) -> bytes:
    zi = _inv(p[2])
    x, y = p[0] * zi % _P, p[1] * zi % _P
    return int.to_bytes(y | ((x & 1) << 255), 32, "little")


def _decode(b: bytes):
    if len(b) != 32:
        return None
    y = int.from_bytes(b, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)


def _expand(seed: bytes) -> Tuple[int, bytes]:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def _sha512_int(*parts: bytes) -> int:
    return int.from_bytes(hashlib.sha512(b"".join(parts)).digest(), "little")


def _have_cryptography() -> bool:
    try:
        import cryptography.hazmat.primitives.asymmetric.ed25519  # noqa: F401
    except ImportError:
        return False
    return True


def public_from_seed(seed: bytes) -> bytes:
    """The 32 byte public key of a 32 byte Ed25519 private key (seed).

    Args:
        seed: the 32 byte private key.

    Returns:
        The 32 byte encoded public key.
    """
    if len(seed) != 32:
        raise KeyFormatError(f"TS2124: an Ed25519 private key is 32 bytes, got {len(seed)}")
    a, _ = _expand(seed)
    return _encode(_mul(a, _B))


def sign_arith(seed: bytes, msg: bytes) -> bytes:
    """Ed25519 signature computed from the curve arithmetic (RFC 8032 section 5.1.6).

    Args:
        seed: the 32 byte private key.
        msg: the message.

    Returns:
        The 64 byte signature R || S.
    """
    a, prefix = _expand(seed)
    pub = _encode(_mul(a, _B))
    r = _sha512_int(prefix, msg) % _L
    big_r = _encode(_mul(r, _B))
    k = _sha512_int(big_r, pub, msg) % _L
    s = (r + k * a) % _L
    return big_r + int.to_bytes(s, 32, "little")


def verify_arith(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """Check an Ed25519 signature from the curve arithmetic (RFC 8032 section 5.1.7, the
    equation [S]B = R + [k]A without the cofactor).

    Args:
        pub: the 32 byte public key.
        msg: the message.
        sig: the 64 byte signature.

    Returns:
        True when the signature is valid for this key and message.
    """
    if len(sig) != 64:
        return False
    a_pt, r_pt = _decode(pub), _decode(sig[:32])
    s = int.from_bytes(sig[32:], "little")
    if a_pt is None or r_pt is None or s >= _L:
        return False
    k = _sha512_int(sig[:32], pub, msg) % _L
    return _same(_mul(s, _B), _add(r_pt, _mul(k, a_pt)))


def sign(seed: bytes, msg: bytes) -> bytes:
    """Ed25519 signature: by ``cryptography`` when installed, else :func:`sign_arith` (same bytes).

    Args:
        seed: the 32 byte private key.
        msg: the message.

    Returns:
        The 64 byte signature.
    """
    if len(seed) != 32:
        raise KeyFormatError(f"TS2124: an Ed25519 private key is 32 bytes, got {len(seed)}")
    if _have_cryptography():
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        return Ed25519PrivateKey.from_private_bytes(seed).sign(msg)
    return sign_arith(seed, msg)


def verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """Check an Ed25519 signature: by ``cryptography`` when installed, else :func:`verify_arith`.

    Args:
        pub: the 32 byte public key.
        msg: the message.
        sig: the 64 byte signature.

    Returns:
        True when the signature is valid.
    """
    if len(pub) != 32 or len(sig) != 64:
        return False
    if _have_cryptography():
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            Ed25519PublicKey.from_public_bytes(pub).verify(sig, msg)
            return True
        except (InvalidSignature, ValueError):
            return False
    return verify_arith(pub, msg, sig)


def new_seed() -> bytes:
    """32 random bytes from the operating system: a new private key.

    Returns:
        The seed.
    """
    return os.urandom(32)


def _pem(label: str, der: bytes) -> str:
    b = base64.b64encode(der).decode()
    return f"-----BEGIN {label}-----\n" + "\n".join(b[i:i + 64] for i in range(0, len(b), 64)) + \
        f"\n-----END {label}-----\n"


def _pem_body(text: str, label: str) -> bytes:
    head, tail = f"-----BEGIN {label}-----", f"-----END {label}-----"
    if head not in text or tail not in text:
        raise KeyFormatError(f"TS2124: no {label} block in the PEM text")
    body = text.split(head, 1)[1].split(tail, 1)[0]
    try:
        return base64.b64decode("".join(body.split()), validate=True)
    except ValueError:
        raise KeyFormatError(f"TS2124: the {label} block is not base64") from None


def private_pem(seed: bytes) -> str:
    """PKCS #8 PEM of an Ed25519 private key (RFC 8410).

    Args:
        seed: the 32 byte private key.

    Returns:
        The PEM text.
    """
    return _pem("PRIVATE KEY", _PRIV_DER + seed)


def public_pem(pub: bytes) -> str:
    """SubjectPublicKeyInfo PEM of an Ed25519 public key (RFC 8410), the form stock verifiers read.

    Args:
        pub: the 32 byte public key.

    Returns:
        The PEM text.
    """
    return _pem("PUBLIC KEY", _PUB_DER + pub)


def read_private(text: str) -> bytes:
    """A private key from its text: ``ed25519:<64 hex>`` (the changepack key form) or PKCS #8 PEM.

    Args:
        text: the key file's content.

    Returns:
        The 32 byte seed.
    """
    t = text.strip()
    if "-----BEGIN" in t:
        der = _pem_body(t, "PRIVATE KEY")
        if len(der) != 48 or not der.startswith(_PRIV_DER):
            raise KeyFormatError("TS2124: the PEM private key is not an Ed25519 PKCS #8 key")
        return der[16:]
    if t.startswith("ed25519:"):
        try:
            seed = bytes.fromhex(t[8:])
        except ValueError:
            raise KeyFormatError("TS2124: an ed25519: key must be followed by 64 hex digits") from None
        if len(seed) == 32:
            return seed
    raise KeyFormatError("TS2124: a signing key must be ed25519:<64 hex digits> or an Ed25519 PEM private key "
                         "(an HMAC key cannot sign an attestation: an outsider could not verify it)")


def read_public(text: str) -> bytes:
    """A public key from its text: 64 hex digits (optionally after ``ed25519:``) or PEM
    SubjectPublicKeyInfo.

    Args:
        text: the key or the key file's content.

    Returns:
        The 32 byte public key.
    """
    t = text.strip()
    if "-----BEGIN" in t:
        der = _pem_body(t, "PUBLIC KEY")
        if len(der) != 44 or not der.startswith(_PUB_DER):
            raise KeyFormatError("TS2124: the PEM public key is not an Ed25519 key")
        return der[12:]
    if t.startswith("ed25519:"):
        t = t[8:]
    try:
        pub = bytes.fromhex(t)
    except ValueError:
        pub = b""
    if len(pub) != 32:
        raise KeyFormatError("TS2124: a public key must be 64 hex digits or an Ed25519 PEM public key")
    return pub
