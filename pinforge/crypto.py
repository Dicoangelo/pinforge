"""Pure-stdlib RFC 8032 Ed25519 signing, RFC 8785-aligned canonical JSON, and RFC 6962 Merkle sealing.

Zero third-party cryptographic dependencies and zero subprocess calls.
Post-quantum metadata slots reserve ML-DSA-65 fields only; no ML-DSA signing math is implemented.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import secrets
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

ED25519_ALG = "Ed25519"
PQC_RESERVED_ALG = "ML-DSA-65"
DEFAULT_ATTESTATION_LEVEL = "self_signed"

# RFC 8032 Section 5.1 Ed25519 curve parameters.
_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_D2 = (2 * _D) % _P
_SQRT_M1 = pow(2, (_P - 1) // 4, _P)


def _recover_x(y: int, sign_bit: int) -> int | None:
    if y >= _P or sign_bit not in (0, 1):
        return None
    x2 = ((y * y - 1) * pow((_D * y * y + 1) % _P, _P - 2, _P)) % _P
    if x2 == 0:
        return 0 if sign_bit == 0 else None
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _SQRT_M1) % _P
    if (x * x - x2) % _P != 0:
        return None
    if (x & 1) != sign_bit:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
if _BX is None:  # pragma: no cover - mathematical invariant
    raise RuntimeError("Failed to initialize Ed25519 base point")
_IDENTITY: tuple[int, int, int, int] = (0, 1, 1, 0)
_BASE_POINT: tuple[int, int, int, int] = (_BX, _BY, 1, (_BX * _BY) % _P)


def _point_add(
    p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * _D2 * t2) % _P
    d = (z1 * 2 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, point: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    result = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _point_equal(p1: tuple[int, int, int, int], p2: tuple[int, int, int, int]) -> bool:
    x1, y1, z1, _ = p1
    x2, y2, z2, _ = p2
    return ((x1 * z2 - x2 * z1) % _P == 0) and ((y1 * z2 - y2 * z1) % _P == 0)


def _point_compress(point: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    ax = (x * z_inv) % _P
    ay = (y * z_inv) % _P
    return (ay | ((ax & 1) << 255)).to_bytes(32, "little")


def _point_decompress(data: bytes) -> tuple[int, int, int, int] | None:
    if len(data) != 32:
        return None
    val = int.from_bytes(data, "little")
    sign_bit = val >> 255
    y = val & ((1 << 255) - 1)
    if y >= _P:
        return None
    x = _recover_x(y, sign_bit)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _clamp_scalar(digest_prefix: bytes) -> int:
    scalar = int.from_bytes(digest_prefix, "little")
    scalar &= (1 << 254) - 8
    scalar |= 1 << 254
    return scalar


def b64_encode(data: bytes) -> str:
    """Encode raw bytes to a standard ASCII base64 string."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("Expected bytes-like object")
    return base64.b64encode(bytes(data)).decode("ascii")


def b64_decode(data: str) -> bytes:
    """Strictly decode a standard base64 ASCII string to bytes."""
    if not isinstance(data, str):
        raise TypeError("Expected base64 string")
    return base64.b64decode(data.encode("ascii"), validate=True)


def _format_float_jcs(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float is forbidden in canonical JSON: {value!r}")
    if value == 0.0:
        return "0"
    dec = Decimal(repr(value))
    abs_val = abs(value)
    if 1e-6 <= abs_val < 1e21:
        text = format(dec.normalize(), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    exp_text = format(dec.normalize(), "E")
    mantissa, exp_part = exp_text.split("E")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    exp_num = int(exp_part)
    sign_char = "+" if exp_num >= 0 else "-"
    return f"{mantissa}e{sign_char}{abs(exp_num)}"


def _encode_jcs(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_float_jcs(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_encode_jcs(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items: list[tuple[str, Any]] = []
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"Canonical JSON object keys must be strings, got {type(k).__name__}")
            items.append((k, v))
        items.sort(key=lambda kv: kv[0].encode("utf-16-be"))
        encoded_pairs = [
            json.dumps(k, ensure_ascii=False) + ":" + _encode_jcs(v) for k, v in items
        ]
        return "{" + ",".join(encoded_pairs) + "}"
    raise TypeError(f"Unsupported type for canonical JSON: {type(value).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize obj into deterministic RFC 8785-aligned UTF-8 compact JSON bytes."""
    return _encode_jcs(obj).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Return lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_canonical(obj: Any) -> str:
    """Return lowercase SHA-256 hex digest of canonical JSON bytes."""
    return sha256_bytes(canonical_json_bytes(obj))


def public_from_seed(seed32: bytes) -> bytes:
    """Derive the 32-byte RFC 8032 Ed25519 public key from a 32-byte seed."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    return _point_compress(_point_mul(scalar, _BASE_POINT))


def generate_keypair() -> tuple[bytes, bytes]:
    """Generate a fresh CSPRNG RFC 8032 Ed25519 (seed32, pub32) keypair."""
    seed32 = secrets.token_bytes(32)
    return seed32, public_from_seed(seed32)


def sign(seed32: bytes, msg: bytes) -> bytes:
    """Sign msg bytes with a 32-byte Ed25519 seed, returning a 64-byte signature."""
    if not isinstance(seed32, (bytes, bytearray)) or len(seed32) != 32:
        raise ValueError("Ed25519 seed must be exactly 32 bytes")
    if not isinstance(msg, (bytes, bytearray)):
        raise TypeError("Message must be bytes-like")
    data = bytes(msg)
    digest = hashlib.sha512(bytes(seed32)).digest()
    scalar = _clamp_scalar(digest[:32])
    prefix = digest[32:]
    pub32 = _point_compress(_point_mul(scalar, _BASE_POINT))

    r_digest = hashlib.sha512(prefix + data).digest()
    r_scalar = int.from_bytes(r_digest, "little") % _L
    r_bytes = _point_compress(_point_mul(r_scalar, _BASE_POINT))

    k_digest = hashlib.sha512(r_bytes + pub32 + data).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L
    s_scalar = (r_scalar + k_scalar * scalar) % _L
    return r_bytes + s_scalar.to_bytes(32, "little")


def verify(pub32: bytes, msg: bytes, sig64: bytes) -> bool:
    """Verify a 64-byte RFC 8032 Ed25519 signature against pub32 and msg."""
    if (
        not isinstance(pub32, (bytes, bytearray))
        or not isinstance(sig64, (bytes, bytearray))
        or not isinstance(msg, (bytes, bytearray))
    ):
        return False
    pub = bytes(pub32)
    sig = bytes(sig64)
    data = bytes(msg)
    if len(pub) != 32 or len(sig) != 64:
        return False

    r_bytes = sig[:32]
    s_scalar = int.from_bytes(sig[32:], "little")
    if s_scalar >= _L:
        return False

    pub_point = _point_decompress(pub)
    r_point = _point_decompress(r_bytes)
    if pub_point is None or r_point is None:
        return False

    k_digest = hashlib.sha512(r_bytes + pub + data).digest()
    k_scalar = int.from_bytes(k_digest, "little") % _L

    lhs = _point_mul(s_scalar, _BASE_POINT)
    rhs = _point_add(r_point, _point_mul(k_scalar, pub_point))
    return _point_equal(lhs, rhs)


def _parse_hex_digest(hex_digest: str) -> bytes:
    if not isinstance(hex_digest, str) or len(hex_digest) != 64:
        raise ValueError(f"Expected 64-character SHA-256 hex digest, got {hex_digest!r}")
    return bytes.fromhex(hex_digest)


def merkle_root(hex_digests: Sequence[str]) -> str:
    """Compute an RFC 6962 domain-separated (0x00/0x01) SHA-256 Merkle root."""
    if not hex_digests:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + _parse_hex_digest(d)).digest() for d in hex_digests]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[bytes] = []
        for idx in range(0, len(level), 2):
            next_level.append(hashlib.sha256(b"\x01" + level[idx] + level[idx + 1]).digest())
        level = next_level
    return level[0].hex()


def _is_hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def _extract_ledger_leaf_digests(unsigned: Mapping[str, Any]) -> list[str]:
    """Derive deterministic leaf SHA-256 digests from ledger entries or top-level fields."""
    for list_key in ("ledger_entries", "entries", "records"):
        items = unsigned.get(list_key)
        if isinstance(items, list) and len(items) > 0:
            digests: list[str] = []
            for item in items:
                if isinstance(item, Mapping):
                    explicit = item.get("entry_hash") or item.get("h") or item.get("hash_hex")
                    if _is_hex64(explicit):
                        digests.append(explicit)
                        continue
                digests.append(sha256_canonical(item))
            return digests
    keys = sorted(k for k in unsigned.keys() if k != "merkle_root")
    return [sha256_canonical({k: unsigned[k]}) for k in keys]


def _strip_envelope(envelope: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in envelope.items() if k != "crypto_envelope"}


def seal_ledger(
    payload: Mapping[str, Any],
    *,
    seed32: bytes | None = None,
    key_id: str = "pinforge-local",
    attestation_level: str = DEFAULT_ATTESTATION_LEVEL,
) -> dict[str, Any]:
    """Attach an RFC 8032 Ed25519 signature and RFC 6962 Merkle root to a ledger dict."""
    if not isinstance(payload, Mapping):
        raise TypeError("payload must be a mapping")
    unsigned = _strip_envelope(payload)
    if seed32 is None:
        seed32, pub32 = generate_keypair()
    else:
        pub32 = public_from_seed(seed32)

    m_root = merkle_root(_extract_ledger_leaf_digests(unsigned))
    unsigned["merkle_root"] = m_root

    cbytes = canonical_json_bytes(unsigned)
    sig64 = sign(seed32, cbytes)
    crypto_env = {
        "alg": ED25519_ALG,
        "key_id": key_id,
        "public_key_b64": b64_encode(pub32),
        "payload_sha256": sha256_bytes(cbytes),
        "merkle_root": m_root,
        "signature_b64": b64_encode(sig64),
        "pqc_reserved_alg": PQC_RESERVED_ALG,
        "pqc_pub_key_ref": None,
        "pqc_sig": None,
        "attestation_level": attestation_level,
    }
    return {**unsigned, "crypto_envelope": crypto_env}


def verify_ledger_report(
    envelope: Mapping[str, Any],
    *,
    expected_pub_b64: str | None = None,
) -> dict[str, Any]:
    """Strictly verify canonical digest, RFC 6962 Merkle root, and Ed25519 signature."""
    reasons: list[str] = []
    if not isinstance(envelope, Mapping):
        return {"valid": False, "reasons": ["envelope_not_mapping"]}
    crypto_env = envelope.get("crypto_envelope")
    if not isinstance(crypto_env, Mapping):
        return {"valid": False, "reasons": ["missing_crypto_envelope"]}

    if crypto_env.get("alg") != ED25519_ALG:
        reasons.append("unsupported_alg")
    if crypto_env.get("pqc_reserved_alg") != PQC_RESERVED_ALG:
        reasons.append("invalid_pqc_reserved_alg")
    if crypto_env.get("pqc_sig") is not None:
        reasons.append("unexpected_pqc_sig")

    pub_b64 = crypto_env.get("public_key_b64")
    sig_b64 = crypto_env.get("signature_b64")
    claimed_sha = crypto_env.get("payload_sha256")
    claimed_merkle = crypto_env.get("merkle_root")
    if not all(isinstance(x, str) for x in (pub_b64, sig_b64, claimed_sha, claimed_merkle)):
        return {"valid": False, "reasons": reasons + ["missing_envelope_fields"]}
    assert isinstance(pub_b64, str)
    assert isinstance(sig_b64, str)
    assert isinstance(claimed_sha, str)
    assert isinstance(claimed_merkle, str)

    if expected_pub_b64 is not None and pub_b64 != expected_pub_b64:
        reasons.append("public_key_mismatch")

    unsigned = _strip_envelope(envelope)
    try:
        cbytes = canonical_json_bytes(unsigned)
        actual_sha = sha256_bytes(cbytes)
        if actual_sha != claimed_sha:
            reasons.append("payload_sha256_mismatch")
        pub32 = b64_decode(pub_b64)
        sig64 = b64_decode(sig_b64)
    except (TypeError, ValueError):
        return {"valid": False, "reasons": reasons + ["malformed_canonical_or_base64"]}

    if not verify(pub32, cbytes, sig64):
        reasons.append("ed25519_signature_invalid")

    try:
        recomputed = merkle_root(_extract_ledger_leaf_digests(unsigned))
        if recomputed != claimed_merkle:
            reasons.append("merkle_root_mismatch")
        if "merkle_root" in unsigned and unsigned["merkle_root"] != claimed_merkle:
            reasons.append("payload_merkle_root_mismatch")
    except (TypeError, ValueError):
        reasons.append("malformed_merkle_digest")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "alg": ED25519_ALG,
        "payload_sha256": actual_sha,
        "merkle_root": claimed_merkle,
        "public_key_b64": pub_b64,
    }


def verify_ledger(
    envelope: Mapping[str, Any],
    *,
    expected_pub_b64: str | None = None,
) -> bool:
    """Return True iff envelope passes full SHA-256, Merkle root, and Ed25519 verification."""
    return bool(verify_ledger_report(envelope, expected_pub_b64=expected_pub_b64)["valid"])
