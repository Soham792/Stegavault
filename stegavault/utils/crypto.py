"""
stegavault.utils.crypto
-----------------------
All cryptographic operations for StegaVault.

Design principles
-----------------
* Zero custom crypto — every primitive comes from pycryptodome or Python stdlib.
* Argon2id for key derivation (memory-hard, resistant to GPU cracking).
* AES-256-GCM for authenticated encryption (provides confidentiality + integrity).
* Constant-time comparison for all key material to prevent timing oracles.
* Deniable encryption: two plaintexts from two passwords (decoy + real).

Wire format (encrypted payload)
--------------------------------
| Field          | Size       | Description                            |
|----------------|------------|----------------------------------------|
| salt           | 16 bytes   | Argon2id salt (random per embed)       |
| nonce          | 16 bytes   | AES-GCM nonce (random per embed)       |
| ciphertext     | variable   | AES-GCM encrypted payload              |
| tag            | 16 bytes   | AES-GCM authentication tag             |

Total overhead: 48 bytes per embedded payload.
"""

from __future__ import annotations

import os
import secrets
from typing import Final

from argon2.low_level import Type, hash_secret_raw
from Crypto.Cipher import AES

from stegavault.core.exceptions import CryptoError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SALT_LEN:  Final[int] = 16
NONCE_LEN: Final[int] = 16
TAG_LEN:   Final[int] = 16
KEY_LEN:   Final[int] = 32   # AES-256

# Argon2id parameters — OWASP 2024 recommended minimums
ARGON2_TIME_COST:   Final[int] = 3
ARGON2_MEMORY_COST: Final[int] = 65536   # 64 MiB
ARGON2_PARALLELISM: Final[int] = 4

OVERHEAD_BYTES: Final[int] = SALT_LEN + NONCE_LEN + TAG_LEN  # 48


# ---------------------------------------------------------------------------
# Key derivation
# ---------------------------------------------------------------------------

def derive_key(password: str, salt: bytes) -> bytes:
    """
    Derive a 256-bit key from *password* using Argon2id.

    Parameters
    ----------
    password:   User-supplied password (UTF-8).
    salt:       16-byte random salt.

    Returns
    -------
    32-byte derived key.
    """
    return hash_secret_raw(
        secret=password.encode("utf-8"),
        salt=salt,
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_COST,
        parallelism=ARGON2_PARALLELISM,
        hash_len=KEY_LEN,
        type=Type.ID,
    )


# ---------------------------------------------------------------------------
# Encryption / decryption
# ---------------------------------------------------------------------------

def encrypt_payload(plaintext: bytes, password: str) -> bytes:
    """
    Encrypt *plaintext* with AES-256-GCM using an Argon2id-derived key.

    Returns
    -------
    Bytes in the wire format: salt ‖ nonce ‖ ciphertext ‖ tag
    """
    salt  = secrets.token_bytes(SALT_LEN)
    nonce = secrets.token_bytes(NONCE_LEN)
    key   = derive_key(password, salt)

    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=TAG_LEN)
    ciphertext, tag = cipher.encrypt_and_digest(plaintext)

    return salt + nonce + ciphertext + tag


def decrypt_payload(blob: bytes, password: str) -> bytes:
    """
    Decrypt a blob produced by :func:`encrypt_payload`.

    Raises
    ------
    CryptoError
        If the authentication tag does not verify (wrong password, corruption,
        or tampering).
    """
    if len(blob) < OVERHEAD_BYTES:
        raise CryptoError(
            f"Blob too short ({len(blob)} bytes); minimum is {OVERHEAD_BYTES}."
        )

    salt       = blob[:SALT_LEN]
    nonce      = blob[SALT_LEN : SALT_LEN + NONCE_LEN]
    tag        = blob[-TAG_LEN:]
    ciphertext = blob[SALT_LEN + NONCE_LEN : -TAG_LEN]

    key = derive_key(password, salt)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=TAG_LEN)

    try:
        return cipher.decrypt_and_verify(ciphertext, tag)
    except ValueError as exc:
        raise CryptoError(
            "Decryption failed: authentication tag mismatch.  "
            "Check your password or stego file integrity."
        ) from exc


# ---------------------------------------------------------------------------
# Deniable dual-payload encryption
# ---------------------------------------------------------------------------

def encrypt_deniable(
    real_plaintext: bytes,
    real_password: str,
    decoy_plaintext: bytes,
    decoy_password: str,
) -> tuple[bytes, bytes]:
    """
    Produce two independent ciphertexts that look identical in structure.

    The extractor simply calls :func:`decrypt_payload` with whichever password
    it knows; each decrypts to the correct plaintext without revealing the other.

    Returns
    -------
    (real_blob, decoy_blob) — embed *real_blob* in the stego carrier.
    Under duress, reveal *decoy_password*; the extractor will produce
    *decoy_plaintext*, which is the cover story.

    Notes
    -----
    True deniability requires that *real_blob* and *decoy_blob* are the
    same length; pad *decoy_plaintext* with zeros if necessary.
    """
    target_len = max(len(real_plaintext), len(decoy_plaintext))
    real_padded  = real_plaintext.ljust(target_len, b"\x00")
    decoy_padded = decoy_plaintext.ljust(target_len, b"\x00")

    real_blob  = encrypt_payload(real_padded,  real_password)
    decoy_blob = encrypt_payload(decoy_padded, decoy_password)
    return real_blob, decoy_blob


# ---------------------------------------------------------------------------
# Bit-packing helpers (used by embedding methods)
# ---------------------------------------------------------------------------

def bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes to a list of individual bits (MSB first)."""
    bits: list[int] = []
    for byte in data:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    return bits


def bits_to_bytes(bits: list[int]) -> bytes:
    """Convert a list of bits (MSB first) back to bytes."""
    if len(bits) % 8 != 0:
        # Pad with zeros to next byte boundary
        bits = bits + [0] * (8 - len(bits) % 8)
    result = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for shift, bit in zip(range(7, -1, -1), bits[i : i + 8]):
            byte |= bit << shift
        result.append(byte)
    return bytes(result)


def constant_time_compare(a: bytes, b: bytes) -> bool:
    """Constant-time bytes comparison to prevent timing side-channels."""
    return secrets.compare_digest(a, b)
