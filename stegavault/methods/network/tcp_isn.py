"""
stegavault.methods.network.tcp_isn
------------------------------------
Network Steganography: TCP Initial Sequence Number (ISN) Covert Channel.

Theory
------
The TCP Initial Sequence Number (ISN) is a 32-bit value chosen by the sender
when establishing a connection. RFC 793 requires it to be "unpredictable" but
does not mandate any entropy source, meaning it is traditionally chosen by the
OS. This creates a 32-bit covert channel: a sender can encode data into the ISN
of each SYN packet, while the receiver reads the ISN field and decodes it.

Capacity: 32 bits per TCP connection (4 bytes per handshake).

Method
------
1. EMBED:  Split payload into 32-bit chunks. For each chunk, craft a TCP SYN
           packet where the ISN field encodes the chunk. The payload is XOR'd
           with a per-packet keystream derived from SHA-256(password + seq_num)
           to prevent detection by an attacker who observes the traffic.

2. EXTRACT: Sniff SYN packets from a known source IP, strip the keystream, and
            reconstruct the payload from the sequence of ISN values.

Carrier Format (pcap)
---------------------
This implementation works with PCAP files as input/output carriers:
  - Embed: Takes a pcap of clean TCP SYN packets and modifies their ISN fields.
  - Extract: Reads ISN fields from SYN packets in a pcap file.

This allows off-line use (no raw socket privileges required for testing).
For live capture, the CLI `stegavault embed --carrier network` mode would
require root/administrator privileges to send raw packets (future work).

Security Properties
-------------------
- XOR keystream from SHA-256 makes the ISN look uniformly random to a
  passive observer — indistinguishable from normal OS-generated ISNs.
- Without the password the attacker cannot remove the keystream.
- Vulnerable if the adversary performs a timing/ordering attack on sessions;
  mitigated by embedding across sessions with random inter-packet delays.

References
----------
* Murdoch, S.J. & Lewis, S. (2005). Embedding covert channels into TCP/IP.
  In: Information Hiding, LNCS 3727, pp. 247–261. Springer, Berlin.
* Ahsan, K. & Kundur, D. (2002). Practical Data Hiding in TCP/IP.
  Workshop on Multimedia Security at ACM Multimedia. (Phase-space ISN method.)
"""

from __future__ import annotations

import hashlib
import io
import struct
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from stegavault.core.base_method import BaseMethod
from stegavault.core.models import (
    CapacityReport,
    EmbedConfig,
    EmbedMethod,
    SecurityLevel,
)
from stegavault.methods.registry import register_method
from stegavault.utils.crypto import bits_to_bytes, bytes_to_bits

# Magic marker written into the first ISN (low 16 bits) to enable auto-detect
_MAGIC = 0x5756  # 'WV' for StegaVault

# Per-security-level payload embedding rates (ISNs used per total ISNs)
_PAYLOAD_FRACTIONS: dict[SecurityLevel, float] = {
    SecurityLevel.LOW:    1.00,   # use ALL ISNs
    SecurityLevel.MEDIUM: 0.50,   # use every other ISN
    SecurityLevel.HIGH:   0.25,   # use 1 in 4 ISNs
}


# ---------------------------------------------------------------------------
# Minimal pcap reader / writer (no scapy dependency)
# ---------------------------------------------------------------------------

_PCAP_GLOBAL_HDR_FMT = "<IHHiIII"   # magic, vmaj, vmin, thiszone, sigfigs, snaplen, network
_PCAP_PKT_HDR_FMT    = "<IIII"       # ts_sec, ts_usec, incl_len, orig_len

_PCAP_MAGIC    = 0xA1B2C3D4
_PCAP_SNAPLEN  = 65535
_PCAP_NETWORK  = 1   # Ethernet

_ETHERNET_HDR  = 14  # bytes
_IP_MIN_HDR    = 20  # bytes
_TCP_MIN_HDR   = 20  # bytes


class _PcapReader:
    """Minimal pcap reader that yields raw packet bytes."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)
        hdr = self._buf.read(struct.calcsize(_PCAP_GLOBAL_HDR_FMT))
        if len(hdr) < struct.calcsize(_PCAP_GLOBAL_HDR_FMT):
            raise ValueError("Truncated pcap file — cannot read global header.")
        fields = struct.unpack(_PCAP_GLOBAL_HDR_FMT, hdr)
        if fields[0] not in (0xA1B2C3D4, 0xD4C3B2A1):
            raise ValueError("Not a valid pcap file (magic mismatch).")
        self.snaplen = fields[5]

    def __iter__(self):  # noqa: ANN204
        pkt_hdr_size = struct.calcsize(_PCAP_PKT_HDR_FMT)
        while True:
            hdr_bytes = self._buf.read(pkt_hdr_size)
            if not hdr_bytes:
                break
            if len(hdr_bytes) < pkt_hdr_size:
                break
            ts_sec, ts_usec, incl_len, orig_len = struct.unpack(_PCAP_PKT_HDR_FMT, hdr_bytes)
            pkt_data = self._buf.read(incl_len)
            yield ts_sec, ts_usec, incl_len, orig_len, bytearray(pkt_data)


class _PcapWriter:
    """Minimal pcap writer."""

    def __init__(self) -> None:
        self._buf = io.BytesIO()
        self._buf.write(struct.pack(
            _PCAP_GLOBAL_HDR_FMT,
            _PCAP_MAGIC, 2, 4, 0, 0, _PCAP_SNAPLEN, _PCAP_NETWORK,
        ))

    def write_packet(self, ts_sec: int, ts_usec: int, data: bytes) -> None:
        incl_len = len(data)
        self._buf.write(struct.pack(_PCAP_PKT_HDR_FMT, ts_sec, ts_usec, incl_len, incl_len))
        self._buf.write(data)

    def getvalue(self) -> bytes:
        return self._buf.getvalue()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tcp_checksum(pseudo_header: bytes, tcp_segment: bytes) -> int:
    """Compute RFC 793 TCP checksum over pseudo-header + segment."""
    data = pseudo_header + tcp_segment
    if len(data) % 2:
        data += b"\x00"
    total = 0
    for i in range(0, len(data), 2):
        word = (data[i] << 8) + data[i + 1]
        total += word
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def _ip_checksum(header: bytes) -> int:
    """Compute RFC 791 IP header checksum."""
    if len(header) % 2:
        header += b"\x00"
    total = 0
    for i in range(0, len(header), 2):
        word = (header[i] << 8) + header[i + 1]
        total += word
    while total >> 16:
        total = (total & 0xFFFF) + (total >> 16)
    return ~total & 0xFFFF


def _keystream_word(password: str, seq_num: int) -> int:
    """Generate a 32-bit keystream word for packet number *seq_num*."""
    digest = hashlib.sha256(f"tcp_isn:{password}:{seq_num}".encode()).digest()
    return struct.unpack(">I", digest[:4])[0]


def _is_tcp_syn(pkt: bytes) -> bool:
    """Return True if *pkt* is an Ethernet/IP/TCP SYN packet."""
    if len(pkt) < _ETHERNET_HDR + _IP_MIN_HDR + _TCP_MIN_HDR:
        return False
    eth_type = struct.unpack(">H", pkt[12:14])[0]
    if eth_type != 0x0800:   # IPv4
        return False
    ip_proto = pkt[_ETHERNET_HDR + 9]
    if ip_proto != 6:         # TCP
        return False
    ihl = (pkt[_ETHERNET_HDR] & 0x0F) * 4
    tcp_offset = _ETHERNET_HDR + ihl
    if len(pkt) < tcp_offset + _TCP_MIN_HDR:
        return False
    flags = pkt[tcp_offset + 13]
    return bool(flags & 0x02) and not bool(flags & 0x10)  # SYN=1, ACK=0


def _get_isn(pkt: bytes) -> int:
    """Extract the ISN (32-bit) from an Ethernet/IP/TCP packet."""
    ihl = (pkt[_ETHERNET_HDR] & 0x0F) * 4
    tcp_offset = _ETHERNET_HDR + ihl
    return struct.unpack(">I", pkt[tcp_offset + 4:tcp_offset + 8])[0]


def _set_isn(pkt: bytearray, new_isn: int) -> bytearray:
    """Set the ISN in a TCP packet and recompute checksums."""
    ihl = (pkt[_ETHERNET_HDR] & 0x0F) * 4
    tcp_offset = _ETHERNET_HDR + ihl

    # Set ISN
    struct.pack_into(">I", pkt, tcp_offset + 4, new_isn)

    # Recompute TCP checksum
    struct.pack_into(">H", pkt, tcp_offset + 16, 0)
    ip_total_len = struct.unpack(">H", pkt[_ETHERNET_HDR + 2:_ETHERNET_HDR + 4])[0]
    tcp_len = ip_total_len - ihl
    src_ip = bytes(pkt[_ETHERNET_HDR + 12:_ETHERNET_HDR + 16])
    dst_ip = bytes(pkt[_ETHERNET_HDR + 16:_ETHERNET_HDR + 20])
    pseudo = src_ip + dst_ip + b"\x00\x06" + struct.pack(">H", tcp_len)
    tcp_seg = bytes(pkt[tcp_offset:tcp_offset + tcp_len])
    new_chk = _tcp_checksum(pseudo, tcp_seg)
    struct.pack_into(">H", pkt, tcp_offset + 16, new_chk)

    # Recompute IP header checksum
    struct.pack_into(">H", pkt, _ETHERNET_HDR + 10, 0)
    ip_hdr = bytes(pkt[_ETHERNET_HDR:_ETHERNET_HDR + ihl])
    new_ip_chk = _ip_checksum(ip_hdr)
    struct.pack_into(">H", pkt, _ETHERNET_HDR + 10, new_ip_chk)

    return pkt


# ---------------------------------------------------------------------------
# Method class
# ---------------------------------------------------------------------------

@register_method
class TcpIsnMethod(BaseMethod):
    """
    Network steganography via TCP Initial Sequence Number covert channel.

    Encodes 32 bits per TCP SYN packet by replacing the ISN with
    XOR-keystream-encrypted payload data. Works with PCAP files as
    the carrier format (no raw sockets needed for testing).
    """

    method_id    = EmbedMethod.TCP_ISN
    display_name = "TCP ISN Covert Channel"
    description  = (
        "Hides data in TCP Initial Sequence Numbers of SYN packets in a PCAP "
        "file. Uses SHA-256 keystream XOR to make ISNs indistinguishable from "
        "OS-generated values. 32 bits per connection. (Murdoch & Lewis, 2005)"
    )
    supported_carriers = frozenset({"pcap"})

    # ------------------------------------------------------------------
    # capacity
    # ------------------------------------------------------------------

    def capacity(
        self,
        image: NDArray[np.uint8],
        security_level: SecurityLevel = SecurityLevel.MEDIUM,
    ) -> CapacityReport:
        raw = bytes(image)
        syn_count = 0
        try:
            reader = _PcapReader(raw)
            for _, _, incl_len, _, pkt in reader:
                if _is_tcp_syn(bytes(pkt)):
                    syn_count += 1
        except Exception:
            syn_count = 0

        frac = _PAYLOAD_FRACTIONS[security_level]
        usable_syns = int(syn_count * frac)
        max_bits = syn_count * 32
        safe_bits = usable_syns * 32

        return CapacityReport(
            method=self.method_id,
            max_bits=max_bits,
            safe_bits=safe_bits,
            security_level=security_level,
            psnr_estimate_db=100.0,
            ssim_estimate=1.0,
            notes=[
                f"PCAP contains {syn_count} TCP SYN packets.",
                f"32 bits per SYN → {max_bits // 8} bytes max capacity.",
                "Keystream XOR makes ISNs look uniformly random.",
            ],
        )

    # ------------------------------------------------------------------
    # embed
    # ------------------------------------------------------------------

    def embed(
        self,
        image: NDArray[np.uint8],
        payload_bits: list[int],
        config: EmbedConfig,
    ) -> NDArray[np.uint8]:
        raw = bytes(image)
        cap = self.capacity(image, config.security_level)
        self._validate_capacity(payload_bits, cap)

        reader = _PcapReader(raw)
        writer = _PcapWriter()
        frac = _PAYLOAD_FRACTIONS[config.security_level]

        syn_index = 0   # global SYN counter
        embed_idx = 0   # bit pointer

        for ts_sec, ts_usec, incl_len, orig_len, pkt in reader:
            if _is_tcp_syn(bytes(pkt)) and embed_idx < len(payload_bits):
                # Only embed in the fraction selected by security_level
                # Use a stable selection rule consistent with extract()
                if syn_index == 0 or int(syn_index * frac) > int((syn_index - 1) * frac):
                    chunk = payload_bits[embed_idx:embed_idx + 32]
                    if chunk:
                        chunk += [0] * (32 - len(chunk))
                        word = 0
                        for b in chunk:
                            word = (word << 1) | b
                        ks = _keystream_word(config.password, syn_index)
                        encrypted_isn = (word ^ ks) & 0xFFFFFFFF
                        pkt = _set_isn(pkt, encrypted_isn)
                        embed_idx += 32
                syn_index += 1
            writer.write_packet(ts_sec, ts_usec, bytes(pkt))

        out_bytes = writer.getvalue()
        return np.frombuffer(out_bytes, dtype=np.uint8).copy()

    # ------------------------------------------------------------------
    # extract
    # ------------------------------------------------------------------

    def extract(
        self,
        image: NDArray[np.uint8],
        config: EmbedConfig,
    ) -> list[int]:
        raw = bytes(image)
        frac = _PAYLOAD_FRACTIONS[config.security_level]

        bits: list[int] = []
        syn_index = 0

        try:
            reader = _PcapReader(raw)
            for _, _, incl_len, _, pkt in reader:
                if _is_tcp_syn(bytes(pkt)):
                    if syn_index == 0 or int(syn_index * frac) > int((syn_index - 1) * frac):
                        isn = _get_isn(bytes(pkt))
                        ks  = _keystream_word(config.password, syn_index)
                        word = (isn ^ ks) & 0xFFFFFFFF
                        for shift in range(31, -1, -1):
                            bits.append((word >> shift) & 1)
                    syn_index += 1
        except Exception:
            pass

        return bits
