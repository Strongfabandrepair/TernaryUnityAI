"""BitNet b1.58-style Balanced Ternary Quantizer & 5-Trit/Byte Base-3 Depth Codec.

Packs 5 balanced trits `{-1, 0, +1}` into each byte (`3^5 = 243 <= 256`, 1.6 bits/trit =
20x smaller than raw FP32) with per-tile centering + AbsMean scaling and optional
SECDED GF(3) error-correction protection for resilient node-to-node / Unity depth transport.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ternary_ai.ternary_core.ecc import (
    CODEWORD_TRITS,
    DATA_TRITS,
    decode_secded,
    encode_secded,
)

_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


@dataclass
class TernaryPacket:
    """Quantized & 5-trit/byte packed balanced ternary tensor representation."""

    packed_bytes: bytes
    shape: tuple[int, ...]
    tile_size: int
    scales: np.ndarray  # float32 per-tile scale factors
    means: np.ndarray  # float32 per-tile means (centers non-negative depth to {-1,0,+1})
    ecc_enabled: bool = False

    @property
    def trit_count(self) -> int:
        return int(math.prod(self.shape))


def pack_trits_5_per_byte(trits: np.ndarray | Sequence[int]) -> bytes:
    """Pack balanced trits `{-1, 0, +1}` at 5 trits per byte (`3^5 = 243 <= 256`)."""
    arr = np.asarray(trits, dtype=np.int8).reshape(-1)
    if arr.size == 0:
        return b""
    if np.any((arr < -1) | (arr > 1)):
        raise ValueError("All trits must be in {-1, 0, +1}")

    # Map {-1, 0, +1} -> {0, 1, 2}
    digits = (arr + 1).astype(np.uint16)
    rem = digits.size % 5
    if rem:
        pad = 5 - rem
        # Pad with digit 1 (balanced trit 0)
        digits = np.concatenate([digits, np.ones(pad, dtype=np.uint16)])

    groups = digits.reshape(-1, 5)
    packed = (groups * _POW3).sum(axis=1).astype(np.uint8)
    return packed.tobytes()


def unpack_trits_5_per_byte(data: bytes | bytearray | memoryview, count: int) -> np.ndarray:
    """Unpack `count` balanced trits `{-1, 0, +1}` from a 5-trit/byte packed buffer."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if count == 0:
        return np.empty(0, dtype=np.int8)

    packed = np.frombuffer(data, dtype=np.uint8)
    needed_bytes = (count + 4) // 5
    if packed.size < needed_bytes:
        raise ValueError(
            f"Insufficient packed bytes: need {needed_bytes} for {count} trits, got {packed.size}"
        )
    if np.any(packed[:needed_bytes] >= 243):
        raise ValueError("Corrupt 5-trit/byte payload: found byte value >= 243")

    vals = packed[:needed_bytes].astype(np.uint16)
    out = np.empty((needed_bytes, 5), dtype=np.int8)
    for k in range(5):
        out[:, k] = (vals % 3).astype(np.int8) - 1
        vals //= 3

    return out.reshape(-1)[:count].copy()


def _quantize_tile(tile: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Quantize one float32 tile using centered AbsMean + Lloyd-Max balanced ternary refinement."""
    mean = float(np.mean(tile))
    centered = tile - mean
    abs_mean = float(np.mean(np.abs(centered)))
    if abs_mean < 1e-8:
        return np.zeros(tile.size, dtype=np.int8), 0.0, mean

    c_flat = centered.reshape(-1)
    q = np.clip(np.round(centered / (abs_mean + 1e-8)), -1.0, 1.0).astype(np.int8)
    q_flat = q.reshape(-1)
    nz_energy = float(np.dot(q_flat.astype(np.float32), q_flat.astype(np.float32)))
    if nz_energy > 0.0:
        # Optimal least-squares tile reconstruction scale for the AbsMean ternary assignment
        scale = float(np.dot(c_flat, q_flat.astype(np.float32)) / nz_energy)
    else:
        scale = abs_mean

    # 2 Lloyd-Max refinement steps optimizing thresholds (+-0.5 * scale) & least-squares scale
    for _ in range(2):
        if scale <= 1e-8:
            break
        half_t = 0.5 * abs(scale)
        q_new = np.where(
            c_flat > half_t, 1, np.where(c_flat < -half_t, -1, 0)
        ).astype(np.int8)
        nz_new = float(np.dot(q_new.astype(np.float32), q_new.astype(np.float32)))
        if nz_new <= 0.0 or np.array_equal(q_new, q_flat):
            break
        q_flat = q_new
        scale = float(np.dot(c_flat, q_flat.astype(np.float32)) / nz_new)

    return q_flat, scale, mean


def quantize_ternary(arr: np.ndarray, tile_size: int = 32) -> TernaryPacket:
    """Quantize a float array into balanced trits `{-1, 0, +1}` per tile and pack 5 trits/byte."""
    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}")
    src = np.asarray(arr, dtype=np.float32)
    shape = tuple(int(d) for d in src.shape)
    if src.size == 0:
        return TernaryPacket(
            packed_bytes=b"",
            shape=shape,
            tile_size=tile_size,
            scales=np.empty(0, dtype=np.float32),
            means=np.empty(0, dtype=np.float32),
        )

    trit_chunks: list[np.ndarray] = []
    scales: list[float] = []
    means: list[float] = []

    if src.ndim == 2:
        h, w = shape
        for y in range(0, h, tile_size):
            for x in range(0, w, tile_size):
                tile = src[y : y + tile_size, x : x + tile_size]
                q, scale, mean = _quantize_tile(tile)
                trit_chunks.append(q)
                scales.append(scale)
                means.append(mean)
    else:
        flat = src.reshape(-1)
        chunk_len = tile_size * tile_size
        for start in range(0, flat.size, chunk_len):
            tile = flat[start : start + chunk_len]
            q, scale, mean = _quantize_tile(tile)
            trit_chunks.append(q)
            scales.append(scale)
            means.append(mean)

    all_trits = np.concatenate(trit_chunks)
    packed = pack_trits_5_per_byte(all_trits)
    return TernaryPacket(
        packed_bytes=packed,
        shape=shape,
        tile_size=tile_size,
        scales=np.asarray(scales, dtype=np.float32),
        means=np.asarray(means, dtype=np.float32),
    )


def dequantize_ternary(packet: TernaryPacket) -> np.ndarray:
    """Reconstruct a `float32` array from a `TernaryPacket`."""
    total = packet.trit_count
    if total == 0:
        return np.empty(packet.shape, dtype=np.float32)

    trits = unpack_trits_5_per_byte(packet.packed_bytes, total)
    scales = np.asarray(packet.scales, dtype=np.float32)
    means = (
        np.asarray(packet.means, dtype=np.float32)
        if packet.means.size == scales.size
        else np.zeros_like(scales)
    )

    if len(packet.shape) == 2:
        h, w = packet.shape
        out = np.empty((h, w), dtype=np.float32)
        offset = 0
        tile_idx = 0
        ts = packet.tile_size
        for y in range(0, h, ts):
            th = min(ts, h - y)
            for x in range(0, w, ts):
                tw = min(ts, w - x)
                n = th * tw
                q_tile = trits[offset : offset + n].reshape(th, tw).astype(np.float32)
                out[y : y + th, x : x + tw] = means[tile_idx] + scales[tile_idx] * q_tile
                offset += n
                tile_idx += 1
        return out

    out_flat = np.empty(total, dtype=np.float32)
    chunk_len = packet.tile_size * packet.tile_size
    offset = 0
    tile_idx = 0
    while offset < total:
        n = min(chunk_len, total - offset)
        q_tile = trits[offset : offset + n].astype(np.float32)
        out_flat[offset : offset + n] = means[tile_idx] + scales[tile_idx] * q_tile
        offset += n
        tile_idx += 1
    return out_flat.reshape(packet.shape)


def _ecc_protect_trits(trits: np.ndarray) -> bytes:
    """Protect a flat trit stream in 27-trit blocks with 7-trit SECDED parity, then pack 5/byte."""
    flat = trits.reshape(-1)
    n_blocks = (flat.size + DATA_TRITS - 1) // DATA_TRITS
    ecc_trits = np.empty(n_blocks * CODEWORD_TRITS, dtype=np.int8)
    for b in range(n_blocks):
        start = b * DATA_TRITS
        chunk = flat[start : start + DATA_TRITS]
        if chunk.size < DATA_TRITS:
            padded = np.zeros(DATA_TRITS, dtype=np.int8)
            padded[: chunk.size] = chunk
            chunk = padded
        cw = encode_secded(chunk.tolist())
        ecc_trits[b * CODEWORD_TRITS : (b + 1) * CODEWORD_TRITS] = cw
    return pack_trits_5_per_byte(ecc_trits)


def _ecc_recover_trits(packed_ecc: bytes, orig_trit_count: int) -> tuple[np.ndarray, int]:
    """Unpack and SECDED-decode an ECC-protected trit stream, returning `(trits, corrected_count)`."""
    n_blocks = (orig_trit_count + DATA_TRITS - 1) // DATA_TRITS
    total_ecc_trits = n_blocks * CODEWORD_TRITS
    ecc_trits = unpack_trits_5_per_byte(packed_ecc, total_ecc_trits)
    recovered = np.empty(n_blocks * DATA_TRITS, dtype=np.int8)
    corrected = 0
    for b in range(n_blocks):
        cw = ecc_trits[b * CODEWORD_TRITS : (b + 1) * CODEWORD_TRITS].tolist()
        res = decode_secded(cw, raise_on_double=True)
        if res.status == "corrected":
            corrected += 1
        recovered[b * DATA_TRITS : (b + 1) * DATA_TRITS] = res.word.trits
    return recovered[:orig_trit_count].copy(), corrected


def _compute_psnr_db(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float32)
    rec = np.asarray(reconstructed, dtype=np.float32)
    mse = float(np.mean((ref - rec) ** 2))
    if mse <= 1e-12:
        return 99.99
    data_range = max(1.0, float(np.max(ref) - np.min(ref)))
    psnr = 10.0 * math.log10((data_range * data_range) / mse)
    return round(min(psnr, 99.99), 3)


def encode_depth_ternary(
    depth: np.ndarray,
    use_ecc: bool = False,
    tile_size: int = 32,
) -> dict[str, Any]:
    """Encode a 2D depth map into a JSON-serializable 5-trit/byte balanced ternary packet."""
    depth_f32 = np.asarray(depth, dtype=np.float32)
    packet = quantize_ternary(depth_f32, tile_size=tile_size)
    reconstructed = dequantize_ternary(packet)

    if use_ecc:
        raw_trits = unpack_trits_5_per_byte(packet.packed_bytes, packet.trit_count)
        payload = _ecc_protect_trits(raw_trits)
    else:
        payload = packet.packed_bytes

    orig_bytes = int(depth_f32.nbytes)
    packed_bytes = len(payload)
    compression_ratio = round(orig_bytes / max(packed_bytes, 1), 4)
    psnr_db = _compute_psnr_db(depth_f32, reconstructed)

    return {
        "payload_b64": base64.b64encode(payload).decode("ascii"),
        "shape": list(packet.shape),
        "tile_size": int(packet.tile_size),
        "scales": [round(float(s), 6) for s in packet.scales.tolist()],
        "means": [round(float(m), 6) for m in packet.means.tolist()],
        "orig_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": compression_ratio,
        "psnr_db": psnr_db,
        "ecc_enabled": bool(use_ecc),
    }


def decode_depth_ternary(encoded: dict[str, Any]) -> np.ndarray:
    """Decode a dictionary produced by `encode_depth_ternary` back into a `float32` depth map."""
    payload = base64.b64decode(encoded["payload_b64"])
    shape = tuple(int(d) for d in encoded["shape"])
    tile_size = int(encoded.get("tile_size", 32))
    scales = np.asarray(encoded["scales"], dtype=np.float32)
    means_raw = encoded.get("means")
    means = (
        np.asarray(means_raw, dtype=np.float32)
        if means_raw is not None
        else np.zeros_like(scales)
    )
    ecc_enabled = bool(encoded.get("ecc_enabled", False))

    if ecc_enabled:
        trit_count = int(math.prod(shape))
        recovered_trits, _ = _ecc_recover_trits(payload, trit_count)
        packed = pack_trits_5_per_byte(recovered_trits)
    else:
        packed = payload

    packet = TernaryPacket(
        packed_bytes=packed,
        shape=shape,
        tile_size=tile_size,
        scales=scales,
        means=means,
        ecc_enabled=ecc_enabled,
    )
    return dequantize_ternary(packet)
