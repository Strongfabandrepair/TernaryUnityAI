"""BitNet b1.58-style Balanced Ternary Quantizer & 5-Trit/Byte Base-3 Depth Codec.

Packs 5 balanced trits `{-1, 0, +1}` into each byte (`3^5 = 243 <= 256`, 1.6 bits/trit =
20x smaller than raw FP32) with per-tile centering + AbsMean scaling and optional
SECDED GF(3) error-correction protection for resilient node-to-node / Unity depth transport.
"""

from __future__ import annotations

import base64
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ternary_ai.ternary_core.ecc import (
    CODEWORD_TRITS,
    DATA_TRITS,
    decode_secded_batch,
    encode_secded_batch,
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


def _quantize_tiles_batch(tiles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized centered AbsMean + Lloyd-Max balanced ternary quantization over ``(N, K)`` tiles."""
    n_tiles, k_len = tiles.shape
    means = tiles.mean(axis=1, dtype=np.float32)
    centered = tiles - means[:, None]
    abs_means = np.mean(np.abs(centered), axis=1)

    q = np.clip(np.round(centered / (abs_means[:, None] + 1e-8)), -1.0, 1.0).astype(np.int8)
    qf = q.astype(np.float32)
    nz_energy = np.sum(qf * qf, axis=1)
    scales = np.where(
        abs_means < 1e-8,
        0.0,
        np.where(nz_energy > 0.0, np.sum(centered * qf, axis=1) / np.maximum(nz_energy, 1e-8), abs_means),
    ).astype(np.float32)

    for _ in range(2):
        active = scales > 1e-8
        if not np.any(active):
            break
        half_t = (0.5 * np.abs(scales))[:, None]
        q_new = np.where(centered > half_t, 1, np.where(centered < -half_t, -1, 0)).astype(np.int8)
        qf_new = q_new.astype(np.float32)
        nz_new = np.sum(qf_new * qf_new, axis=1)
        changed = active & (nz_new > 0.0) & np.any(q_new != q, axis=1)
        if not np.any(changed):
            break
        q[changed] = q_new[changed]
        scales[changed] = (np.sum(centered[changed] * qf_new[changed], axis=1) / nz_new[changed]).astype(np.float32)

    zero_tiles = abs_means < 1e-8
    if np.any(zero_tiles):
        q[zero_tiles] = 0
        scales[zero_tiles] = 0.0
    return q, scales, means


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

    if src.ndim == 2:
        h, w = shape
        if h % tile_size == 0 and w % tile_size == 0:
            nh, nw = h // tile_size, w // tile_size
            tiles = (
                src.reshape(nh, tile_size, nw, tile_size)
                .transpose(0, 2, 1, 3)
                .reshape(nh * nw, tile_size * tile_size)
            )
            q_all, scales_arr, means_arr = _quantize_tiles_batch(tiles)
            packed = pack_trits_5_per_byte(q_all.reshape(-1))
            return TernaryPacket(
                packed_bytes=packed,
                shape=shape,
                tile_size=tile_size,
                scales=scales_arr.astype(np.float32),
                means=means_arr.astype(np.float32),
            )
        trit_chunks: list[np.ndarray] = []
        scales: list[float] = []
        means: list[float] = []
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
        trit_chunks = []
        scales = []
        means = []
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
        ts = packet.tile_size
        if h % ts == 0 and w % ts == 0:
            nh, nw = h // ts, w // ts
            q_tiles = trits.reshape(nh * nw, ts * ts).astype(np.float32)
            rec = means[:, None] + scales[:, None] * q_tiles
            return (
                rec.reshape(nh, nw, ts, ts)
                .transpose(0, 2, 1, 3)
                .reshape(h, w)
                .astype(np.float32)
            )
        out = np.empty((h, w), dtype=np.float32)
        offset = 0
        tile_idx = 0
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
    flat = np.asarray(trits, dtype=np.int8).reshape(-1)
    if flat.size == 0:
        return b""
    rem = flat.size % DATA_TRITS
    if rem:
        flat = np.concatenate([flat, np.zeros(DATA_TRITS - rem, dtype=np.int8)])
    blocks = flat.reshape(-1, DATA_TRITS)
    ecc_trits = encode_secded_batch(blocks).reshape(-1)
    return pack_trits_5_per_byte(ecc_trits)


def _ecc_recover_trits(packed_ecc: bytes, orig_trit_count: int) -> tuple[np.ndarray, int]:
    """Unpack and SECDED-decode an ECC-protected trit stream, returning `(trits, corrected_count)`."""
    if orig_trit_count == 0:
        return np.empty(0, dtype=np.int8), 0
    n_blocks = (orig_trit_count + DATA_TRITS - 1) // DATA_TRITS
    total_ecc_trits = n_blocks * CODEWORD_TRITS
    ecc_trits = unpack_trits_5_per_byte(packed_ecc, total_ecc_trits).reshape(n_blocks, CODEWORD_TRITS)
    data_blocks, corrected = decode_secded_batch(ecc_trits, raise_on_double=True)
    return data_blocks.reshape(-1)[:orig_trit_count].copy(), corrected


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


def encode_ternary_mask(
    mask: np.ndarray,
    *,
    use_ecc: bool = False,
) -> dict[str, Any]:
    """Losslessly pack a discrete `{-1, 0, +1}` Ternary Topology Mask at 5 trits/byte (+ optional ECC)."""
    m = np.asarray(mask, dtype=np.int8)
    if np.any((m < -1) | (m > 1)):
        raise ValueError("Ternary mask values must be strictly in {-1, 0, +1}")
    flat = m.reshape(-1)
    if use_ecc:
        payload = _ecc_protect_trits(flat)
    else:
        payload = pack_trits_5_per_byte(flat)
    orig_bytes = int(m.nbytes)
    packed_bytes = len(payload)
    return {
        "payload_b64": base64.b64encode(payload).decode("ascii"),
        "shape": [int(d) for d in m.shape],
        "orig_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": round(orig_bytes / max(packed_bytes, 1), 4),
        "psnr_db": 99.99,
        "ecc_enabled": bool(use_ecc),
    }


def decode_ternary_mask(encoded: dict[str, Any]) -> np.ndarray:
    """Losslessly decode a packed `{-1, 0, +1}` Ternary Topology Mask."""
    payload = base64.b64decode(encoded["payload_b64"])
    shape = tuple(int(d) for d in encoded["shape"])
    count = int(math.prod(shape))
    if bool(encoded.get("ecc_enabled", False)):
        trits, _ = _ecc_recover_trits(payload, count)
    else:
        trits = unpack_trits_5_per_byte(payload, count)
    return trits.reshape(shape).astype(np.int8)


def encode_depth_hybrid_stream(
    depth: np.ndarray,
    *,
    use_ecc: bool = False,
    tile_size: int = 32,
) -> dict[str, Any]:
    """Post-mesh hybrid streaming codec: delta-zlib float16 base + 5-trit/byte ternary residual.

    Preserves >65 dB depth fidelity for Quest 3 / remote RPC streaming without ever
    degrading or mutating the master float32 geometry pipeline.
    """
    depth_f32 = np.asarray(depth, dtype=np.float32)
    base_f16 = np.clip(depth_f32, -65504.0, 65504.0).astype(np.float16)
    flat_u16 = base_f16.view(np.uint16).reshape(-1)
    delta_u16 = np.empty_like(flat_u16)
    if flat_u16.size > 0:
        delta_u16[0] = flat_u16[0]
        if flat_u16.size > 1:
            delta_u16[1:] = flat_u16[1:] - flat_u16[:-1]
    base_bytes = zlib.compress(delta_u16.tobytes(), level=6)

    residual = (depth_f32 - base_f16.astype(np.float32)).astype(np.float32)
    res_pkt = quantize_ternary(residual, tile_size=tile_size)
    res_rec = dequantize_ternary(res_pkt)

    if use_ecc:
        raw_trits = unpack_trits_5_per_byte(res_pkt.packed_bytes, res_pkt.trit_count)
        res_payload = _ecc_protect_trits(raw_trits)
    else:
        res_payload = res_pkt.packed_bytes

    reconstructed = base_f16.astype(np.float32) + res_rec
    orig_bytes = int(depth_f32.nbytes)
    packed_bytes = len(base_bytes) + len(res_payload)
    return {
        "base_b64": base64.b64encode(base_bytes).decode("ascii"),
        "payload_b64": base64.b64encode(res_payload).decode("ascii"),
        "shape": list(res_pkt.shape),
        "tile_size": int(res_pkt.tile_size),
        "scales": [round(float(s), 7) for s in res_pkt.scales.tolist()],
        "means": [round(float(m), 7) for m in res_pkt.means.tolist()],
        "orig_bytes": orig_bytes,
        "packed_bytes": packed_bytes,
        "compression_ratio": round(orig_bytes / max(packed_bytes, 1), 4),
        "psnr_db": _compute_psnr_db(depth_f32, reconstructed),
        "ecc_enabled": bool(use_ecc),
    }


def decode_depth_hybrid_stream(encoded: dict[str, Any]) -> np.ndarray:
    """Decode a hybrid float16-base + 5-trit/byte ternary residual stream back into float32."""
    shape = tuple(int(d) for d in encoded["shape"])
    base_raw = zlib.decompress(base64.b64decode(encoded["base_b64"]))
    delta_u16 = np.frombuffer(base_raw, dtype=np.uint16)
    flat_u16 = np.cumsum(delta_u16, dtype=np.uint16)
    base_f32 = flat_u16.view(np.float16).reshape(shape).astype(np.float32)

    res_pkt = decode_depth_ternary(encoded)
    return (base_f32 + res_pkt).astype(np.float32)
