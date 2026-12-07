"""Balanced Ternary SECDED (Single-Error Correcting, Double-Error Detecting) ECC Memory.

Constructs a systematic linear code over GF(3) protecting 27-trit `Word` values with
7 parity trits (34-trit codewords, minimum Hamming distance d_min >= 4).
Every 1-trit error across all 34 positions (data or parity) has a unique non-zero syndrome
and is corrected deterministically; every 2-trit error produces a non-zero syndrome outside
the single-error table and is detected as uncorrectable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ternary_ai.ternary_core.trit import WORD_TRITS, Word, validate_trit

DATA_TRITS: int = WORD_TRITS  # 27
PARITY_TRITS: int = 7
CODEWORD_TRITS: int = DATA_TRITS + PARITY_TRITS  # 34


def _bal_to_gf3(t: int) -> int:
    """Map balanced trit `{-1, 0, +1}` to GF(3) `{2, 0, 1}`."""
    return t % 3


def _gf3_to_bal(v: int) -> int:
    """Map GF(3) `{0, 1, 2}` back to balanced trit `{0, +1, -1}`."""
    m = v % 3
    return -1 if m == 2 else m


def _normalize_proj(col: tuple[int, ...]) -> tuple[int, ...]:
    """Canonicalize a non-zero GF(3) vector up to scalar multiple {1, 2}."""
    for x in col:
        if x != 0:
            if x == 2:
                return tuple((2 * c) % 3 for c in col)
            return col
    return col


def _build_secded_tables() -> tuple[tuple[tuple[int, ...], ...], dict[tuple[int, ...], tuple[int, int]]]:
    """Build deterministic systematic H = [P | I_7] over GF(3) with d_min >= 4.

    All triples of columns in H are linearly independent over GF(3), guaranteeing:
      - Unique syndrome for every single-trit error (position, magnitude).
      - Zero overlap between any 2-trit error syndrome and any 1-trit error syndrome.
    """
    # Start with the 7 identity columns (parity positions 27..33)
    parity_cols: list[tuple[int, ...]] = [
        tuple(1 if r == i else 0 for r in range(PARITY_TRITS)) for i in range(PARITY_TRITS)
    ]

    # Forbidden projective points: any existing column or linear combination of 2 existing columns
    selected_all: list[tuple[int, ...]] = list(parity_cols)
    forbidden: set[tuple[int, ...]] = set()

    def _add_forbidden_for(new_col: tuple[int, ...]) -> None:
        forbidden.add(_normalize_proj(new_col))
        for existing in selected_all:
            # new_col + existing and new_col + 2*existing cover all 2-col spans
            c1 = tuple((new_col[r] + existing[r]) % 3 for r in range(PARITY_TRITS))
            c2 = tuple((new_col[r] + 2 * existing[r]) % 3 for r in range(PARITY_TRITS))
            if any(c1):
                forbidden.add(_normalize_proj(c1))
            if any(c2):
                forbidden.add(_normalize_proj(c2))

    for col in parity_cols:
        forbidden.add(_normalize_proj(col))
    for i in range(len(parity_cols)):
        for j in range(i + 1, len(parity_cols)):
            a, b = parity_cols[i], parity_cols[j]
            forbidden.add(_normalize_proj(tuple((a[r] + b[r]) % 3 for r in range(PARITY_TRITS))))
            forbidden.add(_normalize_proj(tuple((a[r] + 2 * b[r]) % 3 for r in range(PARITY_TRITS))))

    data_cols: list[tuple[int, ...]] = []
    # Enumerate candidate columns of weight >= 3 in deterministic lexicographic order
    total_vectors = 3**PARITY_TRITS
    for idx in range(1, total_vectors):
        vec_list: list[int] = []
        n = idx
        for _ in range(PARITY_TRITS):
            vec_list.append(n % 3)
            n //= 3
        col = tuple(vec_list)
        # Keep canonical projective representatives only and weight >= 3
        if _normalize_proj(col) != col:
            continue
        if sum(1 for x in col if x != 0) < 3:
            continue
        if col in forbidden:
            continue
        data_cols.append(col)
        _add_forbidden_for(col)
        selected_all.append(col)
        if len(data_cols) == DATA_TRITS:
            break

    if len(data_cols) != DATA_TRITS:
        raise RuntimeError(f"Failed to construct {DATA_TRITS} SECDED columns (got {len(data_cols)})")

    h_cols = tuple(data_cols + parity_cols)

    # Precompute lookup table for all 2 * 34 = 68 single-trit error syndromes:
    # syndrome -> (position, error_in_gf3)
    syndrome_table: dict[tuple[int, ...], tuple[int, int]] = {}
    for pos, col in enumerate(h_cols):
        for err in (1, 2):
            syn = tuple((err * col[r]) % 3 for r in range(PARITY_TRITS))
            syndrome_table[syn] = (pos, err)

    return h_cols, syndrome_table


_H_COLS, _SINGLE_ERROR_SYNDROMES = _build_secded_tables()
_H_DATA_MAT = np.asarray(_H_COLS[:DATA_TRITS], dtype=np.int32)
_H_FULL_MAT = np.asarray(_H_COLS, dtype=np.int32)
_POW3_7 = np.asarray([3**r for r in range(PARITY_TRITS)], dtype=np.int32)
_LUT_POS = np.full(3**PARITY_TRITS, -1, dtype=np.int16)
_LUT_ERR = np.zeros(3**PARITY_TRITS, dtype=np.int8)
for _syn_tup, (_pos_i, _err_i) in _SINGLE_ERROR_SYNDROMES.items():
    _s_idx = int(sum(_syn_tup[r] * (3**r) for r in range(PARITY_TRITS)))
    _LUT_POS[_s_idx] = _pos_i
    _LUT_ERR[_s_idx] = _err_i


def encode_secded_batch(data_trits: np.ndarray) -> np.ndarray:
    """Vectorized GF(3) SECDED encoder for ``(N, 27)`` balanced trits -> ``(N, 34)``."""
    arr = np.asarray(data_trits, dtype=np.int8)
    if arr.ndim != 2 or arr.shape[1] != DATA_TRITS:
        raise ValueError(f"Expected shape (N, {DATA_TRITS}), got {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty((0, CODEWORD_TRITS), dtype=np.int8)
    gf_data = np.mod(arr.astype(np.int32), 3)
    p_gf3 = np.mod(-(gf_data @ _H_DATA_MAT), 3)
    parity = np.where(p_gf3 == 2, -1, p_gf3).astype(np.int8)
    return np.concatenate([arr, parity], axis=1)


def decode_secded_batch(
    codewords: np.ndarray,
    *,
    raise_on_double: bool = True,
) -> tuple[np.ndarray, int]:
    """Vectorized GF(3) SECDED decoder for ``(N, 34)`` codewords -> ``(data_trits (N, 27), corrected_count)``."""
    cw = np.asarray(codewords, dtype=np.int8)
    if cw.ndim != 2 or cw.shape[1] != CODEWORD_TRITS:
        raise ValueError(f"Expected shape (N, {CODEWORD_TRITS}), got {cw.shape}")
    if cw.shape[0] == 0:
        return np.empty((0, DATA_TRITS), dtype=np.int8), 0

    gf_cw = np.mod(cw.astype(np.int32), 3)
    syn = np.mod(gf_cw @ _H_FULL_MAT, 3)
    syn_idx = syn @ _POW3_7
    pos_arr = _LUT_POS[syn_idx]
    double_mask = (syn_idx != 0) & (pos_arr < 0)
    if raise_on_double and np.any(double_mask):
        bad_idx = int(np.flatnonzero(double_mask)[0])
        raise TernaryDoubleError(
            f"Uncorrectable double-trit ECC error detected at block {bad_idx} (syndrome={tuple(syn[bad_idx].tolist())})"
        )
    corr_rows = np.flatnonzero(pos_arr >= 0)
    if corr_rows.size > 0:
        corr_pos = pos_arr[corr_rows].astype(np.int64)
        corr_err = _LUT_ERR[syn_idx[corr_rows]].astype(np.int32)
        gf_cw[corr_rows, corr_pos] = np.mod(gf_cw[corr_rows, corr_pos] - corr_err, 3)
    data_gf = gf_cw[:, :DATA_TRITS]
    data_bal = np.where(data_gf == 2, -1, data_gf).astype(np.int8)
    return data_bal, int(corr_rows.size)


class TernaryDoubleError(ValueError):
    """Raised when an uncorrectable double-trit (or multi-trit) ECC error is detected."""


@dataclass(frozen=True)
class ECCDecodeResult:
    """Outcome of decoding a 34-trit SECDED codeword."""

    word: Word
    corrected_trits: tuple[int, ...]
    status: str  # "clean" | "corrected" | "double_error"
    error_position: int | None = None
    error_delta: int = 0


def encode_secded(word: Word | Sequence[int]) -> tuple[int, ...]:
    """Encode 27 balanced data trits into a 34-trit SECDED balanced ternary codeword."""
    data = word.trits if isinstance(word, Word) else tuple(validate_trit(t) for t in word)
    if len(data) != DATA_TRITS:
        raise ValueError(f"Expected {DATA_TRITS} data trits, got {len(data)}")

    gf_data = [_bal_to_gf3(t) for t in data]
    # Parity trits satisfy: sum_{j=0..26} H[r,j]*d_j + p_r == 0 (mod 3)
    # => p_r = (-sum_{j=0..26} H[r,j]*d_j) mod 3
    parity_bal: list[int] = []
    for r in range(PARITY_TRITS):
        acc = 0
        for j in range(DATA_TRITS):
            h_rj = _H_COLS[j][r]
            if h_rj:
                acc += h_rj * gf_data[j]
        p_gf3 = (-acc) % 3
        parity_bal.append(_gf3_to_bal(p_gf3))

    return tuple(data) + tuple(parity_bal)


def compute_syndrome(codeword: Sequence[int]) -> tuple[int, ...]:
    """Compute the 7-trit GF(3) syndrome vector `H @ c (mod 3)`."""
    if len(codeword) != CODEWORD_TRITS:
        raise ValueError(f"Expected {CODEWORD_TRITS}-trit codeword, got {len(codeword)}")
    gf_c = [_bal_to_gf3(validate_trit(t)) for t in codeword]
    syn = [0] * PARITY_TRITS
    for j, c_j in enumerate(gf_c):
        if c_j:
            col = _H_COLS[j]
            for r in range(PARITY_TRITS):
                if col[r]:
                    syn[r] = (syn[r] + col[r] * c_j) % 3
    return tuple(syn)


def decode_secded(codeword: Sequence[int], *, raise_on_double: bool = True) -> ECCDecodeResult:
    """Decode a 34-trit SECDED codeword, correcting any 1-trit error and detecting any 2-trit error."""
    cw = [validate_trit(t) for t in codeword]
    if len(cw) != CODEWORD_TRITS:
        raise ValueError(f"Expected {CODEWORD_TRITS}-trit codeword, got {len(cw)}")

    syn = compute_syndrome(cw)
    if all(s == 0 for s in syn):
        return ECCDecodeResult(
            word=Word(cw[:DATA_TRITS]),
            corrected_trits=tuple(cw),
            status="clean",
        )

    match = _SINGLE_ERROR_SYNDROMES.get(syn)
    if match is not None:
        pos, err_gf3 = match
        fixed_gf3 = (_bal_to_gf3(cw[pos]) - err_gf3) % 3
        cw[pos] = _gf3_to_bal(fixed_gf3)
        return ECCDecodeResult(
            word=Word(cw[:DATA_TRITS]),
            corrected_trits=tuple(cw),
            status="corrected",
            error_position=pos,
            error_delta=_gf3_to_bal(err_gf3),
        )

    if raise_on_double:
        raise TernaryDoubleError(f"Uncorrectable double-trit ECC error detected (syndrome={syn})")
    return ECCDecodeResult(
        word=Word(cw[:DATA_TRITS]),
        corrected_trits=tuple(cw),
        status="double_error",
    )


class TernaryECCMemory:
    """Addressable balanced ternary memory bank with transparent SECDED ECC protection."""

    def __init__(self, size: int = 729) -> None:
        if size <= 0:
            raise ValueError(f"Memory size must be positive, got {size}")
        self.size: int = size
        zero_cw = encode_secded(Word.from_int(0))
        self._cells: list[tuple[int, ...]] = [zero_cw for _ in range(size)]
        self.reads: int = 0
        self.writes: int = 0
        self.single_errors_corrected: int = 0
        self.double_errors_detected: int = 0

    def _check_addr(self, address: int) -> int:
        addr = int(address)
        if addr < 0 or addr >= self.size:
            raise IndexError(f"Memory address {addr} out of range [0, {self.size - 1}]")
        return addr

    def write(self, address: int, value: Word | int) -> None:
        """Encode and store a 27-trit `Word` at `address`."""
        addr = self._check_addr(address)
        word = value if isinstance(value, Word) else Word.from_int(value, wrap=True)
        self._cells[addr] = encode_secded(word)
        self.writes += 1

    def read(self, address: int, *, auto_scrub: bool = True) -> Word:
        """Read and ECC-verify the `Word` at `address` (auto-correcting single-trit faults)."""
        addr = self._check_addr(address)
        self.reads += 1
        try:
            res = decode_secded(self._cells[addr], raise_on_double=True)
        except TernaryDoubleError:
            self.double_errors_detected += 1
            raise
        if res.status == "corrected":
            self.single_errors_corrected += 1
            if auto_scrub:
                self._cells[addr] = res.corrected_trits
        return res.word

    def read_raw(self, address: int) -> tuple[int, ...]:
        """Inspect the raw 34-trit SECDED codeword stored at `address`."""
        return self._cells[self._check_addr(address)]

    def inject_error(self, address: int, trit_position: int, delta: int = 1) -> None:
        """Fault-injection helper: perturb a single codeword trit by `delta` in `{-1, +1}` (mod 3)."""
        addr = self._check_addr(address)
        if trit_position < 0 or trit_position >= CODEWORD_TRITS:
            raise IndexError(f"Codeword trit position {trit_position} out of range [0, {CODEWORD_TRITS - 1}]")
        if delta not in (-1, 1):
            raise ValueError(f"Error delta must be -1 or +1, got {delta}")
        cw = list(self._cells[addr])
        corrupted_gf3 = (_bal_to_gf3(cw[trit_position]) + _bal_to_gf3(delta)) % 3
        cw[trit_position] = _gf3_to_bal(corrupted_gf3)
        self._cells[addr] = tuple(cw)

    def scrub(self) -> dict[str, int]:
        """Scan all memory cells, repairing single-trit errors and counting double-trit errors."""
        corrected = 0
        uncorrectable = 0
        for addr in range(self.size):
            res = decode_secded(self._cells[addr], raise_on_double=False)
            if res.status == "corrected":
                self._cells[addr] = res.corrected_trits
                corrected += 1
                self.single_errors_corrected += 1
            elif res.status == "double_error":
                uncorrectable += 1
                self.double_errors_detected += 1
        return {
            "scanned": self.size,
            "corrected": corrected,
            "uncorrectable": uncorrectable,
        }

    def stats(self) -> dict[str, int]:
        return {
            "size_words": self.size,
            "data_trits": DATA_TRITS,
            "parity_trits": PARITY_TRITS,
            "codeword_trits": CODEWORD_TRITS,
            "reads": self.reads,
            "writes": self.writes,
            "single_errors_corrected": self.single_errors_corrected,
            "double_errors_detected": self.double_errors_detected,
        }
