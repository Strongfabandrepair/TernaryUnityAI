"""Balanced Ternary Arithmetic Logic Unit (`TernaryALU`).

Implements genuine trit-level balanced ternary full adders, ripple-carry addition/subtraction,
shift-and-add multiplication, truncating division, shifts, and Kleene/Lukasiewicz tritwise logic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ternary_ai.ternary_core.trit import WORD_MAX, WORD_MIN, WORD_TRITS, Word, validate_trit

# Lookup table for balanced ternary full-adder: total in [-3, +3] -> (sum_trit, carry_out)
_FULL_ADD_TABLE: dict[int, tuple[int, int]] = {
    -3: (0, -1),
    -2: (1, -1),
    -1: (-1, 0),
    0: (0, 0),
    1: (1, 0),
    2: (-1, 1),
    3: (0, 1),
}


@dataclass(frozen=True)
class ALUFlags:
    """Status flags produced by every `TernaryALU` operation."""

    zero: bool
    sign: int  # -1, 0, +1
    overflow: bool = False
    carry: int = 0  # -1, 0, +1


@dataclass(frozen=True)
class ALUResult:
    """Output word and status flags from a `TernaryALU` operation."""

    value: Word
    flags: ALUFlags


class TernaryALU:
    """27-trit Balanced Ternary Arithmetic Logic Unit."""

    def __init__(self) -> None:
        self.op_count: int = 0

    @staticmethod
    def half_add(a: int, b: int) -> tuple[int, int]:
        """Balanced ternary half-adder: `(sum_trit, carry_trit)`."""
        return _FULL_ADD_TABLE[validate_trit(a) + validate_trit(b)]

    @staticmethod
    def full_add(a: int, b: int, carry_in: int = 0) -> tuple[int, int]:
        """Balanced ternary full-adder: `(sum_trit, carry_out)`."""
        total = validate_trit(a) + validate_trit(b) + validate_trit(carry_in)
        return _FULL_ADD_TABLE[total]

    @classmethod
    def add_trits(
        cls,
        a: Sequence[int],
        b: Sequence[int],
        width: int = WORD_TRITS,
    ) -> tuple[tuple[int, ...], int]:
        """Ripple-carry balanced ternary addition over LSB-first trit sequences."""
        if len(a) != width or len(b) != width:
            raise ValueError(f"Expected trit sequences of length {width}")
        result: list[int] = [0] * width
        carry = 0
        for i in range(width):
            s, carry = cls.full_add(a[i], b[i], carry)
            result[i] = s
        return tuple(result), carry

    @staticmethod
    def _coerce(value: Word | int) -> Word:
        return value if isinstance(value, Word) else Word.from_int(value, wrap=True)

    def _finish(self, word: Word, *, overflow: bool = False, carry: int = 0) -> ALUResult:
        self.op_count += 1
        flags = ALUFlags(
            zero=(word.to_int() == 0),
            sign=word.sign(),
            overflow=overflow,
            carry=carry,
        )
        return ALUResult(value=word, flags=flags)

    def add(self, a: Word | int, b: Word | int) -> ALUResult:
        wa, wb = self._coerce(a), self._coerce(b)
        trits, carry = self.add_trits(wa.trits, wb.trits, WORD_TRITS)
        return self._finish(Word(trits), overflow=(carry != 0), carry=carry)

    def sub(self, a: Word | int, b: Word | int) -> ALUResult:
        wa, wb = self._coerce(a), self._coerce(b)
        neg_b = tuple(-t for t in wb.trits)
        trits, carry = self.add_trits(wa.trits, neg_b, WORD_TRITS)
        return self._finish(Word(trits), overflow=(carry != 0), carry=carry)

    def mul(self, a: Word | int, b: Word | int) -> ALUResult:
        """Shift-and-add balanced ternary multiplication."""
        wa, wb = self._coerce(a), self._coerce(b)
        # Perform full-precision balanced ternary partial product accumulation
        acc = [0] * (WORD_TRITS * 2)
        for i, bt in enumerate(wb.trits):
            if bt == 0:
                continue
            carry = 0
            for j, at in enumerate(wa.trits):
                prod = at * bt
                s, carry = self.full_add(acc[i + j], prod, carry)
                acc[i + j] = s
            k = i + WORD_TRITS
            while carry != 0 and k < len(acc):
                s, carry = self.full_add(acc[k], 0, carry)
                acc[k] = s
                k += 1

        low = tuple(acc[:WORD_TRITS])
        high = acc[WORD_TRITS:]
        overflow = any(t != 0 for t in high)
        return self._finish(Word(low), overflow=overflow, carry=(1 if overflow else 0))

    def divmod(self, a: Word | int, b: Word | int) -> tuple[ALUResult, Word]:
        """Truncating-toward-zero division and remainder."""
        wa, wb = self._coerce(a), self._coerce(b)
        ai, bi = wa.to_int(), wb.to_int()
        if bi == 0:
            raise ZeroDivisionError("TernaryALU division by zero")
        sign_q = -1 if (ai < 0) ^ (bi < 0) else 1
        q_abs, r_abs = divmod(abs(ai), abs(bi))
        q_val = sign_q * q_abs
        r_val = -r_abs if ai < 0 else r_abs
        overflow = q_val < WORD_MIN or q_val > WORD_MAX
        q_word = Word.from_int(q_val, wrap=True)
        r_word = Word.from_int(r_val, wrap=True)
        return self._finish(q_word, overflow=overflow), r_word

    def neg(self, a: Word | int) -> ALUResult:
        wa = self._coerce(a)
        return self._finish(-wa)

    def abs(self, a: Word | int) -> ALUResult:
        wa = self._coerce(a)
        return self._finish(abs(wa))

    def min_tritwise(self, a: Word | int, b: Word | int) -> ALUResult:
        """Tritwise minimum (Kleene ternary AND)."""
        wa, wb = self._coerce(a), self._coerce(b)
        return self._finish(wa & wb)

    def max_tritwise(self, a: Word | int, b: Word | int) -> ALUResult:
        """Tritwise maximum (Kleene ternary OR)."""
        wa, wb = self._coerce(a), self._coerce(b)
        return self._finish(wa | wb)

    def consensus(self, a: Word | int, b: Word | int) -> ALUResult:
        """Tritwise consensus: keeps trit where both inputs agree, else `0`."""
        wa, wb = self._coerce(a), self._coerce(b)
        trits = tuple(ta if ta == tb else 0 for ta, tb in zip(wa.trits, wb.trits))
        return self._finish(Word(trits))

    def any_tritwise(self, a: Word | int, b: Word | int) -> ALUResult:
        """Tritwise ANY: clamped sum of corresponding trits."""
        wa, wb = self._coerce(a), self._coerce(b)
        trits = tuple(
            -1 if (ta + tb) < 0 else (1 if (ta + tb) > 0 else 0)
            for ta, tb in zip(wa.trits, wb.trits)
        )
        return self._finish(Word(trits))

    def shift_left(self, a: Word | int, shift: int) -> ALUResult:
        """Shift left by `shift` trits (multiply by `3**shift`, truncating high trits)."""
        wa = self._coerce(a)
        s = int(shift)
        overflow = s > 0 and any(t != 0 for t in wa.trits[max(0, WORD_TRITS - s) :])
        return self._finish(wa << s, overflow=overflow)

    def shift_right(self, a: Word | int, shift: int) -> ALUResult:
        """Shift right by `shift` trits (balanced ternary nearest-integer division by `3**shift`)."""
        wa = self._coerce(a)
        return self._finish(wa >> int(shift))

    def cmp(self, a: Word | int, b: Word | int) -> int:
        """Three-way balanced ternary comparison returning `-1`, `0`, or `+1`."""
        self.op_count += 1
        ai, bi = self._coerce(a).to_int(), self._coerce(b).to_int()
        return -1 if ai < bi else (1 if ai > bi else 0)
