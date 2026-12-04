"""Balanced ternary primitives: Trit ({-1, 0, +1} / T, 0, 1), Tryte (6-trit), and Word (27-trit).

Convention:
- Internal trit tuples are stored **LSB-first**: `trits[i]` corresponds to `3**i`.
- Human-readable string representations are **MSB-first** using symbols `T` (-1), `0` (0), `1` (+1).
"""

from __future__ import annotations

from collections.abc import Sequence

TRIT_NEG: int = -1
TRIT_ZERO: int = 0
TRIT_POS: int = 1

TRYTE_TRITS: int = 6
TRYTE_MAX: int = (3**TRYTE_TRITS - 1) // 2  # +364
TRYTE_MIN: int = -TRYTE_MAX  # -364
TRYTE_MOD: int = 3**TRYTE_TRITS  # 729

WORD_TRITS: int = 27
WORD_MAX: int = (3**WORD_TRITS - 1) // 2  # +3_812_798_742_493
WORD_MIN: int = -WORD_MAX  # -3_812_798_742_493
WORD_MOD: int = 3**WORD_TRITS  # 7_625_597_484_987

_CHAR_TO_TRIT: dict[str, int] = {
    "T": -1,
    "t": -1,
    "-": -1,
    "0": 0,
    "1": 1,
    "+": 1,
}
_TRIT_TO_CHAR: dict[int, str] = {
    -1: "T",
    0: "0",
    1: "1",
}


def validate_trit(value: int) -> int:
    """Validate and return an integer trit in `{-1, 0, +1}`."""
    ival = int(value)
    if ival not in (-1, 0, 1):
        raise ValueError(f"Invalid balanced trit value: {value!r} (expected -1, 0, or 1)")
    return ival


def trit_to_char(trit: int) -> str:
    """Convert balanced trit `{-1, 0, +1}` to symbol `'T'`, `'0'`, or `'1'`."""
    return _TRIT_TO_CHAR[validate_trit(trit)]


def char_to_trit(ch: str) -> int:
    """Parse a balanced ternary character (`T`/`-`, `0`, `1`/`+`) into `{-1, 0, +1}`."""
    if ch not in _CHAR_TO_TRIT:
        raise ValueError(f"Invalid balanced ternary character: {ch!r}")
    return _CHAR_TO_TRIT[ch]


def int_to_balanced_trits(value: int, width: int | None = None, *, wrap: bool = False) -> tuple[int, ...]:
    """Convert a Python integer to an LSB-first tuple of balanced trits `{-1, 0, +1}`."""
    n = int(value)
    if width is not None:
        if width <= 0:
            raise ValueError(f"width must be positive, got {width}")
        limit = (3**width - 1) // 2
        if n < -limit or n > limit:
            if not wrap:
                raise OverflowError(
                    f"Value {n} out of range for {width}-trit balanced ternary [{-limit}, {limit}]"
                )
            mod = 3**width
            n = ((n + limit) % mod) - limit

    trits: list[int] = []
    rem = n
    while rem != 0:
        r = rem % 3
        rem //= 3
        if r == 2:
            r = -1
            rem += 1
        trits.append(r)

    if width is None:
        return tuple(trits) if trits else (0,)

    if len(trits) < width:
        trits.extend([0] * (width - len(trits)))
    return tuple(trits[:width])


def balanced_trits_to_int(trits: Sequence[int]) -> int:
    """Convert an LSB-first sequence of balanced trits into a Python integer."""
    total = 0
    power = 1
    for t in trits:
        total += validate_trit(t) * power
        power *= 3
    return total


def trits_to_string(trits: Sequence[int], *, strip_leading_zeros: bool = False) -> str:
    """Format an LSB-first sequence of trits as an MSB-first `T`/`0`/`1` string."""
    chars = [trit_to_char(t) for t in reversed(trits)]
    s = "".join(chars)
    if strip_leading_zeros:
        s = s.lstrip("0") or "0"
    return s


def string_to_trits(text: str, width: int | None = None) -> tuple[int, ...]:
    """Parse an MSB-first balanced ternary string (`T`, `0`, `1`, optional `_` separators) into LSB-first trits."""
    cleaned = text.strip().replace("_", "").replace(" ", "")
    if not cleaned:
        raise ValueError("Empty balanced ternary string")
    msb_trits = [char_to_trit(ch) for ch in cleaned]
    lsb = list(reversed(msb_trits))
    if width is not None:
        if len(lsb) > width:
            raise ValueError(f"String {text!r} has {len(lsb)} trits, exceeding width {width}")
        lsb.extend([0] * (width - len(lsb)))
    return tuple(lsb)


class Trit:
    """Single balanced ternary digit (`-1`, `0`, `+1`) with Kleene/Lukasiewicz logic."""

    __slots__ = ("_value",)

    def __init__(self, value: int | str | Trit) -> None:
        if isinstance(value, Trit):
            self._value = value._value
        elif isinstance(value, str):
            self._value = char_to_trit(value)
        else:
            self._value = validate_trit(value)

    @property
    def value(self) -> int:
        return self._value

    def __int__(self) -> int:
        return self._value

    def __str__(self) -> str:
        return _TRIT_TO_CHAR[self._value]

    def __repr__(self) -> str:
        return f"Trit({self._value!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Trit):
            return self._value == other._value
        if isinstance(other, int):
            return self._value == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self._value)

    def __neg__(self) -> Trit:
        return Trit(-self._value)

    def __invert__(self) -> Trit:
        return Trit(-self._value)

    def __and__(self, other: Trit | int) -> Trit:
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        return Trit(min(self._value, ov))

    def __or__(self, other: Trit | int) -> Trit:
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        return Trit(max(self._value, ov))

    def __mul__(self, other: Trit | int) -> Trit:
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        return Trit(self._value * ov)

    def consensus(self, other: Trit | int) -> Trit:
        """Ternary consensus: returns shared value if equal, otherwise `0`."""
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        return Trit(self._value if self._value == ov else 0)

    def any_op(self, other: Trit | int) -> Trit:
        """Ternary ANY: clamped sum `max(-1, min(1, a + b))`."""
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        s = self._value + ov
        return Trit(-1 if s < 0 else (1 if s > 0 else 0))

    def half_add(self, other: Trit | int) -> tuple[Trit, Trit]:
        """Balanced ternary half-adder returning `(sum_trit, carry_trit)`."""
        ov = other._value if isinstance(other, Trit) else validate_trit(other)
        total = self._value + ov
        if total == 2:
            return Trit(-1), Trit(1)
        if total == -2:
            return Trit(1), Trit(-1)
        return Trit(total), Trit(0)


class _FixedWidthTernary:
    """Base class for fixed-width balanced ternary values (`Tryte` and `Word`)."""

    WIDTH: int = 0
    __slots__ = ("_trits", "_int_val")

    def __init__(self, trits: Sequence[int]) -> None:
        if len(trits) != self.WIDTH:
            raise ValueError(f"{type(self).__name__} requires {self.WIDTH} trits, got {len(trits)}")
        validated = tuple(validate_trit(t) for t in trits)
        self._trits: tuple[int, ...] = validated
        self._int_val: int = balanced_trits_to_int(validated)

    @classmethod
    def from_int(cls, value: int, *, wrap: bool = False):
        return cls(int_to_balanced_trits(value, width=cls.WIDTH, wrap=wrap))

    @classmethod
    def from_string(cls, text: str):
        return cls(string_to_trits(text, width=cls.WIDTH))

    @classmethod
    def from_trits(cls, trits: Sequence[int]):
        return cls(trits)

    @property
    def trits(self) -> tuple[int, ...]:
        """LSB-first tuple of balanced trits."""
        return self._trits

    def to_int(self) -> int:
        return self._int_val

    def to_string(self, *, strip_leading_zeros: bool = False) -> str:
        return trits_to_string(self._trits, strip_leading_zeros=strip_leading_zeros)

    def sign(self) -> int:
        """Return `-1`, `0`, or `+1` (equivalent to the most significant non-zero trit)."""
        if self._int_val < 0:
            return -1
        if self._int_val > 0:
            return 1
        return 0

    def __int__(self) -> int:
        return self._int_val

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"{type(self).__name__}.from_int({self._int_val})"

    def __len__(self) -> int:
        return self.WIDTH

    def __getitem__(self, index: int) -> int:
        return self._trits[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _FixedWidthTernary):
            return self.WIDTH == other.WIDTH and self._int_val == other._int_val
        if isinstance(other, int):
            return self._int_val == other
        return NotImplemented

    def __lt__(self, other: _FixedWidthTernary | int) -> bool:
        return self._int_val < int(other)

    def __le__(self, other: _FixedWidthTernary | int) -> bool:
        return self._int_val <= int(other)

    def __gt__(self, other: _FixedWidthTernary | int) -> bool:
        return self._int_val > int(other)

    def __ge__(self, other: _FixedWidthTernary | int) -> bool:
        return self._int_val >= int(other)

    def __hash__(self) -> int:
        return hash((self.WIDTH, self._int_val))

    def __neg__(self):
        return type(self)(tuple(-t for t in self._trits))

    def __abs__(self):
        return -self if self._int_val < 0 else self

    def __add__(self, other: _FixedWidthTernary | int):
        return type(self).from_int(self._int_val + int(other), wrap=True)

    def __sub__(self, other: _FixedWidthTernary | int):
        return type(self).from_int(self._int_val - int(other), wrap=True)

    def __mul__(self, other: _FixedWidthTernary | int):
        return type(self).from_int(self._int_val * int(other), wrap=True)

    def __and__(self, other: _FixedWidthTernary):
        if len(other) != self.WIDTH:
            raise ValueError("Width mismatch for tritwise AND")
        return type(self)(tuple(min(a, b) for a, b in zip(self._trits, other._trits)))

    def __or__(self, other: _FixedWidthTernary):
        if len(other) != self.WIDTH:
            raise ValueError("Width mismatch for tritwise OR")
        return type(self)(tuple(max(a, b) for a, b in zip(self._trits, other._trits)))

    def __lshift__(self, shift: int):
        s = int(shift)
        if s < 0:
            return self >> (-s)
        if s >= self.WIDTH:
            return type(self)((0,) * self.WIDTH)
        return type(self)((0,) * s + self._trits[: self.WIDTH - s])

    def __rshift__(self, shift: int):
        s = int(shift)
        if s < 0:
            return self << (-s)
        if s >= self.WIDTH:
            return type(self)((0,) * self.WIDTH)
        return type(self)(self._trits[s:] + (0,) * s)


class Tryte(_FixedWidthTernary):
    """6-trit balanced ternary unit (range `[-364, +364]`, 729 distinct states)."""

    WIDTH = TRYTE_TRITS


class Word(_FixedWidthTernary):
    """27-trit balanced ternary machine word (range `[-3_812_798_742_493, +3_812_798_742_493]`)."""

    WIDTH = WORD_TRITS

    def to_trytes(self) -> tuple[Tryte, ...]:
        """Split the low 24 trits into 4 Trytes (plus the top 3 trits in a 5th Tryte)."""
        chunks = []
        for start in range(0, WORD_TRITS, TRYTE_TRITS):
            sl = self._trits[start : start + TRYTE_TRITS]
            if len(sl) < TRYTE_TRITS:
                sl = sl + (0,) * (TRYTE_TRITS - len(sl))
            chunks.append(Tryte(sl))
        return tuple(chunks)
