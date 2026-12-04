"""TernaryCore — Balanced Ternary Computing Engine & Practical AI Pipeline Primitives."""

from __future__ import annotations

from ternary_ai.ternary_core.alu import ALUFlags, ALUResult, TernaryALU
from ternary_ai.ternary_core.depth_mask import (
    compute_ternary_discontinuity_mask,
    mask_to_rgb,
)
from ternary_ai.ternary_core.ecc import (
    CODEWORD_TRITS,
    DATA_TRITS,
    PARITY_TRITS,
    ECCDecodeResult,
    TernaryDoubleError,
    TernaryECCMemory,
    compute_syndrome,
    decode_secded,
    encode_secded,
)
from ternary_ai.ternary_core.quantizer import (
    TernaryPacket,
    decode_depth_ternary,
    dequantize_ternary,
    encode_depth_ternary,
    pack_trits_5_per_byte,
    quantize_ternary,
    unpack_trits_5_per_byte,
)
from ternary_ai.ternary_core.trit import (
    TRIT_NEG,
    TRIT_POS,
    TRIT_ZERO,
    TRYTE_MAX,
    TRYTE_MIN,
    TRYTE_TRITS,
    WORD_MAX,
    WORD_MIN,
    WORD_TRITS,
    Trit,
    Tryte,
    Word,
    balanced_trits_to_int,
    char_to_trit,
    int_to_balanced_trits,
    string_to_trits,
    trit_to_char,
    trits_to_string,
    validate_trit,
)
from ternary_ai.ternary_core.vm import (
    NUM_OPCODES,
    NUM_REGISTERS,
    Instruction,
    Opcode,
    TernaryVM,
    assemble,
    run_ternary_benchmark,
)

__all__ = [
    # Primitives
    "TRIT_NEG",
    "TRIT_ZERO",
    "TRIT_POS",
    "TRYTE_TRITS",
    "TRYTE_MIN",
    "TRYTE_MAX",
    "WORD_TRITS",
    "WORD_MIN",
    "WORD_MAX",
    "Trit",
    "Tryte",
    "Word",
    "validate_trit",
    "trit_to_char",
    "char_to_trit",
    "int_to_balanced_trits",
    "balanced_trits_to_int",
    "trits_to_string",
    "string_to_trits",
    # ALU
    "ALUFlags",
    "ALUResult",
    "TernaryALU",
    # ECC
    "DATA_TRITS",
    "PARITY_TRITS",
    "CODEWORD_TRITS",
    "ECCDecodeResult",
    "TernaryDoubleError",
    "TernaryECCMemory",
    "encode_secded",
    "decode_secded",
    "compute_syndrome",
    # VM
    "NUM_OPCODES",
    "NUM_REGISTERS",
    "Opcode",
    "Instruction",
    "TernaryVM",
    "assemble",
    "run_ternary_benchmark",
    # Quantizer & Codec
    "TernaryPacket",
    "pack_trits_5_per_byte",
    "unpack_trits_5_per_byte",
    "quantize_ternary",
    "dequantize_ternary",
    "encode_depth_ternary",
    "decode_depth_ternary",
    # Depth Discontinuity Mask
    "compute_ternary_discontinuity_mask",
    "mask_to_rgb",
]
