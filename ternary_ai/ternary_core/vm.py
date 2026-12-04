"""Balanced Ternary Virtual Machine (`TernaryVM`) — 30-opcode ISA, 9 registers, 729-word ECC memory.

Also includes a clean text mini-assembler (`assemble`) and `run_ternary_benchmark()`
for live REST API and CLI benchmarking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import numpy as np

from ternary_ai.ternary_core.alu import ALUFlags, TernaryALU
from ternary_ai.ternary_core.ecc import TernaryECCMemory
from ternary_ai.ternary_core.quantizer import decode_depth_ternary, encode_depth_ternary
from ternary_ai.ternary_core.trit import Word


class Opcode(IntEnum):
    """Unified 30-opcode Balanced Ternary Instruction Set Architecture (ISA)."""

    # Control & Data Movement (0..9)
    NOP = 0
    HALT = 1
    LOADI = 2  # LOADI Rd, imm
    MOV = 3  # MOV Rd, Rs
    LOAD = 4  # LOAD Rd, Rs       (Rd = mem[Rs])
    STORE = 5  # STORE Rs, Rd      (mem[Rd] = Rs)
    LOADM = 6  # LOADM Rd, addr    (Rd = mem[addr])
    STOREM = 7  # STOREM Rs, addr   (mem[addr] = Rs)
    PUSH = 8  # PUSH Rs
    POP = 9  # POP Rd

    # Balanced Ternary Arithmetic (10..16)
    ADD = 10  # ADD Rd, Rs
    SUB = 11  # SUB Rd, Rs
    MUL = 12  # MUL Rd, Rs
    DIV = 13  # DIV Rd, Rs
    MOD = 14  # MOD Rd, Rs
    NEG = 15  # NEG Rd
    ABS = 16  # ABS Rd

    # Balanced Ternary Logic & Shifts (17..22)
    TMIN = 17  # TMIN Rd, Rs       (tritwise min / AND)
    TMAX = 18  # TMAX Rd, Rs       (tritwise max / OR)
    TCONS = 19  # TCONS Rd, Rs      (tritwise consensus)
    TANY = 20  # TANY Rd, Rs       (tritwise any)
    SHL = 21  # SHL Rd, imm       (shift left by imm trits)
    SHR = 22  # SHR Rd, imm       (shift right by imm trits)

    # Three-Way Ternary Comparison, Branching & Subroutines (23..29)
    CMP = 23  # CMP Ra, Rb        (sets sign = -1 / 0 / +1)
    JMP = 24  # JMP target
    JNEG = 25  # JNEG target       (branch if sign == -1)
    JZERO = 26  # JZERO target      (branch if sign == 0)
    JPOS = 27  # JPOS target       (branch if sign == +1)
    CALL = 28  # CALL target       (push PC, jump to target)
    RET = 29  # RET               (pop PC)


NUM_OPCODES: int = len(Opcode)  # 30
NUM_REGISTERS: int = 9  # R0..R8
DEFAULT_MEMORY_WORDS: int = 729  # 3^6


@dataclass(frozen=True)
class Instruction:
    """Decoded VM instruction."""

    opcode: Opcode
    arg1: int = 0
    arg2: int = 0


_ZERO_ARG_OPS = {Opcode.NOP, Opcode.HALT, Opcode.RET}
_ONE_REG_OPS = {Opcode.PUSH, Opcode.POP, Opcode.NEG, Opcode.ABS}
_ONE_TARGET_OPS = {Opcode.JMP, Opcode.JNEG, Opcode.JZERO, Opcode.JPOS, Opcode.CALL}
_REG_IMM_OPS = {Opcode.LOADI, Opcode.LOADM, Opcode.STOREM, Opcode.SHL, Opcode.SHR}
_TWO_REG_OPS = {
    Opcode.MOV,
    Opcode.LOAD,
    Opcode.STORE,
    Opcode.ADD,
    Opcode.SUB,
    Opcode.MUL,
    Opcode.DIV,
    Opcode.MOD,
    Opcode.TMIN,
    Opcode.TMAX,
    Opcode.TCONS,
    Opcode.TANY,
    Opcode.CMP,
}


def _parse_reg(token: str) -> int:
    t = token.strip().upper()
    if not t.startswith("R") or len(t) < 2:
        raise ValueError(f"Expected register R0..R{NUM_REGISTERS - 1}, got {token!r}")
    idx = int(t[1:])
    if idx < 0 or idx >= NUM_REGISTERS:
        raise ValueError(f"Register out of range: {token!r} (valid R0..R{NUM_REGISTERS - 1})")
    return idx


def _parse_int_or_label(token: str, labels: dict[str, int]) -> int:
    tok = token.strip()
    if tok in labels:
        return labels[tok]
    return int(tok, 0)


def assemble(source: str) -> list[Instruction]:
    """Assemble human-readable TernaryVM assembly text into a list of `Instruction`s.

    Supports:
    - `;` or `#` line comments
    - Labels ending with `:` (standalone or before an instruction)
    - Registers `R0`..`R8`, decimal/hex immediates, and label targets
    """
    cleaned_lines: list[tuple[int, str]] = []
    labels: dict[str, int] = {}

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        line = raw_line.split(";", 1)[0].split("#", 1)[0].strip()
        if not line:
            continue
        while ":" in line:
            label_part, rest = line.split(":", 1)
            label = label_part.strip()
            if not label or not label.replace("_", "").isalnum():
                raise ValueError(f"Line {line_no}: invalid label {label!r}")
            if label in labels:
                raise ValueError(f"Line {line_no}: duplicate label {label!r}")
            labels[label] = len(cleaned_lines)
            line = rest.strip()
        if line:
            cleaned_lines.append((line_no, line))

    program: list[Instruction] = []
    for line_no, line in cleaned_lines:
        parts = line.replace(",", " ").split()
        mnemonic = parts[0].upper()
        try:
            op = Opcode[mnemonic]
        except KeyError as exc:
            raise ValueError(f"Line {line_no}: unknown opcode {mnemonic!r}") from exc

        operands = parts[1:]
        if op in _ZERO_ARG_OPS:
            if operands:
                raise ValueError(f"Line {line_no}: {mnemonic} takes 0 operands, got {operands}")
            program.append(Instruction(op))
        elif op in _ONE_REG_OPS:
            if len(operands) != 1:
                raise ValueError(f"Line {line_no}: {mnemonic} takes 1 register, got {operands}")
            program.append(Instruction(op, _parse_reg(operands[0])))
        elif op in _ONE_TARGET_OPS:
            if len(operands) != 1:
                raise ValueError(f"Line {line_no}: {mnemonic} takes 1 target, got {operands}")
            program.append(Instruction(op, _parse_int_or_label(operands[0], labels)))
        elif op in _REG_IMM_OPS:
            if len(operands) != 2:
                raise ValueError(f"Line {line_no}: {mnemonic} takes (reg, imm), got {operands}")
            program.append(Instruction(op, _parse_reg(operands[0]), _parse_int_or_label(operands[1], labels)))
        elif op in _TWO_REG_OPS:
            if len(operands) != 2:
                raise ValueError(f"Line {line_no}: {mnemonic} takes (reg, reg), got {operands}")
            program.append(Instruction(op, _parse_reg(operands[0]), _parse_reg(operands[1])))
        else:  # pragma: no cover
            raise ValueError(f"Line {line_no}: unhandled opcode {op}")

    return program


class TernaryVM:
    """Balanced Ternary Virtual Machine with 9 registers and 729-word SECDED ECC memory."""

    def __init__(self, memory_size: int = DEFAULT_MEMORY_WORDS) -> None:
        self.alu = TernaryALU()
        self.memory = TernaryECCMemory(size=memory_size)
        self.registers: list[Word] = [Word.from_int(0) for _ in range(NUM_REGISTERS)]
        self.pc: int = 0
        self.sp: int = memory_size - 1
        self.flags: ALUFlags = ALUFlags(zero=True, sign=0, overflow=False, carry=0)
        self.halted: bool = False
        self.cycles: int = 0
        self.program: list[Instruction] = []

    def reset(self) -> None:
        """Reset registers, PC/SP, flags, and cycle counter (clears ECC memory)."""
        self.registers = [Word.from_int(0) for _ in range(NUM_REGISTERS)]
        self.memory = TernaryECCMemory(size=self.memory.size)
        self.pc = 0
        self.sp = self.memory.size - 1
        self.flags = ALUFlags(zero=True, sign=0, overflow=False, carry=0)
        self.halted = False
        self.cycles = 0

    def load_program(self, program: list[Instruction] | str) -> None:
        """Load compiled `Instruction` list or assembly source text."""
        self.program = assemble(program) if isinstance(program, str) else list(program)
        self.pc = 0
        self.halted = False

    def step(self) -> bool:
        """Execute a single instruction. Returns `False` once halted."""
        if self.halted:
            return False
        if self.pc < 0 or self.pc >= len(self.program):
            self.halted = True
            return False

        inst = self.program[self.pc]
        self.pc += 1
        self.cycles += 1
        op, a1, a2 = inst.opcode, inst.arg1, inst.arg2

        if op == Opcode.NOP:
            pass
        elif op == Opcode.HALT:
            self.halted = True
        elif op == Opcode.LOADI:
            w = Word.from_int(a2, wrap=True)
            self.registers[a1] = w
            self.flags = ALUFlags(zero=(w.to_int() == 0), sign=w.sign())
        elif op == Opcode.MOV:
            w = self.registers[a2]
            self.registers[a1] = w
            self.flags = ALUFlags(zero=(w.to_int() == 0), sign=w.sign())
        elif op == Opcode.LOAD:
            addr = self.registers[a2].to_int()
            w = self.memory.read(addr)
            self.registers[a1] = w
            self.flags = ALUFlags(zero=(w.to_int() == 0), sign=w.sign())
        elif op == Opcode.STORE:
            addr = self.registers[a2].to_int()
            self.memory.write(addr, self.registers[a1])
        elif op == Opcode.LOADM:
            w = self.memory.read(a2)
            self.registers[a1] = w
            self.flags = ALUFlags(zero=(w.to_int() == 0), sign=w.sign())
        elif op == Opcode.STOREM:
            self.memory.write(a2, self.registers[a1])
        elif op == Opcode.PUSH:
            if self.sp < 0:
                raise OverflowError("TernaryVM stack overflow")
            self.memory.write(self.sp, self.registers[a1])
            self.sp -= 1
        elif op == Opcode.POP:
            if self.sp >= self.memory.size - 1:
                raise IndexError("TernaryVM stack underflow")
            self.sp += 1
            w = self.memory.read(self.sp)
            self.registers[a1] = w
            self.flags = ALUFlags(zero=(w.to_int() == 0), sign=w.sign())
        elif op == Opcode.ADD:
            res = self.alu.add(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.SUB:
            res = self.alu.sub(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.MUL:
            res = self.alu.mul(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.DIV:
            res, _ = self.alu.divmod(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.MOD:
            _, rem = self.alu.divmod(self.registers[a1], self.registers[a2])
            self.registers[a1] = rem
            self.flags = ALUFlags(zero=(rem.to_int() == 0), sign=rem.sign())
        elif op == Opcode.NEG:
            res = self.alu.neg(self.registers[a1])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.ABS:
            res = self.alu.abs(self.registers[a1])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.TMIN:
            res = self.alu.min_tritwise(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.TMAX:
            res = self.alu.max_tritwise(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.TCONS:
            res = self.alu.consensus(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.TANY:
            res = self.alu.any_tritwise(self.registers[a1], self.registers[a2])
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.SHL:
            res = self.alu.shift_left(self.registers[a1], a2)
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.SHR:
            res = self.alu.shift_right(self.registers[a1], a2)
            self.registers[a1], self.flags = res.value, res.flags
        elif op == Opcode.CMP:
            c = self.alu.cmp(self.registers[a1], self.registers[a2])
            self.flags = ALUFlags(zero=(c == 0), sign=c)
        elif op == Opcode.JMP:
            self.pc = a1
        elif op == Opcode.JNEG:
            if self.flags.sign == -1:
                self.pc = a1
        elif op == Opcode.JZERO:
            if self.flags.sign == 0:
                self.pc = a1
        elif op == Opcode.JPOS:
            if self.flags.sign == 1:
                self.pc = a1
        elif op == Opcode.CALL:
            if self.sp < 0:
                raise OverflowError("TernaryVM call stack overflow")
            self.memory.write(self.sp, Word.from_int(self.pc))
            self.sp -= 1
            self.pc = a1
        elif op == Opcode.RET:
            if self.sp >= self.memory.size - 1:
                raise IndexError("TernaryVM call stack underflow")
            self.sp += 1
            self.pc = self.memory.read(self.sp).to_int()
        else:  # pragma: no cover
            raise RuntimeError(f"Unsupported opcode: {op}")

        return not self.halted

    def run(self, max_cycles: int = 100_000) -> dict[str, Any]:
        """Run the loaded program until `HALT` or `max_cycles` is reached."""
        start_cycles = self.cycles
        while not self.halted:
            if self.cycles - start_cycles >= max_cycles:
                raise RuntimeError(f"TernaryVM exceeded max_cycles={max_cycles}")
            self.step()
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot."""
        return {
            "pc": self.pc,
            "sp": self.sp,
            "halted": self.halted,
            "cycles": self.cycles,
            "registers": {f"R{i}": w.to_int() for i, w in enumerate(self.registers)},
            "flags": {
                "zero": self.flags.zero,
                "sign": self.flags.sign,
                "overflow": self.flags.overflow,
            },
            "ecc": self.memory.stats(),
        }


_FIB_PROGRAM = """
; Compute Fibonacci(20) = 6765 in R0 using 3-way ternary branching
LOADI R0, 0      ; a = 0
LOADI R1, 1      ; b = 1
LOADI R2, 20     ; n = 20
LOADI R3, 0      ; zero reference
LOADI R4, 1      ; decrement step
loop:
  CMP R2, R3
  JZERO done
  MOV R5, R0
  ADD R5, R1     ; next = a + b
  MOV R0, R1     ; a = b
  MOV R1, R5     ; b = next
  SUB R2, R4     ; n -= 1
  JMP loop
done:
  STOREM R0, 0
  HALT
"""


def run_ternary_benchmark() -> dict[str, Any]:
    """Run an end-to-end balanced ternary ALU, SECDED ECC, VM, and 5-trit/byte codec benchmark."""
    # 1. ALU benchmark
    alu = TernaryALU()
    alu_iters = 500
    t0 = time.perf_counter()
    acc = Word.from_int(1)
    step_val = Word.from_int(37)
    for i in range(alu_iters):
        acc = alu.add(acc, step_val).value
        if i % 10 == 0:
            acc = alu.mul(acc, 3).value
    alu_ms = (time.perf_counter() - t0) * 1000.0
    alu_ops_per_sec = round(alu.op_count / max(alu_ms / 1000.0, 1e-9), 1)

    # 2. SECDED ECC single-trit correction verification
    ecc_mem = TernaryECCMemory(size=64)
    t0 = time.perf_counter()
    test_val = Word.from_int(-123456789)
    ecc_mem.write(7, test_val)
    ecc_mem.inject_error(7, trit_position=11, delta=1)
    recovered = ecc_mem.read(7)
    ecc_ms = (time.perf_counter() - t0) * 1000.0
    ecc_ok = (recovered == test_val) and (ecc_mem.single_errors_corrected == 1)

    # 3. TernaryVM Fibonacci(20) execution
    vm = TernaryVM()
    vm.load_program(_FIB_PROGRAM)
    t0 = time.perf_counter()
    vm_state = vm.run()
    vm_ms = (time.perf_counter() - t0) * 1000.0
    fib_result = vm_state["registers"]["R0"]
    vm_cps = round(vm.cycles / max(vm_ms / 1000.0, 1e-9), 1)

    # 4. Balanced Ternary 5-trit/byte Depth Codec benchmark (256x256 synthetic depth map)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    synthetic_depth = (
        0.5
        + 0.3 * np.sin(xx / 28.0) * np.cos(yy / 24.0)
        + 0.15 * np.exp(-(((xx - 128.0) ** 2 + (yy - 128.0) ** 2) / (2.0 * 48.0**2)))
    ).astype(np.float32)
    synthetic_depth = np.clip(synthetic_depth, 0.0, 1.0)

    t0 = time.perf_counter()
    encoded = encode_depth_ternary(synthetic_depth, use_ecc=False)
    decoded = decode_depth_ternary(encoded)
    codec_ms = (time.perf_counter() - t0) * 1000.0
    max_abs_err = float(np.max(np.abs(synthetic_depth - decoded)))

    return {
        "engine": "TernaryCore v2.0",
        "word_trits": 27,
        "opcodes": NUM_OPCODES,
        "alu": {
            "operations": alu.op_count,
            "elapsed_ms": round(alu_ms, 3),
            "ops_per_sec": alu_ops_per_sec,
        },
        "ecc": {
            "scheme": "SECDED-GF3 (27 data + 7 parity = 34 trits)",
            "single_error_corrected": ecc_ok,
            "elapsed_ms": round(ecc_ms, 3),
            "stats": ecc_mem.stats(),
        },
        "vm": {
            "program": "fibonacci(20)",
            "result": fib_result,
            "expected": 6765,
            "passed": fib_result == 6765,
            "cycles": vm.cycles,
            "elapsed_ms": round(vm_ms, 3),
            "cycles_per_sec": vm_cps,
        },
        "codec": {
            "shape": list(synthetic_depth.shape),
            "orig_bytes": encoded["orig_bytes"],
            "packed_bytes": encoded["packed_bytes"],
            "compression_ratio": encoded["compression_ratio"],
            "psnr_db": encoded["psnr_db"],
            "max_abs_error": round(max_abs_err, 5),
            "elapsed_ms": round(codec_ms, 3),
        },
    }
