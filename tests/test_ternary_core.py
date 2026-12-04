"""Comprehensive unit tests for `ternary_ai.config` and `ternary_ai.ternary_core`."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from ternary_ai.config import ClusterSettings, load_settings
from ternary_ai.ternary_core import (
    CODEWORD_TRITS,
    DATA_TRITS,
    NUM_OPCODES,
    TRYTE_MAX,
    TRYTE_MIN,
    WORD_MAX,
    WORD_MIN,
    Opcode,
    TernaryALU,
    TernaryDoubleError,
    TernaryECCMemory,
    TernaryPacket,
    TernaryVM,
    Trit,
    Tryte,
    Word,
    assemble,
    balanced_trits_to_int,
    compute_ternary_discontinuity_mask,
    decode_depth_ternary,
    decode_secded,
    dequantize_ternary,
    encode_depth_ternary,
    encode_secded,
    int_to_balanced_trits,
    mask_to_rgb,
    pack_trits_5_per_byte,
    quantize_ternary,
    run_ternary_benchmark,
    unpack_trits_5_per_byte,
)


class TestBalancedTernaryPrimitives:
    def test_trit_logic_and_arithmetic(self) -> None:
        neg, zero, pos = Trit(-1), Trit(0), Trit(1)
        assert str(neg) == "T"
        assert str(zero) == "0"
        assert str(pos) == "1"
        assert -neg == pos
        assert -zero == zero
        assert ~pos == neg
        assert (neg & pos) == neg
        assert (neg | pos) == pos
        assert neg.consensus(neg) == neg
        assert neg.consensus(pos) == zero
        assert pos.any_op(zero) == pos
        assert neg.any_op(pos) == zero
        assert (neg * neg) == pos
        assert pos.half_add(pos) == (neg, pos)
        assert neg.half_add(neg) == (pos, neg)

        with pytest.raises(ValueError):
            Trit(2)

    @pytest.mark.parametrize("n", [0, 1, -1, 2, -2, 13, -13, 42, -42, 364, -364])
    def test_tryte_roundtrip(self, n: int) -> None:
        t = Tryte.from_int(n)
        assert t.to_int() == n
        assert (-t).to_int() == -n
        assert Tryte.from_string(t.to_string()) == t
        assert balanced_trits_to_int(int_to_balanced_trits(n, width=6)) == n

    def test_tryte_overflow_and_wrap(self) -> None:
        with pytest.raises(OverflowError):
            Tryte.from_int(TRYTE_MAX + 1)
        with pytest.raises(OverflowError):
            Tryte.from_int(TRYTE_MIN - 1)
        assert Tryte.from_int(TRYTE_MAX + 1, wrap=True).to_int() == TRYTE_MIN

    def test_word_roundtrip_and_shifts(self) -> None:
        for n in [0, 1, -1, 729, -987654321, WORD_MAX, WORD_MIN]:
            w = Word.from_int(n)
            assert w.to_int() == n
            assert Word.from_string(w.to_string()) == w
        w = Word.from_int(5)
        assert (w << 2).to_int() == 45
        assert ((w << 2) >> 2).to_int() == 5
        assert len(w.to_trytes()) == 5


class TestTernaryALU:
    def test_full_adder_exhaustive(self) -> None:
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for c in (-1, 0, 1):
                    s, cout = TernaryALU.full_add(a, b, c)
                    assert s in (-1, 0, 1)
                    assert cout in (-1, 0, 1)
                    assert s + 3 * cout == a + b + c

    @pytest.mark.parametrize(
        "a,b",
        [
            (0, 0),
            (17, 25),
            (-12345, 67890),
            (-999999, -111111),
            (123456, -123456),
        ],
    )
    def test_add_sub_mul_divmod(self, a: int, b: int) -> None:
        alu = TernaryALU()
        assert alu.add(a, b).value.to_int() == a + b
        assert alu.sub(a, b).value.to_int() == a - b
        assert alu.mul(a, b).value.to_int() == a * b
        if b != 0:
            q_res, rem = alu.divmod(a, b)
            q = q_res.value.to_int()
            r = rem.to_int()
            assert q * b + r == a
            assert abs(r) < abs(b)

    def test_overflow_detection_and_tritwise_ops(self) -> None:
        alu = TernaryALU()
        ov = alu.add(WORD_MAX, 1)
        assert ov.flags.overflow is True
        assert ov.value.to_int() == WORD_MIN
        mul_ov = alu.mul(123456789, -123456789)
        assert mul_ov.flags.overflow is True
        assert alu.cmp(-10, 5) == -1
        assert alu.cmp(5, 5) == 0
        assert alu.cmp(10, 5) == 1
        assert alu.neg(42).value.to_int() == -42
        assert alu.abs(-42).value.to_int() == 42
        with pytest.raises(ZeroDivisionError):
            alu.divmod(10, 0)


class TestTernarySECDEDECC:
    def test_all_single_trit_errors_corrected(self) -> None:
        original = Word.from_int(-98765432101)
        cw = encode_secded(original)
        assert len(cw) == CODEWORD_TRITS

        # Every single-trit error across all 34 positions (data AND parity) for both deltas
        for pos in range(CODEWORD_TRITS):
            for delta in (-1, 1):
                corrupted = list(cw)
                corrupted[pos] = ((corrupted[pos] % 3) + (delta % 3)) % 3
                corrupted[pos] = -1 if corrupted[pos] == 2 else corrupted[pos]
                res = decode_secded(corrupted)
                assert res.status == "corrected"
                assert res.error_position == pos
                assert res.word == original

    def test_all_double_trit_errors_detected(self) -> None:
        original = Word.from_int(31415926535)
        cw = encode_secded(original)

        # Exhaustively test ALL C(34, 2) * 4 = 2244 distinct double-trit error patterns!
        for p1, p2 in combinations(range(CODEWORD_TRITS), 2):
            for d1 in (-1, 1):
                for d2 in (-1, 1):
                    corrupted = list(cw)
                    for pos, delta in ((p1, d1), (p2, d2)):
                        v = ((corrupted[pos] % 3) + (delta % 3)) % 3
                        corrupted[pos] = -1 if v == 2 else v
                    with pytest.raises(TernaryDoubleError):
                        decode_secded(corrupted, raise_on_double=True)

    def test_ecc_memory_scrub_and_stats(self) -> None:
        mem = TernaryECCMemory(size=32)
        mem.write(3, -777)
        mem.write(9, 12345)
        mem.inject_error(3, 0, delta=1)
        mem.inject_error(9, 2, delta=1)
        mem.inject_error(9, 17, delta=-1)

        assert mem.read(3).to_int() == -777
        assert mem.single_errors_corrected == 1
        with pytest.raises(TernaryDoubleError):
            mem.read(9)
        assert mem.double_errors_detected == 1

        # Re-inject single error and verify scrub repairs it
        mem.write(9, 555)
        mem.inject_error(9, 28, delta=-1)
        report = mem.scrub()
        assert report["corrected"] == 1
        assert report["uncorrectable"] == 0
        assert mem.read(9).to_int() == 555


class TestTernaryVM:
    def test_opcode_count_and_subroutine_program(self) -> None:
        assert NUM_OPCODES == 30
        assert len(Opcode) == 30

        asm = """
        ; Compute 6! = 720 via subroutine CALL/RET and stack PUSH/POP
        LOADI R0, 6
        CALL fact
        STOREM R1, 10
        HALT

        fact:
          LOADI R1, 1
          LOADI R2, 1
          LOADI R3, 0
        fact_loop:
          CMP R0, R3
          JZERO fact_done
          JNEG fact_done
          MUL R1, R0
          SUB R0, R2
          JMP fact_loop
        fact_done:
          RET
        """
        vm = TernaryVM()
        vm.load_program(assemble(asm))
        state = vm.run()
        assert state["halted"] is True
        assert state["registers"]["R1"] == 720
        assert vm.memory.read(10).to_int() == 720

    def test_three_way_branching_and_benchmark(self) -> None:
        asm = """
        LOADI R0, -5
        LOADI R1, 0
        CMP R0, R1
        JNEG is_neg
        JZERO is_zero
        JPOS is_pos
        is_neg:
          LOADI R2, -1
          HALT
        is_zero:
          LOADI R2, 0
          HALT
        is_pos:
          LOADI R2, 1
          HALT
        """
        vm = TernaryVM()
        vm.load_program(asm)
        state = vm.run()
        assert state["registers"]["R2"] == -1

        bench = run_ternary_benchmark()
        assert bench["opcodes"] == 30
        assert bench["ecc"]["single_error_corrected"] is True
        assert bench["vm"]["passed"] is True
        assert bench["vm"]["result"] == 6765
        assert bench["codec"]["compression_ratio"] > 10.0


class TestTernaryQuantizerAndCodec:
    @pytest.mark.parametrize("count", [0, 1, 2, 4, 5, 6, 17, 100, 1023])
    def test_pack_unpack_5_trits_per_byte_roundtrip(self, count: int) -> None:
        rng = np.random.default_rng(42 + count)
        trits = rng.integers(-1, 2, size=count, dtype=np.int8)
        packed = pack_trits_5_per_byte(trits)
        assert len(packed) == (count + 4) // 5
        unpacked = unpack_trits_5_per_byte(packed, count)
        np.testing.assert_array_equal(unpacked, trits)

    def test_pack_unpack_validation(self) -> None:
        with pytest.raises(ValueError):
            pack_trits_5_per_byte([2, 0, -1])
        with pytest.raises(ValueError):
            unpack_trits_5_per_byte(bytes([250]), 5)

    def test_quantize_dequantize_and_depth_codec(self) -> None:
        yy, xx = np.mgrid[0:96, 0:128].astype(np.float32)
        depth = np.clip(0.5 + 0.35 * np.sin(xx / 18.0) * np.cos(yy / 15.0), 0.0, 1.0)

        pkt = quantize_ternary(depth, tile_size=32)
        assert isinstance(pkt, TernaryPacket)
        rec = dequantize_ternary(pkt)
        assert rec.shape == depth.shape
        assert rec.dtype == np.float32

        encoded = encode_depth_ternary(depth, use_ecc=False)
        for key in (
            "payload_b64",
            "shape",
            "tile_size",
            "scales",
            "orig_bytes",
            "packed_bytes",
            "compression_ratio",
            "psnr_db",
            "ecc_enabled",
        ):
            assert key in encoded
        assert encoded["compression_ratio"] > 15.0
        assert encoded["psnr_db"] > 20.0
        dec = decode_depth_ternary(encoded)
        np.testing.assert_allclose(dec, rec, atol=1e-5)

        # ECC-protected encode/decode roundtrip (smaller grid for fast unit test)
        small = depth[:32, :32]
        enc_ecc = encode_depth_ternary(small, use_ecc=True, tile_size=16)
        assert enc_ecc["ecc_enabled"] is True
        dec_ecc = decode_depth_ternary(enc_ecc)
        assert dec_ecc.shape == small.shape
        np.testing.assert_allclose(dec_ecc, dequantize_ternary(quantize_ternary(small, 16)), atol=1e-5)


class TestDepthDiscontinuityMask:
    def test_step_edge_classification_and_rgb(self) -> None:
        depth = np.full((64, 64), 0.1, dtype=np.float32)
        depth[16:48, 16:48] = 0.9  # sharp foreground square

        mask = compute_ternary_discontinuity_mask(depth, threshold=0.08)
        assert mask.shape == depth.shape
        assert mask.dtype == np.int8
        assert set(np.unique(mask).tolist()).issubset({-1, 0, 1})
        # Interior of foreground and far background must be smooth (0)
        assert mask[32, 32] == 0
        assert mask[4, 4] == 0
        # Foreground rim is +1, adjacent occluded background rim is -1
        assert mask[16, 32] == 1
        assert mask[15, 32] == -1

        rgb = mask_to_rgb(mask)
        assert rgb.shape == (64, 64, 3)
        assert rgb.dtype == np.uint8
        assert tuple(rgb[16, 32]) == (34, 211, 238)
        assert tuple(rgb[15, 32]) == (244, 63, 94)
        assert tuple(rgb[4, 4]) == (24, 30, 46)

    def test_constant_depth_is_all_smooth(self) -> None:
        flat = np.full((16, 16), 0.5, dtype=np.float32)
        mask = compute_ternary_discontinuity_mask(flat)
        assert np.all(mask == 0)


class TestClusterConfig:
    def test_yaml_and_env_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cfg_file = tmp_path / "cluster.yaml"
        cfg_file.write_text(
            "host: 127.0.0.1\n"
            "port: 9090\n"
            "edge_host_lan: 192.0.2.10\n"
            "edge_host_tailscale: microdesktop\n"
            "edge_port: 8091\n"
            "routing_policy: prefer_edge\n"
            "default_quality: high\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("TERNARY_EDGE_API_KEY", "test-secret-token")
        monkeypatch.setenv("TERNARY_PORT", "8181")

        settings = load_settings(cfg_file)
        assert isinstance(settings, ClusterSettings)
        assert settings.host == "127.0.0.1"
        assert settings.port == 8181  # env var overrides YAML
        assert settings.edge_api_key == "test-secret-token"
        assert settings.routing_policy == "prefer_edge"
        assert settings.default_quality == "high"
        assert settings.edge_endpoints == [
            "http://192.0.2.10:8091",
            "http://microdesktop:8091",
        ]
