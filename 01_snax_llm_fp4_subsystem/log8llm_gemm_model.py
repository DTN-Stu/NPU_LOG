#!/usr/bin/env python3
"""
Log8LLM Bit-Exact GEMM Tiling & Cycle/Traffic Reference Model (Python)
======================================================================
Golden reference model for `log8llm_top.sv` (IEEE TCAS-I):
  1. Bit-exact Log8-FP4 hardware arithmetic matching RTL:
       - `dot_product_16` (E2M1 Q1xQ1 -> Q2 13-bit signed)
       - `scale_adder` + `logscale_frac_scaler` (3-term CSD Q5 -> Q7 19-bit)
       - `bidirectional_shifter` (Q7 -> Q16.16 32-bit saturating)
       - `accum_adder` (32-bit saturating signed) + `Split 16b+16b` MSB gating
       - `logscale_lazy_drain_norm` (exact Q16.16 -> IEEE-754 FP16 RNE)
  2. Complete Two-Level Dynamic GEMM Tiling on 288-KB Cluster-Split TCDM:
       - Cluster A (144 KB) <-> Cluster B (144 KB) Ping-Pong
       - Level 1 (Decode / Matrix-Fits): X stationary in TCDM, W streamed 1x
       - Level 2 (Prefill): Dynamic N-Outer vs M-Outer minimizing DRAM bytes
       - K-Split (K > 16,384): automatic Raw O_32b save/pre-load via 256b bus
  3. Built-in RTL cross-check (Test 3) + Llama-3.2-1B Prefill/Decode profiler.
"""

from dataclasses import dataclass
from typing import Tuple, Dict, Any
import math
import numpy as np


# =============================================================================
# 1. HARDWARE CONSTANTS (Matches `log8llm_top.sv`)
# =============================================================================
NUM_LANES         = 16          # 16 MAC lanes (N_hw = 16)
BLOCK_SIZE        = 16          # 16 FP4 elements per 72b Log8-FP4 packet
ACC_SLOTS         = 16          # 16 D-Latch slots (M_hw = 16)
PKT_BYTES         = 9           # 72 bits = 9 bytes
CLUSTER_BYTES     = 144 * 1024  # 144 KB per Cluster (16 banks x 1024 x 9B)
TOTAL_TCDM_BYTES  = 288 * 1024  # 288 KB total TCDM (Cluster A + B)
FREQ_HZ           = 600e6       # 600 MHz ASAP7 7nm
DRAM_BW_GBS       = 25.6        # 1-ch LPDDR5 default (configurable)
DMA_TCDM_BW_GBS   = 43.2        # 8x72b @ 600 MHz = 72 B/cyc = 43.2 GB/s
PRELOAD_SAVE_CYC  = 32          # 16 slots x 2 beats (256b/cyc)

# Exact RTL LUTs (from `fp4_mult_lut.sv` & `log8_fp4_arith_units.sv`)
# E2M1 magnitude in Q1 (value * 2): 0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
E2M1_Q1 = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int32)
CSD_Q5  = np.array([32, 35, 38, 41, 46, 49, 54, 59], dtype=np.int64)

INT32_MAX =  2147483647
INT32_MIN = -2147483648


# =============================================================================
# 2. BIT-EXACT LOG8-FP4 ARITHMETIC (1:1 WITH RTL)
# =============================================================================
def decode_fp4_q1(codes_4b: np.ndarray) -> np.ndarray:
    """Decode 4-bit E2M1 codes -> signed Q1 integers (value * 2)."""
    sign = (codes_4b >> 3) & 1
    mag  = codes_4b & 0x7
    val  = E2M1_Q1[mag]
    return np.where(sign != 0, -val, val).astype(np.int32)


def pack_log8_pkt(codes_16: np.ndarray, scale_log8: int) -> int:
    """Pack 16 x 4-bit E2M1 codes + 8-bit signed Log8 scale into 72-bit int."""
    pkt = (int(scale_log8) & 0xFF) << 64
    for i in range(16):
        pkt |= (int(codes_16[i]) & 0xF) << (i * 4)
    return pkt


def mac_block_16_bitexact(
    act_codes: np.ndarray,   # shape (16,) uint8 (4-bit E2M1)
    act_scale: int,          # int8 Log8 scale
    wt_codes:  np.ndarray,   # shape (16, 16) uint8 -> (lane, elem)
    wt_scales: np.ndarray,   # shape (16,) int8
) -> np.ndarray:
    """
    Bit-exact replica of `log8_fp4_mac_array.sv` Stage 1A + Stage 1B:
    Returns 16 x signed INT32 Q16.16 aligned products.
    """
    a_q1 = decode_fp4_q1(act_codes)                   # (16,)
    w_q1 = decode_fp4_q1(wt_codes)                    # (16, 16)
    dot_q2 = np.sum(w_q1 * a_q1[None, :], axis=1, dtype=np.int64)  # (16,) Q2

    # scale_adder: 9-bit signed sum -> q = res >> 3, r = res & 7
    s_sum = np.int64(int(act_scale)) + wt_scales.astype(np.int64)
    q = s_sum >> 3
    r = s_sum & 7

    # logscale_frac_scaler: 3-term CSD (Q2 * Q5 = Q7)
    scaled_q7 = dot_q2 * CSD_Q5[r]

    # bidirectional_shifter: net_shift = q + (FRAC_BITS - 7) = q + 9
    net_shift = q + 9
    out = np.zeros(NUM_LANES, dtype=np.int64)
    for l in range(NUM_LANES):
        sp = int(scaled_q7[l])
        ns = int(net_shift[l])
        if sp == 0:
            out[l] = 0
        elif ns < 0:
            rsh = min(-ns, 19)
            out[l] = sp >> rsh
        elif ns >= 26:
            out[l] = INT32_MIN if sp < 0 else INT32_MAX
        else:
            val = sp << ns
            out[l] = max(INT32_MIN, min(INT32_MAX, val))
    return out.astype(np.int32)


def sat_add_i32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-exact 32-bit signed saturating addition (`accum_adder`)."""
    s = a.astype(np.int64) + b.astype(np.int64)
    return np.clip(s, INT32_MIN, INT32_MAX).astype(np.int32)


def is_split16_sext(val_i32: np.ndarray) -> np.ndarray:
    """Bit-exact Split 16b+16b MSB sign-extension detector (`log8llm_acc_buffer`)."""
    u = val_i32.view(np.uint32)
    lo = u & np.uint32(0xFFFF)
    hi = (u >> np.uint32(16)) & np.uint32(0xFFFF)
    sext_hi = np.where((lo & np.uint32(0x8000)) != 0, np.uint32(0xFFFF), np.uint32(0x0000))
    return hi == sext_hi


def q16_16_to_fp16_bits(val_i32: int, frac_bits: int = 16) -> int:
    """Bit-exact replica of `logscale_lazy_drain_norm` (Q16.16 -> IEEE-754 FP16)."""
    v = int(val_i32)
    if v == 0:
        return 0x0000
    sign = 1 if v < 0 else 0
    abs_y = (-v) & 0xFFFFFFFF if sign else (v & 0xFFFFFFFF)
    lzc = 32 - abs_y.bit_length()
    raw_exp = 31 - lzc - frac_bits + 15
    norm_shifted = (abs_y << lzc) & 0xFFFFFFFF
    mant = (norm_shifted >> 21) & 0x3FF
    guard = (norm_shifted >> 20) & 1
    rnd   = (norm_shifted >> 19) & 1
    sticky = 1 if (norm_shifted & 0x7FFFF) != 0 else 0
    round_up = guard & (rnd | sticky | (mant & 1))
    rounded_mant = mant + round_up
    final_exp = raw_exp + 1 if (rounded_mant & 0x400) else raw_exp
    if final_exp <= 0:
        return 0x0000
    if final_exp >= 31:
        return (sign << 15) | (0x1E << 10) | 0x3FF
    return (sign << 15) | ((final_exp & 0x1F) << 10) | (rounded_mant & 0x3FF)


# =============================================================================
# 3. TWO-LEVEL DYNAMIC GEMM TILING PLANNER (CLUSTER-SPLIT 144KB + 144KB)
# =============================================================================
@dataclass
class GemmTilePlan:
    M: int
    K: int
    N: int
    schedule: str          # "LEVEL1_X_STAT", "N_OUTER", or "M_OUTER"
    M_tile: int            # <= 16 (D-Latch slots)
    N_sub: int             # Weight columns per DMA cluster tile (multiple of 16)
    K_sub: int             # K per tile (== K whenever K <= 16,384)
    num_k_splits: int      # 1 for K <= 16,384; >1 uses Raw O_32b save/pre-load
    num_m_tiles: int
    num_n_sub: int
    dram_w_bytes: int
    dram_x_bytes: int
    dram_y_bytes: int
    total_dram_bytes: int
    compute_cycles: int
    preload_save_cycles: int
    dram_cycles: float
    total_cycles: int      # Ping-Pong overlapped: max(compute + o32, dram)


def plan_gemm_tiling(
    M: int, K: int, N: int,
    out_fp16: bool = False,
    dram_bw_gbs: float = DRAM_BW_GBS,
    freq_hz: float = FREQ_HZ,
) -> GemmTilePlan:
    """
    Complete Log8LLM GEMM Tiling Planner (inspired by MiX Two-Level Dynamic
    Tiling, specialized for 288-KB Cluster-Split 6T SRAM + 1-KB D-Latch).
    """
    assert K % BLOCK_SIZE == 0 and N % NUM_LANES == 0, "K and N must be multiples of 16"

    M_tile = min(M, ACC_SLOTS)
    k_blocks = K // BLOCK_SIZE

    # Bytes per 16-col Weight slice across full K: k_blocks * 16 * 9B
    w_1ntile_bytes = k_blocks * NUM_LANES * PKT_BYTES
    # Bytes for 1 M_tile of X across full K: M_tile * k_blocks * 9B
    x_1mtile_bytes = M_tile * k_blocks * PKT_BYTES

    # 1. Check K-Split (only needed if K > 16,384 where 1 N-tile > 144 KB!)
    if w_1ntile_bytes <= CLUSTER_BYTES:
        num_k_splits = 1
        K_sub = K
    else:
        max_kb = CLUSTER_BYTES // (NUM_LANES * PKT_BYTES)  # 1,024 blocks = 16,384
        K_sub = max_kb * BLOCK_SIZE
        num_k_splits = math.ceil(K / K_sub)

    kb_sub = K_sub // BLOCK_SIZE
    w_1ntile_sub = kb_sub * NUM_LANES * PKT_BYTES
    x_1mtile_sub = M_tile * kb_sub * PKT_BYTES

    # Reserve space in opposite cluster for X_tile + Y_tile (~4 KB)
    y_reserve = 4 * 1024
    # Max N_sub that fits in 1 Cluster (144 KB) for Ping-Pong Weight tile
    if M == 1:
        # Decode: mirror tiny X (1-4.5 KB) in both clusters, fill rest with W
        usable_w = CLUSTER_BYTES - x_1mtile_sub - 1024
    else:
        usable_w = CLUSTER_BYTES - y_reserve
    max_ntiles_per_cluster = max(1, usable_w // w_1ntile_sub)
    N_sub = min(N, max_ntiles_per_cluster * NUM_LANES)

    num_m_tiles = math.ceil(M / M_tile)
    num_n_sub   = math.ceil(N / N_sub)

    full_w_bytes = (K // BLOCK_SIZE) * N * PKT_BYTES
    full_x_bytes = M * (K // BLOCK_SIZE) * PKT_BYTES
    full_y_bytes = (M * N * 2) if out_fp16 else (M * (N // BLOCK_SIZE) * PKT_BYTES)

    # 2. Level-1 Check (Decode / Small M where full X fits in 1 Cluster!)
    if full_x_bytes <= (CLUSTER_BYTES // 2) and num_k_splits == 1:
        schedule = "LEVEL1_X_STAT"
        dram_w_bytes = full_w_bytes
        dram_x_bytes = full_x_bytes
    else:
        # 3. Level-2 Dynamic N-Outer vs M-Outer (MiX optimal DRAM rule)
        cost_n_outer = full_w_bytes + full_x_bytes * num_n_sub
        cost_m_outer = full_x_bytes + full_w_bytes * num_m_tiles
        if cost_n_outer <= cost_m_outer:
            schedule     = "N_OUTER"
            dram_w_bytes = full_w_bytes
            dram_x_bytes = full_x_bytes * num_n_sub
        else:
            schedule     = "M_OUTER"
            dram_w_bytes = full_w_bytes * num_m_tiles
            dram_x_bytes = full_x_bytes

    # If K-Split occurs (K > 16,384), O_32b (1 KB/tile) stays in TCDM!
    # Only adds 32-cyc Save + 32-cyc Pre-load per intermediate K-split (0 DRAM spill!)
    total_hw_tiles = num_m_tiles * (N // NUM_LANES)
    compute_cycles = math.ceil(M * K * N / (NUM_LANES * BLOCK_SIZE))
    preload_save_cycles = 0
    if num_k_splits > 1:
        # (num_k_splits - 1) saves + (num_k_splits - 1) preloads of M_tile slots (2 cyc/slot)
        preload_save_cycles = total_hw_tiles * (num_k_splits - 1) * (2 * M_tile * 2)

    total_dram_bytes = dram_w_bytes + dram_x_bytes + full_y_bytes
    eff_bw_gbs = min(dram_bw_gbs, DMA_TCDM_BW_GBS)
    dram_bytes_per_cyc = (eff_bw_gbs * 1e9) / freq_hz
    dram_cycles = total_dram_bytes / dram_bytes_per_cyc

    # True Ping-Pong overlaps DMA with Compute across Cluster A <-> B
    total_cycles = int(math.ceil(max(compute_cycles + preload_save_cycles, dram_cycles)))

    return GemmTilePlan(
        M=M, K=K, N=N, schedule=schedule, M_tile=M_tile, N_sub=N_sub, K_sub=K_sub,
        num_k_splits=num_k_splits, num_m_tiles=num_m_tiles, num_n_sub=num_n_sub,
        dram_w_bytes=dram_w_bytes, dram_x_bytes=dram_x_bytes, dram_y_bytes=full_y_bytes,
        total_dram_bytes=total_dram_bytes, compute_cycles=compute_cycles,
        preload_save_cycles=preload_save_cycles, dram_cycles=dram_cycles,
        total_cycles=total_cycles,
    )


# =============================================================================
# 4. BIT-EXACT TILED GEMM EXECUTION ENGINE (FOR RTL COMPARISON)
# =============================================================================
def run_tiled_gemm_bitexact(
    X_codes: np.ndarray,   # (M, K//16, 16) uint8 (4-bit E2M1)
    X_scales: np.ndarray,  # (M, K//16)     int8  (Log8)
    W_codes: np.ndarray,   # (N, K//16, 16) uint8 (4-bit E2M1)
    W_scales: np.ndarray,  # (N, K//16)     int8  (Log8)
    force_k_sub: int = 0,  # Optional override to test K-split on smaller K
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Executes Log8LLM tiled GEMM bit-for-bit identically to `log8llm_top.sv`:
      - Tracks exact Q16.16 accumulator (INT32), FP16 output bits (uint16),
        and Split 16b+16b MSB sign-extension clock-gating hit rate!
    """
    M, kb_total, _ = X_codes.shape
    N = W_codes.shape[0]
    K = kb_total * BLOCK_SIZE

    plan = plan_gemm_tiling(M, K, N)
    K_sub = force_k_sub if force_k_sub > 0 else plan.K_sub
    kb_sub = K_sub // BLOCK_SIZE
    num_k_splits = math.ceil(kb_total / kb_sub)

    Y_q16 = np.zeros((M, N), dtype=np.int32)
    Y_fp16 = np.zeros((M, N), dtype=np.uint16)

    total_lane_writes = 0
    msb_gated_writes  = 0
    o32_preload_events = 0

    # Execute tile-by-tile matching hardware D-Latch (16 slots x 16 lanes)
    for m0 in range(0, M, ACC_SLOTS):
        m_len = min(ACC_SLOTS, M - m0)
        for n0 in range(0, N, NUM_LANES):
            # Simulated 1-KB TCDM O_32b buffer (used only if num_k_splits > 1)
            tcdm_o32 = np.zeros((m_len, NUM_LANES), dtype=np.int32)

            for ks in range(num_k_splits):
                kb0 = ks * kb_sub
                kb1 = min(kb_total, kb0 + kb_sub)

                # D-Latch 16x16 accumulator
                if ks == 0:
                    acc = np.zeros((m_len, NUM_LANES), dtype=np.int32)
                else:
                    # Pre-load O_32b from TCDM (rescale = 1.0 in GEMM K-split)
                    acc = tcdm_o32.copy()
                    o32_preload_events += 1

                for kb in range(kb0, kb1):
                    w_c = W_codes[n0:n0+NUM_LANES, kb, :]   # (16, 16)
                    w_s = W_scales[n0:n0+NUM_LANES, kb]     # (16,)
                    for t in range(m_len):
                        prod = mac_block_16_bitexact(
                            X_codes[m0 + t, kb, :], int(X_scales[m0 + t, kb]), w_c, w_s
                        )
                        acc[t, :] = sat_add_i32(acc[t, :], prod)
                        sext_mask = is_split16_sext(acc[t, :])
                        total_lane_writes += NUM_LANES
                        msb_gated_writes  += int(np.sum(sext_mask))

                if ks < num_k_splits - 1:
                    # Raw O_32b Bypass -> TCDM
                    tcdm_o32 = acc.copy()
                else:
                    # Final Drain -> logscale_lazy_drain_norm (Q16.16 -> FP16)
                    Y_q16[m0:m0+m_len, n0:n0+NUM_LANES] = acc
                    for t in range(m_len):
                        for l in range(NUM_LANES):
                            Y_fp16[m0 + t, n0 + l] = q16_16_to_fp16_bits(acc[t, l])

    stats = {
        "plan": plan,
        "total_lane_writes": total_lane_writes,
        "msb_gated_writes": msb_gated_writes,
        "msb_gate_hit_pct": 100.0 * msb_gated_writes / max(1, total_lane_writes),
        "latch_clk_save_pct": 50.0 * msb_gated_writes / max(1, total_lane_writes),
        "o32_preload_events": o32_preload_events,
    }
    return Y_q16, Y_fp16, stats


# =============================================================================
# 5. BUILT-IN SELF-TEST (CROSS-CHECK VS `tb_log8llm_top.sv` + LLAMA-3.2-1B)
# =============================================================================
if __name__ == "__main__":
    print("=" * 78)
    print("  1. BIT-EXACT CROSS-CHECK AGAINST `tb_log8llm_top.sv` TEST 3")
    print("=" * 78)
    # Exact stimulus from tb_log8llm_top.sv Test 3:
    # M=2, K=16, N=16; FP4 code 4'b0010 (+1.0), Token 0 scale=-48, Token 1 scale=0
    X_c = np.full((2, 1, 16), 0b0010, dtype=np.uint8)
    X_s = np.array([[-48], [0]], dtype=np.int8)
    W_c = np.full((16, 1, 16), 0b0010, dtype=np.uint8)
    W_s = np.zeros((16, 1), dtype=np.int8)

    Y_q16, Y_fp16, st = run_tiled_gemm_bitexact(X_c, X_s, W_c, W_s)
    tok0_hex = f"0x{Y_fp16[0, 0]:04x}"
    tok1_hex = f"0x{Y_fp16[1, 0]:04x}"
    print(f"  Token 0 (|val|<0.5, MSB-gated): Q16.16={Y_q16[0,0]:8d}, FP16={tok0_hex} (RTL=0x3400)")
    print(f"  Token 1 (|val|>=0.5, full 32b): Q16.16={Y_q16[1,0]:8d}, FP16={tok1_hex} (RTL=0x4c00)")
    print(f"  Split 16b+16b MSB Gating Hit  : {st['msb_gate_hit_pct']:.1f}% (16/32 lane writes)")
    assert Y_fp16[0, 0] == 0x3400 and Y_fp16[1, 0] == 0x4C00, "Mismatch vs RTL Test 3!"
    print("  [PASS] 100% BIT-EXACT MATCH WITH RTL `tb_log8llm_top.sv`!\n")

    # Verify K-Split bit-exactness (splitting K=64 into K_sub=32 must give IDENTICAL output!)
    rng = np.random.default_rng(42)
    X_c2 = rng.integers(0, 16, size=(16, 4, 16), dtype=np.uint8)
    X_s2 = rng.integers(-40, -16, size=(16, 4), dtype=np.int8)
    W_c2 = rng.integers(0, 16, size=(32, 4, 16), dtype=np.uint8)
    W_s2 = rng.integers(-40, -16, size=(32, 4), dtype=np.int8)
    y_full, fp_full, st_full = run_tiled_gemm_bitexact(X_c2, X_s2, W_c2, W_s2)
    y_kspl, fp_kspl, st_kspl = run_tiled_gemm_bitexact(X_c2, X_s2, W_c2, W_s2, force_k_sub=32)
    assert np.array_equal(y_full, y_kspl) and np.array_equal(fp_full, fp_kspl)
    print(f"  [PASS] K-Split Raw O_32b Pre-load bit-exact verified (preloads={st_kspl['o32_preload_events']}, "
          f"MSB-gate={st_full['msb_gate_hit_pct']:.1f}%).\n")

    print("=" * 78)
    print("  2. LOG8LLM GEMM TILING SCHEDULE — LLAMA-3.2-1B (600 MHz, 25.6 GB/s LPDDR5)")
    print("=" * 78)
    cases = [
        ("Prefill q/o_proj",   512,  2048, 2048),
        ("Prefill gate/up",    512,  2048, 8192),
        ("Prefill down_proj",  512,  8192, 2048),
        ("Decode  q/o_proj",     1,  2048, 2048),
        ("Decode  gate/up",      1,  2048, 8192),
        ("Decode  down_proj",    1,  8192, 2048),
        ("Stress  K=32K",       16, 32768,   64),
    ]
    hdr = (f"{'Layer':<19} {'Schedule':<14} {'N_sub':>5} {'K_spl':>5} "
           f"{'DRAM(MB)':>9} {'Cmp(cyc)':>10} {'DMA(cyc)':>10} {'Tot(cyc)':>10} {'Bound':>6}")
    print(hdr)
    print("-" * len(hdr))
    for name, M, K, N in cases:
        p = plan_gemm_tiling(M, K, N)
        bnd = "DRAM" if p.dram_cycles > (p.compute_cycles + p.preload_save_cycles) else "COMP"
        print(f"{name:<19} {p.schedule:<14} {p.N_sub:>5} {p.num_k_splits:>5} "
              f"{p.total_dram_bytes/1e6:>9.2f} {p.compute_cycles:>10,} "
              f"{int(p.dram_cycles):>10,} {p.total_cycles:>10,} {bnd:>6}")
