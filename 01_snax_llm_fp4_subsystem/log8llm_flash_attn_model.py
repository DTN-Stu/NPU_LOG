"""
Log8LLM Bit-Exact FlashAttention Golden Model & Vector Generator
================================================================
Matches RTL 100% bit-for-bit across:
  1. `log8_fp4_mac_array`       (QK^T and P*V)
  2. `softmax_requantizer` [C3] (Exp-Free 7-Threshold Encoder -> 72b P_tile + dm + l_contrib)
  3. `vsq_rescaler_32b`         (8-lane CSD shift-add rescaler in o32_preload_rescaler & l_accum)
  4. `l_accumulator`            (Running l[q] + LZC + 32-LUT reciprocal 1/l)
  5. `log8llm_normalizer`       (O * (1/l) -> FP16)

Generates `sim_vecs/fa_*.hex` for `tb_log8llm_flash_attn.sv`.
"""

import os
import numpy as np
from log8llm_gemm_model import (
    mac_block_16_bitexact,
    sat_add_i32,
    q16_16_to_fp16_bits,
)

# Exact constants from softmax_requantizer.sv & l_accumulator.sv
TH_LIST = [17238, 50961, 82774, 116497, 148310, 196608, 300480]
MAG_LIST = [7, 6, 5, 4, 3, 2, 1, 0]
MINT_LUT = [0, 1, 2, 3, 4, 6, 8, 12]
CSD_Q5   = [32, 35, 38, 41, 46, 49, 54, 59]
RECIP_LUT = [
    32768, 31775, 30840, 29960, 29127, 28339, 27592, 26884,
    26214, 25579, 24976, 24403, 23859, 23341, 22847, 22376,
    21926, 21495, 21083, 20687, 20308, 19944, 19594, 19258,
    18934, 18622, 18322, 18032, 17752, 17482, 17220, 16968,
]
S_MIN = -2147483648
SCORE_FRAC = 16
P_OFFSET = -21
P_RND = 1 << (SCORE_FRAC - 4)


def vsq_rescaler_32b_bitexact(val_in: int, resc_q: int, resc_r: int) -> int:
    """Bit-exact model of vsq_rescaler_32b.sv."""
    v = int(val_in)
    m_r = CSD_Q5[resc_r & 7]
    prod_38 = v * m_r
    if resc_q < -26:
        net_rshift = 32
    else:
        net_rshift = 5 + ((-resc_q) & 0x1F)
    shifted = (prod_38 + (1 << (net_rshift - 1))) >> net_rshift
    # Wrap to signed 32-bit
    shifted &= 0xFFFFFFFF
    if shifted & 0x80000000:
        shifted -= 0x100000000
    return shifted


def softmax_requantizer_bitexact(
    scores_16: np.ndarray, key_mask: int, row_start: bool, m_curr: int
):
    """Bit-exact model of softmax_requantizer.sv for 1 query & 16 keys."""
    any_valid = (key_mask != 0)
    score_msk = [int(scores_16[t]) if ((key_mask >> t) & 1) else S_MIN for t in range(16)]
    blk_max = max(score_msk)

    if not any_valid:
        m_next = m_curr
        resc_req = False
    elif row_start:
        m_next = blk_max
        resc_req = False
    else:
        m_next = blk_max if blk_max > m_curr else m_curr
        resc_req = (blk_max > m_curr)

    resc_delta = m_curr - m_next  # <= 0
    resc_oct = resc_delta >> SCORE_FRAC
    if resc_oct < -128:
        resc_q = -128
    elif resc_oct > 127:
        resc_q = 127
    else:
        resc_q = resc_oct
    resc_r = (resc_delta >> (SCORE_FRAC - 3)) & 0x7

    # Stage 2: p_blk, codes, l_contrib
    blk_max_minus_m = blk_max - m_next
    p_wide = ((blk_max_minus_m + P_RND) >> (SCORE_FRAC - 3)) + P_OFFSET
    if p_wide < -128:
        p_blk = -128
    elif p_wide > 127:
        p_blk = 127
    else:
        p_blk = p_wide

    codes = np.zeros(16, dtype=np.uint8)
    csum = 0
    for t in range(16):
        if (key_mask >> t) & 1:
            d = blk_max - score_msk[t]
            mag = 0
            for th, m_code in zip(TH_LIST, MAG_LIST):
                if d <= th:
                    mag = m_code
                    break
            codes[t] = mag  # sign=0
            csum += MINT_LUT[mag]
        else:
            codes[t] = 0

    q_s = p_blk >> 3
    r_s = p_blk & 0x7
    prod = csum * CSD_Q5[r_s]
    sh = (q_s & 0x1F) + SCORE_FRAC
    sh &= 0x1F
    if sh > 15:
        sh = 15
    if sh >= 6:
        l_contrib = (prod << (sh - 6)) & 0xFFFFFFFF
    else:
        l_contrib = (prod >> (6 - sh)) & 0xFFFFFFFF
    if l_contrib & 0x80000000:
        l_contrib -= 0x100000000

    resc_valid = any_valid and resc_req
    return codes, p_blk, l_contrib, m_next, resc_valid, resc_q, resc_r


def l_accum_inv_l_bitexact(l_val: int):
    """Bit-exact model of l_accumulator.sv reciprocal generator."""
    if l_val <= 0:
        return 0, 30
    v31 = l_val & 0x7FFFFFFF
    lzc = 30
    for bit in range(30, -1, -1):
        if (v31 >> bit) & 1:
            lzc = 30 - bit
            break
    l_norm = (v31 << lzc) & 0x7FFFFFFF
    lut_idx = (l_norm >> 25) & 0x1F
    return RECIP_LUT[lut_idx], lzc


def normalizer_div_l_fp16_bitexact(acc_i32: int, inv_l_mant: int, inv_l_exp: int) -> int:
    """Bit-exact model of log8llm_normalizer.sv (PV mode: bypass_inv_l=0)."""
    raw_mult = int(acc_i32) * int(inv_l_mant)
    if inv_l_exp <= 29:
        scaled = raw_mult >> (29 - inv_l_exp)
    else:
        scaled = raw_mult << (inv_l_exp - 29)
    if scaled > 2147483647:
        scaled = 2147483647
    elif scaled < -2147483648:
        scaled = -2147483648
    return q16_16_to_fp16_bits(scaled)


def run_flash_attention_bitexact(
    Q_c: np.ndarray, Q_s: np.ndarray,    # (M_q, d_h/16, 16), (M_q, d_h/16)
    K_c: np.ndarray, K_s: np.ndarray,    # (N_kv, d_h/16, 16), (N_kv, d_h/16)
    V_c: np.ndarray, V_s: np.ndarray,    # (d_h, N_kv/16, 16), (d_h, N_kv/16) -- already V^T!
    last_kv_mask: int = 0xFFFF,
):
    """Bit-exact TCDM-Tiled FlashAttention (B_K=16, Auto-dv across d_h/16 slices)."""
    M_q, k_blks, _ = Q_c.shape
    N_kv = K_c.shape[0]
    d_h  = V_c.shape[0]
    num_kv_blks = N_kv // 16
    num_dv      = d_h // 16

    m_q = [S_MIN] * M_q
    l_q = [0] * M_q
    O_acc = np.zeros((num_dv, M_q, 16), dtype=np.int64)  # Q16.16 in TCDM
    O_fp16 = np.zeros((M_q, d_h), dtype=np.uint16)

    for kv in range(num_kv_blks):
        k_mask = last_kv_mask if (kv == num_kv_blks - 1) else 0xFFFF
        row_start = (kv == 0)

        # Phase 1: QK^T -> S_tile[M_q, 16]
        S_tile = np.zeros((M_q, 16), dtype=np.int64)
        for kb in range(k_blks):
            k_c_blk = K_c[kv*16:(kv+1)*16, kb, :]
            k_s_blk = K_s[kv*16:(kv+1)*16, kb]
            for q in range(M_q):
                prod = mac_block_16_bitexact(Q_c[q, kb, :], int(Q_s[q, kb]), k_c_blk, k_s_blk)
                S_tile[q, :] = sat_add_i32(S_tile[q, :], prod)

        # Phase 1b: Exp-Free Softmax [C3] -> P_tile + dm + l_q
        P_c = np.zeros((M_q, 16), dtype=np.uint8)
        P_s = np.zeros(M_q, dtype=np.int8)
        tile_resc_en = [False] * M_q
        tile_dm = [0] * M_q  # 11-bit signed {resc_q[7:0], resc_r[2:0]}

        for q in range(M_q):
            codes, p_blk, l_contrib, m_next, r_vld, r_q, r_r = softmax_requantizer_bitexact(
                S_tile[q, :], k_mask, row_start, m_q[q]
            )
            m_q[q] = m_next
            P_c[q, :] = codes
            P_s[q] = np.int8(p_blk)

            # Update o32_preload_rescaler tile_dm_q
            if r_vld:
                tile_resc_en[q] = True
                dm_in = (r_q << 3) | r_r
                tile_dm[q] += dm_in

            # Update l_accumulator
            if row_start:
                l_q[q] = l_contrib
            elif r_vld:
                l_resc = vsq_rescaler_32b_bitexact(l_q[q], r_q, r_r)
                l_q[q] = int(sat_add_i32(np.array([l_resc]), np.array([l_contrib]))[0])
            else:
                l_q[q] = int(sat_add_i32(np.array([l_q[q]]), np.array([l_contrib]))[0])

        # Phase 2 & 3: Auto-dv loop (Pre-load + CSD Rescale -> PV -> Raw O_32b or Final 1/l FP16)
        for dv in range(num_dv):
            # Pre-load & On-the-Fly CSD Rescale (for kv > 0)
            if kv > 0:
                for q in range(M_q):
                    if tile_resc_en[q]:
                        dm_val = tile_dm[q]
                        sq = dm_val >> 3
                        sr = dm_val & 0x7
                        for l in range(16):
                            O_acc[dv, q, l] = vsq_rescaler_32b_bitexact(O_acc[dv, q, l], sq, sr)

            # P x V[dv]
            v_c_blk = V_c[dv*16:(dv+1)*16, kv, :]
            v_s_blk = V_s[dv*16:(dv+1)*16, kv]
            for q in range(M_q):
                prod = mac_block_16_bitexact(P_c[q, :], int(P_s[q]), v_c_blk, v_s_blk)
                O_acc[dv, q, :] = sat_add_i32(O_acc[dv, q, :], prod)

            # Phase 4: Final kv_blk -> 1/l Normalizer -> FP16
            if kv == num_kv_blks - 1:
                for q in range(M_q):
                    inv_m, inv_e = l_accum_inv_l_bitexact(l_q[q])
                    for l in range(16):
                        O_fp16[q, dv*16 + l] = normalizer_div_l_fp16_bitexact(
                            int(O_acc[dv, q, l]), inv_m, inv_e
                        )

    return O_fp16, O_acc, m_q, l_q


def slq_encode_16_bitexact(fp16_16) -> int:
    """Bit-exact model of slq_encoder.sv (16 x FP16 -> 72-bit Log8-FP4 packet)."""
    th = [2, 6, 10, 14, 18, 24, 36]
    mags = [7, 6, 5, 4, 3, 2, 1]
    mu = []
    signs = []
    for h in fp16_16:
        hv = int(h) & 0xFFFF
        s = (hv >> 15) & 1
        e = (hv >> 10) & 0x1F
        m = hv & 0x3FF
        signs.append(s)
        if e == 0:
            mu.append(0)
        elif e == 31:
            mu.append(247)
        else:
            mu.append((e << 3) | ((m >> 7) & 0x7))
    mu_max = max(mu)
    if mu_max == 0:
        scale_sat = 0
    else:
        scale_raw = mu_max - 140
        scale_sat = max(-128, min(127, scale_raw))
    pkt = (scale_sat & 0xFF) << 64
    for i in range(16):
        if mu[i] == 0 or mu_max == 0:
            code = 0
        else:
            diff = mu_max - mu[i]
            mag = 0
            for t, mc in zip(th, mags):
                if diff <= t:
                    mag = mc
                    break
            code = 0 if mag == 0 else ((signs[i] << 3) | mag)
        pkt |= (code & 0xF) << (4 * i)
    return pkt


def pack_pkt72(codes_16: np.ndarray, scale_i8: int) -> int:
    val = (int(scale_i8) & 0xFF) << 64
    for i in range(16):
        val |= (int(codes_16[i]) & 0xF) << (4 * i)
    return val


def write_hex(path: str, vals, width_hex: int):
    with open(path, "w") as f:
        for v in vals:
            f.write(f"{int(v):0{width_hex}x}\n")


if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_vecs")
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # SUITE 1: Prefill FlashAttention (M_q=16, N_KV=64, d_h=64, Causal Mask=0x0FFF)
    #   Deliberately ramp K scales slightly across kv=0..3 so running max m_q
    #   INCREASES across KV blocks -> thoroughly exercises CSD O_32b rescaling!
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(2026)
    M_q, N_kv, d_h = 16, 64, 64
    k_blks = d_h // 16       # 4
    num_kv = N_kv // 16      # 4
    num_dv = d_h // 16       # 4

    Q_c = rng.integers(0, 16, size=(M_q, k_blks, 16), dtype=np.uint8)
    Q_s = rng.integers(-28, -16, size=(M_q, k_blks), dtype=np.int8)
    K_c = rng.integers(0, 16, size=(N_kv, k_blks, 16), dtype=np.uint8)
    K_s = np.zeros((N_kv, k_blks), dtype=np.int8)
    for kv in range(num_kv):
        K_s[kv*16:(kv+1)*16, :] = rng.integers(-30 + kv*3, -20 + kv*3, size=(16, k_blks), dtype=np.int8)
    V_c = rng.integers(0, 16, size=(d_h, num_kv, 16), dtype=np.uint8)
    V_s = rng.integers(-28, -16, size=(d_h, num_kv), dtype=np.int8)

    O_pref, _, m_pref, l_pref = run_flash_attention_bitexact(
        Q_c, Q_s, K_c, K_s, V_c, V_s, last_kv_mask=0x0FFF
    )

    # Write Prefill hex vectors:
    #   fa_pref_q.hex: [kb][q] -> 4*16 = 64 pkts
    #   fa_pref_k.hex: [kv][kb][lane 0..15] -> 4*4*16 = 256 pkts
    #   fa_pref_v.hex: [kv][dv][lane 0..15] -> 4*4*16 = 256 pkts
    #   fa_pref_o_gold.hex: [q][d] -> 16*64 = 1024 FP16
    write_hex(os.path.join(out_dir, "fa_pref_q.hex"),
              [pack_pkt72(Q_c[q, kb], Q_s[q, kb]) for kb in range(k_blks) for q in range(M_q)], 18)
    write_hex(os.path.join(out_dir, "fa_pref_k.hex"),
              [pack_pkt72(K_c[kv*16 + l, kb], K_s[kv*16 + l, kb])
               for kv in range(num_kv) for kb in range(k_blks) for l in range(16)], 18)
    write_hex(os.path.join(out_dir, "fa_pref_v.hex"),
              [pack_pkt72(V_c[dv*16 + l, kv], V_s[dv*16 + l, kv])
               for kv in range(num_kv) for dv in range(num_dv) for l in range(16)], 18)
    write_hex(os.path.join(out_dir, "fa_pref_o_gold.hex"),
              [int(O_pref[q, d]) for q in range(M_q) for d in range(d_h)], 4)
    # 72-bit Log8-FP4 packets after u_slq_encoder [C1]: [dv][q] -> 4*16 = 64 pkts
    pref_o_fp4 = [slq_encode_16_bitexact(O_pref[q, dv*16:(dv+1)*16])
                  for dv in range(num_dv) for q in range(M_q)]
    write_hex(os.path.join(out_dir, "fa_pref_o_fp4_gold.hex"), pref_o_fp4, 18)

    # -------------------------------------------------------------------------
    # SUITE 2: Decode FlashAttention (M_q=1, N_KV=64, d_h=64, Full Mask=0xFFFF)
    # -------------------------------------------------------------------------
    Q_dec_c = Q_c[0:1, :, :]
    Q_dec_s = Q_s[0:1, :]
    O_dec, _, _, _ = run_flash_attention_bitexact(
        Q_dec_c, Q_dec_s, K_c, K_s, V_c, V_s, last_kv_mask=0xFFFF
    )
    write_hex(os.path.join(out_dir, "fa_dec_q.hex"),
              [pack_pkt72(Q_dec_c[0, kb], Q_dec_s[0, kb]) for kb in range(k_blks)], 18)
    write_hex(os.path.join(out_dir, "fa_dec_o_gold.hex"),
              [int(O_dec[0, d]) for d in range(d_h)], 4)
    dec_o_fp4 = [slq_encode_16_bitexact(O_dec[0, dv*16:(dv+1)*16]) for dv in range(num_dv)]
    write_hex(os.path.join(out_dir, "fa_dec_o_fp4_gold.hex"), dec_o_fp4, 18)

    print(f"[OK] Generated FlashAttention vectors (FP16 + SLQ Log8-FP4) in {out_dir}")
    print(f"     Prefill SLQ pkt[dv=0,q=0] = 0x{pref_o_fp4[0]:018x}")
    print(f"     Decode  SLQ pkt[dv=0,q=0] = 0x{dec_o_fp4[0]:018x}")
