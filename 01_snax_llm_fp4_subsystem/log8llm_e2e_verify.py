#!/usr/bin/env python3
"""
End-to-End Llama-3 Transformer Layer Verification:
  RTL (log8llm_top.sv via Verilator, 100% Async DMA)
    vs. eval_edge_llm.py Quantized Model (log8_fp4_exactw_expfree)
    vs. Exact FP16 Reference (PyTorch / NumPy FP16 LlamaDecoderLayer)

Layer Config:
  M = 16 tokens, N_KV = 32 (16 prior KV-cache + 16 current),
  d_model = 64, d_ff = 128, H_q = 2, H_kv = 1 (GQA 2:1), d_h = 32 (Auto-dv = 2)
  Valid key mask: kv=0 -> 0xFFFF (16 keys), kv=1 -> 0x0FFF (12 keys) => 28 valid keys.

Usage:
  1) Generate DRAM hex image & reference tensors:
       python log8llm_e2e_verify.py --gen
  2) After running Verilator (./run.sh -f filelist_log8llm_e2e_verify.f):
       python log8llm_e2e_verify.py --compare
"""
import argparse
import math
import os
import numpy as np

# Dimensions
M       = 16
D_MODEL = 64
D_FF    = 128
H_Q     = 2
H_KV    = 1
D_H     = 32
N_PAST  = 16
N_KV    = N_PAST + M  # 32

# Constants matching RTL & 02_eval_llm_edge/quantizers.py
E2M1_LEVELS    = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_MIDPOINTS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
CSD_Q5         = np.array([32.0, 35.0, 38.0, 41.0, 46.0, 49.0, 54.0, 59.0], dtype=np.float32)
SCALE_OFFSET   = 140
SLQ_TH         = [2, 6, 10, 14, 18, 24, 36]
SM_TH_Q16      = [17238.0, 50961.0, 82774.0, 116497.0, 148310.0, 196608.0, 300480.0]

# DRAM Memory Map (128 KB, byte-addressed)
DRAM_SIZE     = 131072
DRAM_X_IN     = 0x00000  # 16x64 FP16 tile-major = 64 vecs * 36B = 2,304 B
DRAM_GAMMA1   = 0x01000  # 64 FP16 = 4 vecs * 36B = 144 B
DRAM_GAMMA2   = 0x01200  # 64 FP16 = 4 vecs * 36B = 144 B
DRAM_ROPE_Q   = 0x02000  # 16x64 FP16 tile-major = 64 vecs * 36B = 2,304 B
DRAM_ROPE_K   = 0x03000  # 16x32 FP16 tile-major = 32 vecs * 36B = 1,152 B
DRAM_K_PAST   = 0x04000  # 16x32 Log8-FP4 = 32 pkts * 9B = 288 B
DRAM_V_PAST   = 0x04400  # 16x32 Log8-FP4 (transposed) = 32 pkts * 9B = 288 B

DRAM_WQ       = 0x05000  # 64x64 Log8-FP4 (4 nt * 4 kb * 16 lanes = 256 pkts = 2,304 B)
DRAM_WK       = 0x06000  # 64x32 Log8-FP4 (2 nt * 4 kb * 16 lanes = 128 pkts = 1,152 B)
DRAM_WV       = 0x06800  # 64x32 Log8-FP4 (2 nt * 4 kb * 16 lanes = 128 pkts = 1,152 B)
DRAM_WO       = 0x07000  # 64x64 Log8-FP4 (256 pkts = 2,304 B)
DRAM_WUP      = 0x08000  # 64x128 Log8-FP4 (8 nt * 4 kb * 16 lanes = 512 pkts = 4,608 B)
DRAM_WGATE    = 0x0A000  # 64x128 Log8-FP4 (512 pkts = 4,608 B)
DRAM_WDOWN    = 0x0C000  # 128x64 Log8-FP4 (4 nt * 8 kb * 16 lanes = 512 pkts = 4,608 B)

# Output & Checkpoint Dump Regions in DRAM
DRAM_Y_OUT    = 0x10000  # Final Layer Output Y_out (16x64 FP16 tile-major = 2,304 B)
DRAM_H1_OUT   = 0x11000  # Checkpoint H1 after O_proj + Residual 1 (16x64 FP16 = 2,304 B)
DRAM_O_ATTN   = 0x12000  # Checkpoint O_attn after FlashAttn + SLQ (64 pkts = 576 B)


# =============================================================================
# 1. Quantizers (Bit-Exact match to 02_eval_llm_edge/quantizers.py & RTL)
# =============================================================================
def decode_log8_scale(scale_int8: np.ndarray, use_csd: bool = True) -> np.ndarray:
    s = scale_int8.astype(np.int32)
    if use_csd:
        q = np.floor(s / 8.0).astype(np.float32)
        r = s & 7
        return np.power(2.0, q) * (CSD_Q5[r] / 32.0)
    return np.power(2.0, s.astype(np.float32) / 8.0)


def quantize_log8_fp4_slq(x: np.ndarray, use_csd: bool = True):
    """Bit-exact slq_encoder.sv (blocks of 16 along last dim)."""
    orig_shape = x.shape
    blk = x.reshape(-1, 16).astype(np.float16)
    bits = blk.view(np.uint16).astype(np.int32)
    sign_bit = (bits >> 15) & 1
    exp_fp16 = (bits >> 10) & 0x1F
    man_top3 = (bits >> 7) & 0x7

    mu = (exp_fp16 << 3) | man_top3
    mu = np.where(exp_fp16 == 0, 0, mu)
    mu = np.where(exp_fp16 == 31, 247, mu)
    mu_max = mu.max(axis=-1, keepdims=True)
    scale_sat = np.clip(mu_max - SCALE_OFFSET, -128, 127)
    scale_sat = np.where(mu_max == 0, 0, scale_sat).astype(np.int8)

    diff = mu_max - mu
    mag_idx = np.zeros_like(diff)
    for idx, th in zip([1, 2, 3, 4, 5, 6, 7], reversed(SLQ_TH)):
        mag_idx = np.where(diff <= th, idx, mag_idx)
    zero_elem = (mu == 0) | (mu_max == 0)
    mag_idx = np.where(zero_elem, 0, mag_idx)
    sign_bit = np.where(mag_idx == 0, 0, sign_bit)

    codes = ((sign_bit << 3) | mag_idx).astype(np.uint8)
    deq = np.where(sign_bit == 1, -1.0, 1.0) * E2M1_LEVELS[mag_idx] * decode_log8_scale(scale_sat, use_csd)
    return deq.reshape(orig_shape).astype(np.float32), codes, scale_sat.reshape(-1)


def quantize_log8_fp4_exact(x: np.ndarray, use_csd: bool = True):
    """Exact-Log8 offline packer (02_eval_llm_edge/quantizers.py quantize_log8_fp4_exact_csd)."""
    orig_shape = x.shape
    blk = x.reshape(-1, 16).astype(np.float32)
    max_abs = np.abs(blk).max(axis=-1, keepdims=True)
    zero_blk = max_abs == 0.0
    safe_max = np.maximum(max_abs, 1e-30)

    scale_sat = np.clip(np.round(8.0 * np.log2(safe_max / 6.0)), -128, 127)
    scale_sat = np.where(zero_blk, 0, scale_sat).astype(np.int8)

    scale_val = decode_log8_scale(scale_sat, use_csd=use_csd)
    safe_scale = np.where(zero_blk, 1.0, scale_val)
    normed = blk / safe_scale
    sign_bit = (normed < 0).astype(np.int32)
    mag_idx = np.searchsorted(E2M1_MIDPOINTS, np.abs(normed), side="right")
    # Match torch.bucketize(right=False) -> side="left"
    mag_idx = np.searchsorted(E2M1_MIDPOINTS, np.abs(normed), side="left")
    mag_idx = np.where(zero_blk, 0, mag_idx)
    sign_bit = np.where(mag_idx == 0, 0, sign_bit)

    codes = ((sign_bit << 3) | mag_idx).astype(np.uint8)
    deq = np.where(sign_bit == 1, -1.0, 1.0) * E2M1_LEVELS[mag_idx] * scale_val
    deq = np.where(zero_blk, 0.0, deq)
    return deq.reshape(orig_shape).astype(np.float32), codes, scale_sat.reshape(-1)


def exp_free_softmax_requantizer_np(scores: np.ndarray, valid_mask: np.ndarray, already_log2: bool = False):
    """Exact match to 02_eval_llm_edge/quantizers.py exp_free_softmax_requantizer."""
    s = scores.astype(np.float32)
    if not already_log2:
        s = s * (1.0 / math.log(2.0))
    s_q16 = np.clip(np.round(s * 65536.0), -2147483648.0, 2147483647.0)
    k_len = s_q16.shape[-1]
    s_blk = s_q16.reshape(*s_q16.shape[:-1], -1, 16)
    m_blk = valid_mask.reshape(*valid_mask.shape[:-1], -1, 16)
    s_masked = np.where(m_blk, s_blk, -2147483648.0)

    blk_max = s_masked.max(axis=-1, keepdims=True)
    row_max = blk_max.max(axis=-2, keepdims=True)
    score_dist = blk_max - s_masked

    mag_idx = np.zeros_like(score_dist, dtype=np.int32)
    for idx, th in zip([1, 2, 3, 4, 5, 6, 7], reversed(SM_TH_Q16)):
        mag_idx = np.where(score_dist <= th, idx, mag_idx)
    mag_idx = np.where(m_blk, mag_idx, 0)

    code_val = E2M1_LEVELS[mag_idx]
    p_blk = np.clip(np.floor((blk_max - row_max + 4096.0) / 8192.0) - 21.0, -128.0, 127.0).astype(np.int32)
    s_blk_val = decode_log8_scale(p_blk, use_csd=True)

    p_unnorm = np.where(m_blk, code_val * s_blk_val, 0.0).reshape(*s.shape[:-1], k_len)
    l_sum = np.maximum(p_unnorm.sum(axis=-1, keepdims=True), 1e-12)
    return (p_unnorm / l_sum).astype(np.float32)


# =============================================================================
# 2. Transformer Layer Forward (FP16 Ref & eval_edge_llm Quantized Ref)
# =============================================================================
def rmsnorm_fp16(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    xf = x.astype(np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return ((xf / rms) * gamma.astype(np.float32)).astype(np.float16).astype(np.float32)


def rope_apply(x: np.ndarray, cos_sin: np.ndarray) -> np.ndarray:
    """Interleaved even/odd RoPE matching snax_llm_sfu_opt_pipe.sv."""
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    c  = cos_sin[..., 0::2]
    s  = cos_sin[..., 1::2]
    out = np.empty_like(x, dtype=np.float32)
    out[..., 0::2] = xe * c - xo * s
    out[..., 1::2] = xe * s + xo * c
    return out.astype(np.float16).astype(np.float32)


def silu_fp32(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def run_layer_reference(weights: dict, X_in: np.ndarray, K_past: np.ndarray, V_past: np.ndarray,
                        valid_mask: np.ndarray, mode: str = "fp16"):
    """
    mode:
      - 'fp16'         : Exact PyTorch/NumPy FP16 Llama-3 Layer
      - 'quant_eval'   : 02_eval_llm_edge.py log8_fp4_exactw_expfree (unfolded)
      - 'quant_folded' : 02_eval_llm_edge.py log8_fp4_exactw_expfree + W_Q folding (matches RTL!)
    """
    is_quant  = (mode != "fp16")
    is_folded = (mode == "quant_folded")
    c_attn    = (1.0 / math.log(2.0)) / math.sqrt(D_H)  # log2(e) / sqrt(32)

    def q_act(a):
        return quantize_log8_fp4_slq(a, use_csd=True)[0] if is_quant else a.astype(np.float16).astype(np.float32)

    def q_wt(w):
        return quantize_log8_fp4_exact(w, use_csd=True)[0] if is_quant else w.astype(np.float16).astype(np.float32)

    # 1. Input RMSNorm
    x_norm = rmsnorm_fp16(X_in, weights["gamma1"])
    x_norm_q = q_act(x_norm)

    # 2. Q / K / V Projections
    W_Q_eff = weights["W_Q"] * c_attn if is_folded else weights["W_Q"]
    Q_lin = (x_norm_q @ q_wt(W_Q_eff).T).astype(np.float16).astype(np.float32)
    K_lin = (x_norm_q @ q_wt(weights["W_K"]).T).astype(np.float16).astype(np.float32)
    V_lin = (x_norm_q @ q_wt(weights["W_V"]).T).astype(np.float16).astype(np.float32)

    # 3. RoPE (Q & K) -> SLQ [C1]; V -> V_trans -> SLQ [C1]
    Q_rope = q_act(rope_apply(Q_lin, weights["rope_q"]))          # [M, H_Q*D_H]
    K_cur  = q_act(rope_apply(K_lin, weights["rope_k"]))          # [M, H_KV*D_H]
    if is_quant:
        # V transposed along token axis M=16 (matching u_v_trans + eval_edge_llm v_transpose=True)
        V_cur = quantize_log8_fp4_slq(V_lin.T, use_csd=True)[0].T
    else:
        V_cur = V_lin

    # Concatenate KV-cache (N_PAST=16 + M=16 = 32)
    K_all = np.concatenate([K_past, K_cur], axis=0)  # [32, D_H]
    V_all = np.concatenate([V_past, V_cur], axis=0)  # [32, D_H]

    # 4. GQA FlashAttention (H_Q=2 sharing H_KV=1)
    O_heads = []
    for h in range(H_Q):
        qh = Q_rope[:, h*D_H:(h+1)*D_H]  # [16, 32]
        if is_folded:
            scores = qh @ K_all.T        # already scaled by log2(e)/sqrt(d_h)!
        else:
            scores = (qh @ K_all.T) / math.sqrt(D_H)

        if is_quant:
            P = exp_free_softmax_requantizer_np(scores, valid_mask, already_log2=is_folded)
        else:
            s_m = np.where(valid_mask, scores, -1e9)
            s_m = s_m - s_m.max(axis=-1, keepdims=True)
            e = np.where(valid_mask, np.exp(s_m), 0.0)
            P = e / e.sum(axis=-1, keepdims=True)

        oh = (P @ V_all).astype(np.float16).astype(np.float32)
        O_heads.append(q_act(oh))
    O_attn = np.concatenate(O_heads, axis=-1)  # [16, 64]

    # 5. O_proj + Residual 1
    H1 = ((O_attn @ q_wt(weights["W_O"]).T).astype(np.float16).astype(np.float32) + X_in).astype(np.float16).astype(np.float32)

    # 6. Post-Attn RMSNorm -> SLQ [C1]
    h1_norm = q_act(rmsnorm_fp16(H1, weights["gamma2"]))

    # 7. SwiGLU FFN: Up_proj -> FP16; Gate_proj + SwiGLU -> SLQ [C1]
    up   = (h1_norm @ q_wt(weights["W_up"]).T).astype(np.float16).astype(np.float32)
    gate = (h1_norm @ q_wt(weights["W_gate"]).T).astype(np.float16).astype(np.float32)
    ffn_mid = q_act((silu_fp32(gate) * up).astype(np.float16).astype(np.float32))

    # 8. Down_proj + Residual 2 -> FP16 Y_out
    Y_out = ((ffn_mid @ q_wt(weights["W_down"]).T).astype(np.float16).astype(np.float32) + H1).astype(np.float16).astype(np.float32)

    return {"O_attn": O_attn, "H1": H1, "Y_out": Y_out}


# =============================================================================
# 3. DRAM Byte-Packing Helpers (72-bit TCDM word = 9 Bytes in DRAM)
# =============================================================================
def pack_pkt72(codes_16: np.ndarray, scale_i8: int) -> bytes:
    """Pack 16 x 4-bit codes (64b) + 1 x int8 scale (8b) = 72b (9 bytes LE)."""
    val = 0
    for i in range(16):
        val |= (int(codes_16[i]) & 0xF) << (4 * i)
    val |= (int(scale_i8) & 0xFF) << 64
    return val.to_bytes(9, byteorder="little")


def write_fp16_vecs_tile_major(dram: bytearray, base: int, mat: np.ndarray):
    """
    Pack [M=16, D] FP16 matrix in tile-major [nt=0..D/16-1, m=0..15] order.
    Each 16-FP16 vector = 4 TCDM words x 9B = 36B ({8'h00, 4xFP16}).
    """
    m_len, d_len = mat.shape
    off = base
    for nt in range(d_len // 16):
        for m in range(m_len):
            vec16 = mat[m, nt*16:(nt+1)*16].astype(np.float16).view(np.uint16)
            for w in range(4):
                w64 = (int(vec16[4*w+0])
                       | (int(vec16[4*w+1]) << 16)
                       | (int(vec16[4*w+2]) << 32)
                       | (int(vec16[4*w+3]) << 48))
                dram[off:off+9] = w64.to_bytes(9, byteorder="little")
                off += 9


def read_fp16_vecs_tile_major(dram: bytes, base: int, m_len: int, d_len: int) -> np.ndarray:
    out = np.zeros((m_len, d_len), dtype=np.float32)
    off = base
    for nt in range(d_len // 16):
        for m in range(m_len):
            u16 = np.zeros(16, dtype=np.uint16)
            for w in range(4):
                w72 = int.from_bytes(dram[off:off+9], byteorder="little")
                off += 9
                for j in range(4):
                    u16[4*w + j] = (w72 >> (16 * j)) & 0xFFFF
            out[m, nt*16:(nt+1)*16] = u16.view(np.float16).astype(np.float32)
    return out


def read_log8_pkts_tile_major(dram: bytes, base: int, m_len: int, d_len: int) -> np.ndarray:
    out = np.zeros((m_len, d_len), dtype=np.float32)
    off = base
    for nt in range(d_len // 16):
        for m in range(m_len):
            w72 = int.from_bytes(dram[off:off+9], byteorder="little")
            off += 9
            s_i8 = (w72 >> 64) & 0xFF
            if s_i8 >= 128:
                s_i8 -= 256
            scale_val = decode_log8_scale(np.array([s_i8], dtype=np.int8), use_csd=True)[0]
            for j in range(16):
                c = (w72 >> (4 * j)) & 0xF
                sgn = -1.0 if (c & 8) else 1.0
                out[m, nt*16 + j] = sgn * E2M1_LEVELS[c & 7] * scale_val
    return out


def write_fp16_1d(dram: bytearray, base: int, vec: np.ndarray):
    """Pack 1D FP16 vector [D] as D/16 x 36B."""
    off = base
    for blk in range(len(vec) // 16):
        vec16 = vec[blk*16:(blk+1)*16].astype(np.float16).view(np.uint16)
        for w in range(4):
            w64 = (int(vec16[4*w+0])
                   | (int(vec16[4*w+1]) << 16)
                   | (int(vec16[4*w+2]) << 32)
                   | (int(vec16[4*w+3]) << 48))
            dram[off:off+9] = w64.to_bytes(9, byteorder="little")
            off += 9


def write_weight_matrix(dram: bytearray, base: int, W_out_in: np.ndarray):
    """
    Pack Weight matrix W [N_out, K_in] using Exact-Log8 into tile order:
      for nt in 0..N/16-1:
        for kb in 0..K/16-1:
          for lane in 0..15:  packet of W[nt*16 + lane, kb*16 : (kb+1)*16]
    Matches u_wt_streamer (nt_stride = k_blks * 0x100, k_stride = 0x100, 16 banks/k).
    """
    n_out, k_in = W_out_in.shape
    _, codes, scales = quantize_log8_fp4_exact(W_out_in, use_csd=True)
    # codes: [N_out * (K_in/16), 16], scales: [N_out * (K_in/16)]
    k_blks = k_in // 16
    codes  = codes.reshape(n_out, k_blks, 16)
    scales = scales.reshape(n_out, k_blks)
    off = base
    for nt in range(n_out // 16):
        for kb in range(k_blks):
            for lane in range(16):
                dram[off:off+9] = pack_pkt72(codes[nt*16 + lane, kb], scales[nt*16 + lane, kb])
                off += 9


def write_kv_past(dram: bytearray, base_k: int, base_v: int, K_past: np.ndarray, V_past: np.ndarray):
    """
    Pack K_past [16, 32] (along d_h) and V_past [16, 32] (transposed along N_KV=16).
    """
    _, k_codes, k_scales = quantize_log8_fp4_slq(K_past, use_csd=True)
    k_codes  = k_codes.reshape(16, D_H // 16, 16)
    k_scales = k_scales.reshape(16, D_H // 16)
    off = base_k
    for kb in range(D_H // 16):
        for lane in range(16):
            dram[off:off+9] = pack_pkt72(k_codes[lane, kb], k_scales[lane, kb])
            off += 9

    # V_past transposed: [D_H=32, 16] -> 2 dv tiles of 16 channels x 16 tokens
    _, v_codes, v_scales = quantize_log8_fp4_slq(V_past.T, use_csd=True)
    v_codes  = v_codes.reshape(D_H, 16)
    v_scales = v_scales.reshape(D_H)
    off = base_v
    for dv in range(D_H // 16):
        for lane in range(16):
            dram[off:off+9] = pack_pkt72(v_codes[dv*16 + lane], v_scales[dv*16 + lane])
            off += 9


# =============================================================================
# 4. Metrics & Main CLI
# =============================================================================
def report_metrics(label: str, a: np.ndarray, b: np.ndarray):
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    err = af - bf
    sig_pow = float(np.mean(bf ** 2))
    err_pow = float(np.mean(err ** 2))
    sqnr = 10.0 * math.log10(sig_pow / (err_pow + 1e-18))
    rel_l1 = float(np.mean(np.abs(err)) / (np.mean(np.abs(bf)) + 1e-12))
    max_abs = float(np.max(np.abs(err)))
    print(f"  {label:<38s} | CosSim={cos:.6f} | SQNR={sqnr:6.2f} dB | RelL1={rel_l1*100:5.2f}% | MaxErr={max_abs:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", action="store_true", help="Generate DRAM hex + PyTorch/NumPy references")
    parser.add_argument("--compare", action="store_true", help="Compare Verilator RTL DRAM dump vs references")
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_vecs")
    os.makedirs(out_dir, exist_ok=True)
    ref_path  = os.path.join(out_dir, "e2e_refs.npz")
    init_path = os.path.join(out_dir, "e2e_dram_init.hex")
    dump_path = os.path.join(out_dir, "e2e_rtl_dram_dump.hex")

    if args.gen:
        rng = np.random.default_rng(2026)
        # Realistic Llama-3 weight & activation distributions (Xavier-scaled + RMSNorm gamma ~1.0)
        X_in   = (rng.standard_normal((M, D_MODEL)) * 0.6).astype(np.float16).astype(np.float32)
        K_past = (rng.standard_normal((N_PAST, D_H)) * 0.5).astype(np.float16).astype(np.float32)
        V_past = (rng.standard_normal((N_PAST, D_H)) * 0.5).astype(np.float16).astype(np.float32)

        # Quantize K_past & V_past as stored in KV-cache (so FP16 vs Quant compare identical cache)
        K_past_q = quantize_log8_fp4_slq(K_past, use_csd=True)[0]
        V_past_q = quantize_log8_fp4_slq(V_past.T, use_csd=True)[0].T

        # RoPE cos/sin pairs (interleaved [cos0, sin0, cos1, sin1, ...])
        pos = np.arange(N_PAST, N_PAST + M, dtype=np.float32)[:, None]
        inv_freq = 1.0 / (10000.0 ** (np.arange(0, D_H, 2, dtype=np.float32) / D_H))
        ang = pos * inv_freq[None, :]
        rope_1h = np.empty((M, D_H), dtype=np.float32)
        rope_1h[:, 0::2] = np.cos(ang)
        rope_1h[:, 1::2] = np.sin(ang)
        rope_1h = rope_1h.astype(np.float16).astype(np.float32)
        rope_q  = np.concatenate([rope_1h, rope_1h], axis=-1)  # H_Q = 2
        rope_k  = rope_1h                                      # H_KV = 1

        weights = {
            "gamma1": (1.0 + 0.1 * rng.standard_normal(D_MODEL)).astype(np.float16).astype(np.float32),
            "gamma2": (1.0 + 0.1 * rng.standard_normal(D_MODEL)).astype(np.float16).astype(np.float32),
            "rope_q": rope_q,
            "rope_k": rope_k,
            "W_Q":    (rng.standard_normal((H_Q * D_H,  D_MODEL)) / math.sqrt(D_MODEL)).astype(np.float32),
            "W_K":    (rng.standard_normal((H_KV * D_H, D_MODEL)) / math.sqrt(D_MODEL)).astype(np.float32),
            "W_V":    (rng.standard_normal((H_KV * D_H, D_MODEL)) / math.sqrt(D_MODEL)).astype(np.float32),
            "W_O":    (rng.standard_normal((D_MODEL, H_Q * D_H))  / math.sqrt(D_MODEL)).astype(np.float32),
            "W_up":   (rng.standard_normal((D_FF, D_MODEL))       / math.sqrt(D_MODEL)).astype(np.float32),
            "W_gate": (rng.standard_normal((D_FF, D_MODEL))       / math.sqrt(D_MODEL)).astype(np.float32),
            "W_down": (rng.standard_normal((D_MODEL, D_FF))       / math.sqrt(D_FF)).astype(np.float32),
        }

        # Valid key mask: kv=0 all 16 valid (0xFFFF), kv=1 first 12 valid (0x0FFF)
        valid_mask = np.zeros((M, N_KV), dtype=bool)
        valid_mask[:, :28] = True

        ref_fp16   = run_layer_reference(weights, X_in, K_past_q, V_past_q, valid_mask, mode="fp16")
        ref_qeval  = run_layer_reference(weights, X_in, K_past_q, V_past_q, valid_mask, mode="quant_eval")
        ref_qfold  = run_layer_reference(weights, X_in, K_past_q, V_past_q, valid_mask, mode="quant_folded")

        # Pack DRAM image (fold c_attn = log2(e)/sqrt(d_h) into W_Q offline!)
        c_attn = (1.0 / math.log(2.0)) / math.sqrt(D_H)
        dram = bytearray(DRAM_SIZE)
        write_fp16_vecs_tile_major(dram, DRAM_X_IN,   X_in)
        write_fp16_1d             (dram, DRAM_GAMMA1, weights["gamma1"])
        write_fp16_1d             (dram, DRAM_GAMMA2, weights["gamma2"])
        write_fp16_vecs_tile_major(dram, DRAM_ROPE_Q, rope_q)
        write_fp16_vecs_tile_major(dram, DRAM_ROPE_K, rope_k)
        write_kv_past             (dram, DRAM_K_PAST, DRAM_V_PAST, K_past, V_past)

        write_weight_matrix(dram, DRAM_WQ,    weights["W_Q"] * c_attn)
        write_weight_matrix(dram, DRAM_WK,    weights["W_K"])
        write_weight_matrix(dram, DRAM_WV,    weights["W_V"])
        write_weight_matrix(dram, DRAM_WO,    weights["W_O"])
        write_weight_matrix(dram, DRAM_WUP,   weights["W_up"])
        write_weight_matrix(dram, DRAM_WGATE, weights["W_gate"])
        write_weight_matrix(dram, DRAM_WDOWN, weights["W_down"])

        with open(init_path, "w") as f:
            for b in dram:
                f.write(f"{b:02x}\n")

        np.savez(
            ref_path,
            fp16_O=ref_fp16["O_attn"],   fp16_H1=ref_fp16["H1"],   fp16_Y=ref_fp16["Y_out"],
            qeval_O=ref_qeval["O_attn"], qeval_H1=ref_qeval["H1"], qeval_Y=ref_qeval["Y_out"],
            qfold_O=ref_qfold["O_attn"], qfold_H1=ref_qfold["H1"], qfold_Y=ref_qfold["Y_out"],
        )
        print(f"[GEN] Wrote {init_path} ({DRAM_SIZE} B) and {ref_path}")
        print("\n--- Software Sanity: W_Q Folding Impact (quant_folded vs quant_eval) ---")
        report_metrics("O_attn (Folded vs Unfolded Quant)", ref_qfold["O_attn"], ref_qeval["O_attn"])
        report_metrics("Y_out  (Folded vs Unfolded Quant)", ref_qfold["Y_out"],  ref_qeval["Y_out"])
        report_metrics("Y_out  (Quant Eval vs FP16 Ref)",   ref_qeval["Y_out"],  ref_fp16["Y_out"])

    if args.compare:
        refs = np.load(ref_path)
        with open(dump_path, "r") as f:
            dram_bytes = bytes(int(line.strip(), 16) for line in f if line.strip())

        rtl_O  = read_log8_pkts_tile_major(dram_bytes, DRAM_O_ATTN, M, D_MODEL)
        rtl_H1 = read_fp16_vecs_tile_major(dram_bytes, DRAM_H1_OUT, M, D_MODEL)
        rtl_Y  = read_fp16_vecs_tile_major(dram_bytes, DRAM_Y_OUT,  M, D_MODEL)

        print("\n============================================================================================")
        print("  END-TO-END TRANSFORMER LAYER VERIFICATION: RTL (Verilator) vs PyTorch Quant vs PyTorch FP16")
        print("  Config: M=16, N_KV=32 (2 blks, mask 0x0FFF), d_model=64, d_ff=128, H_q=2, H_kv=1, d_h=32")
        print("============================================================================================")
        print("\n[Checkpoint 1] FlashAttention Output O (after Q/K+RoPE, V+V_trans, GQA Auto-dv=2, SLQ [C1]):")
        report_metrics("RTL vs Quant (W_Q Folded)",  rtl_O, refs["qfold_O"])
        report_metrics("RTL vs Quant (eval_edge)",   rtl_O, refs["qeval_O"])
        report_metrics("RTL vs Exact FP16",          rtl_O, refs["fp16_O"])

        print("\n[Checkpoint 2] Post-Attention Hidden State H1 (after Fused O_proj + Residual 1):")
        report_metrics("RTL vs Quant (W_Q Folded)",  rtl_H1, refs["qfold_H1"])
        report_metrics("RTL vs Quant (eval_edge)",   rtl_H1, refs["qeval_H1"])
        report_metrics("RTL vs Exact FP16",          rtl_H1, refs["fp16_H1"])

        print("\n[Checkpoint 3] Final Transformer Layer Output Y_out (after RMSNorm2 + SwiGLU + Down + Res2):")
        report_metrics("RTL vs Quant (W_Q Folded)",  rtl_Y, refs["qfold_Y"])
        report_metrics("RTL vs Quant (eval_edge)",   rtl_Y, refs["qeval_Y"])
        report_metrics("RTL vs Exact FP16",          rtl_Y, refs["fp16_Y"])
        report_metrics("Quant (eval_edge) vs FP16",  refs["qeval_Y"], refs["fp16_Y"])
        print("============================================================================================\n")


if __name__ == "__main__":
    main()
