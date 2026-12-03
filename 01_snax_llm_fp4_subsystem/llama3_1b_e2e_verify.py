#!/usr/bin/env python3
"""
Real Pretrained NousResearch/Llama-3.2-1B (Layer 0, Full Scale 2048/8192, GQA 4:1)
End-to-End Verification:
  Verilator RTL (log8llm_top.sv, 100% Async DMA, binary DRAM image)
    vs. 02_eval_llm_edge Quantized Model (log8_fp4_exactw_expfree)
    vs. Exact PyTorch FP16 Llama-3.2-1B
    + Hybrid RTL-in-the-Loop Next-Token Prediction (RTL Layer 0 -> PyTorch Layers 1..15)!

Run inside WSL CUDA env (/home/nguyen/qenv):
  1) Extract real Llama-3.2-1B Layer 0 & pack 40 MB binary DRAM image:
       /home/nguyen/qenv/bin/python llama3_1b_e2e_verify.py --gen
  2) Run Verilator RTL (tb_log8llm_llama3_1b.sv) -> dumps RTL DRAM output binary
  3) Compare RTL vs PyTorch Quant vs PyTorch FP16 + Top-5 Next-Token Prediction:
       /home/nguyen/qenv/bin/python llama3_1b_e2e_verify.py --compare
"""
import argparse
import math
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Import bit-exact quantizers from 02_eval_llm_edge/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "02_eval_llm_edge"))
from quantizers import (
    quantize_log8_fp4_csd,
    quantize_log8_fp4_exact_csd,
    exp_free_softmax_requantizer,
    E2M1_LEVELS,
    E2M1_MIDPOINTS,
    CSD_Q5,
)

# Real Llama-3.2-1B Architecture Constants
MODEL_ID = "NousResearch/Llama-3.2-1B"
D_MODEL  = 2048
D_FF     = 8192
H_Q      = 32
H_KV     = 8
D_H      = 64
D_KV     = H_KV * D_H  # 512
N_KV     = 32          # 2 KV-blocks of 16 tokens (real prompt tokens 0..31; Decode token #31!)

# 40 MB Binary DRAM Memory Map (64-byte aligned bases)
DRAM_SIZE    = 40 * 1024 * 1024  # 41,943,040 B
DRAM_X_IN    = 0x0000_0000  # 2048 FP16 = 128 vecs * 36B = 4,608 B
DRAM_GAMMA1  = 0x0000_2000  # 2048 FP16 = 4,608 B
DRAM_GAMMA2  = 0x0000_4000  # 2048 FP16 = 4,608 B
DRAM_ROPE_Q  = 0x0000_6000  # 2048 FP16 = 4,608 B
DRAM_ROPE_K  = 0x0000_8000  # 512  FP16 = 1,152 B
DRAM_K_CACHE = 0x0001_0000  # 8 kv_heads * 2 kv_blks * 576 B = 9,216 B
DRAM_V_CACHE = 0x0002_0000  # 8 kv_heads * 2 kv_blks * 576 B = 9,216 B

DRAM_WQ      = 0x0010_0000  # 2048x2048 = 2,359,296 B
DRAM_WK      = 0x0038_0000  # 512x2048  =   589,824 B
DRAM_WV      = 0x0044_0000  # 512x2048  =   589,824 B
DRAM_WO      = 0x0050_0000  # 2048x2048 = 2,359,296 B
DRAM_WUP     = 0x0080_0000  # 8192x2048 = 9,437,184 B
DRAM_WGATE   = 0x0118_0000  # 8192x2048 = 9,437,184 B
DRAM_WDOWN   = 0x01B0_0000  # 2048x8192 = 9,437,184 B

# Output Checkpoints in DRAM (written by RTL via DMA Write)
DRAM_OUT_BASE = 0x0250_0000
DRAM_Y_OUT    = 0x0250_0000  # Final Layer 0 Y_out (2048 FP16 = 4,608 B)
DRAM_H1_OUT   = 0x0250_2000  # Checkpoint H1 after O_proj + Res1 (2048 FP16 = 4,608 B)
DRAM_O_ATTN   = 0x0250_4000  # Checkpoint O_attn after GQA FlashAttn + SLQ (128 pkts = 1,152 B)
DRAM_Q_OUT    = 0x0250_5000  # Checkpoint Q after Q_proj + RoPE + SLQ (128 pkts = 1,152 B)
DRAM_K_OUT    = 0x0250_6000  # Checkpoint K_cur after K_proj + RoPE + SLQ (32 pkts = 288 B)
DRAM_V_OUT    = 0x0250_7000  # Checkpoint V_cur after V_proj FP16 (32 vecs = 1,152 B)
DRAM_OUT_SIZE = 0x0001_0000  # 64 KB output dump window

PROMPT_TEXT = (
    "In computer architecture, a neural processing unit accelerates large language models "
    "by executing matrix multiplications and attention layers efficiently on low-power edge devices. "
    "The capital of France is"
)

# Half-split [0..31, 32..63] -> Interleaved [0, 32, 1, 33, ..., 31, 63] for u_sfu SFU_ROPE
ROPE_PERM_64 = np.empty(D_H, dtype=np.int64)
ROPE_PERM_64[0::2] = np.arange(0, D_H // 2)
ROPE_PERM_64[1::2] = np.arange(D_H // 2, D_H)


def permute_heads_rows(W: np.ndarray, num_heads: int) -> np.ndarray:
    """Permute output rows within each head_dim=64 from half-split to interleaved."""
    W_h = W.reshape(num_heads, D_H, -1)
    return W_h[:, ROPE_PERM_64, :].reshape(num_heads * D_H, -1)


def permute_heads_last(X: np.ndarray, num_heads: int) -> np.ndarray:
    """Permute last dim within each head_dim=64 from half-split to interleaved."""
    orig = X.shape
    X_h = X.reshape(*orig[:-1], num_heads, D_H)
    return X_h[..., ROPE_PERM_64].reshape(orig)


# =============================================================================
# Vectorized Fast 72-bit Binary Packers (NumPy, < 0.2s for 34 MB!)
# =============================================================================
def pack_pkts72_fast(codes_u8: np.ndarray, scales_i8: np.ndarray) -> bytes:
    """Pack [N_pkts, 16] uint8 4-bit codes + [N_pkts] int8 scales -> N_pkts * 9 bytes."""
    n = codes_u8.shape[0]
    out = np.zeros((n, 9), dtype=np.uint8)
    for b in range(8):
        out[:, b] = (codes_u8[:, 2 * b] & 0xF) | ((codes_u8[:, 2 * b + 1] & 0xF) << 4)
    out[:, 8] = scales_i8.view(np.uint8)
    return out.tobytes()


def quant_exact_pack_weight(W_np: np.ndarray) -> bytes:
    """
    Exact-Log8 offline quantizer + tile-major packer:
      [N_out, K_in] -> for nt in 0..N/16-1: for kb in 0..K/16-1: for lane in 0..15: pkt72
    """
    n_out, k_in = W_np.shape
    k_blks = k_in // 16
    blk = W_np.astype(np.float32).reshape(-1, 16)
    max_abs = np.abs(blk).max(axis=-1, keepdims=True)
    zero_blk = max_abs == 0.0
    safe_max = np.maximum(max_abs, 1e-30)

    scale_sat = np.clip(np.round(8.0 * np.log2(safe_max / 6.0)), -128, 127)
    scale_sat = np.where(zero_blk, 0, scale_sat).astype(np.int8)

    s_i32 = scale_sat.astype(np.int32)
    q = np.floor(s_i32 / 8.0).astype(np.float32)
    r = s_i32 & 7
    csd = CSD_Q5.numpy()[r]
    scale_val = np.power(2.0, q) * (csd / 32.0)
    safe_scale = np.where(zero_blk, 1.0, scale_val)

    normed = blk / safe_scale
    sign_bit = (normed < 0).astype(np.uint8)
    mag_idx = np.searchsorted(E2M1_MIDPOINTS.numpy(), np.abs(normed), side="left").astype(np.uint8)
    mag_idx = np.where(zero_blk, 0, mag_idx).astype(np.uint8)
    sign_bit = np.where(mag_idx == 0, 0, sign_bit).astype(np.uint8)
    codes = ((sign_bit << 3) | mag_idx).astype(np.uint8)

    # Reshape to [n_tiles, 16(lane), k_blks, 16(elem)] -> transpose to [n_tiles, k_blks, 16(lane), 16(elem)]
    n_tiles = n_out // 16
    codes_t  = codes.reshape(n_tiles, 16, k_blks, 16).transpose(0, 2, 1, 3).reshape(-1, 16)
    scales_t = scale_sat.reshape(n_tiles, 16, k_blks).transpose(0, 2, 1).reshape(-1)
    return pack_pkts72_fast(codes_t, scales_t)


def quant_slq_pack_blocks(X_np: np.ndarray) -> bytes:
    """Bit-exact slq_encoder.sv packer for [N_pkts, 16] FP16 blocks."""
    blk = X_np.reshape(-1, 16).astype(np.float16)
    bits = blk.view(np.uint16).astype(np.int32)
    sign_bit = (bits >> 15) & 1
    exp_fp16 = (bits >> 10) & 0x1F
    man_top3 = (bits >> 7) & 0x7

    mu = np.where(exp_fp16 == 0, 0, np.where(exp_fp16 == 31, 247, (exp_fp16 << 3) | man_top3))
    mu_max = mu.max(axis=-1, keepdims=True)
    scale_sat = np.where(mu_max == 0, 0, np.clip(mu_max - 140, -128, 127)).astype(np.int8)

    diff = mu_max - mu
    mag_idx = np.zeros_like(diff)
    for idx, th in zip([1, 2, 3, 4, 5, 6, 7], [36, 24, 18, 14, 10, 6, 2]):
        mag_idx = np.where(diff <= th, idx, mag_idx)
    mag_idx = np.where((mu == 0) | (mu_max == 0), 0, mag_idx)
    sign_bit = np.where(mag_idx == 0, 0, sign_bit)
    codes = ((sign_bit << 3) | mag_idx).astype(np.uint8)
    return pack_pkts72_fast(codes, scale_sat.reshape(-1))


def pack_fp16_1d(vec: np.ndarray) -> bytes:
    """Pack 1D FP16 [D] -> (D/16) * 4 TCDM words * 9B ({8'h00, 4xFP16})."""
    u16 = vec.astype(np.float16).view(np.uint16).reshape(-1, 4)  # [D/4, 4]
    out = np.zeros((u16.shape[0], 9), dtype=np.uint8)
    out[:, :8] = u16.view(np.uint8)
    return out.tobytes()


def read_fp16_1d(buf: bytes, base: int, d_len: int) -> np.ndarray:
    n_words = d_len // 4
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_words * 9, offset=base).reshape(n_words, 9)
    u16 = np.ascontiguousarray(raw[:, :8]).view(np.uint16).reshape(d_len)
    return u16.view(np.float16).astype(np.float32)


def read_log8_1d(buf: bytes, base: int, d_len: int) -> np.ndarray:
    n_pkts = d_len // 16
    raw = np.frombuffer(buf, dtype=np.uint8, count=n_pkts * 9, offset=base).reshape(n_pkts, 9)
    s_i32 = raw[:, 8].view(np.int8).astype(np.int32)
    q = np.floor(s_i32 / 8.0).astype(np.float32)
    r = s_i32 & 7
    scale_val = (np.power(2.0, q) * (CSD_Q5.numpy()[r] / 32.0))[:, None]
    codes = np.empty((n_pkts, 16), dtype=np.uint8)
    for b in range(8):
        codes[:, 2 * b]     = raw[:, b] & 0xF
        codes[:, 2 * b + 1] = (raw[:, b] >> 4) & 0xF
    sgn = np.where((codes & 8) != 0, -1.0, 1.0)
    vals = sgn * E2M1_LEVELS.numpy()[codes & 7] * scale_val
    return vals.reshape(d_len).astype(np.float32)


def report_metrics(label: str, a: np.ndarray, b: np.ndarray):
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    cos = float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))
    err = af - bf
    sqnr = 10.0 * math.log10(float(np.mean(bf ** 2)) / (float(np.mean(err ** 2)) + 1e-18))
    rel_l1 = float(np.mean(np.abs(err)) / (np.mean(np.abs(bf)) + 1e-12))
    max_abs = float(np.max(np.abs(err)))
    print(f"  {label:<40s} | CosSim={cos:.6f} | SQNR={sqnr:6.2f} dB | RelL1={rel_l1*100:5.2f}% | MaxErr={max_abs:.4f}")


# =============================================================================
# PyTorch Quantized Layer 0 (exact 02_eval_llm_edge log8_fp4_exactw_expfree)
# =============================================================================
@torch.no_grad()
def run_pytorch_layer0_quant(layer0, X_all_fp16: torch.Tensor, cos_all: torch.Tensor, sin_all: torch.Tensor,
                             fold_wq: bool = False):
    """Run real Llama-3.2-1B Layer 0 with 02_eval_llm_edge log8_fp4_exactw_expfree."""
    dev = X_all_fp16.device
    eps = layer0.input_layernorm.variance_epsilon
    c_attn = (1.0 / math.log(2.0)) / math.sqrt(D_H)

    def rmsnorm(x, w):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(torch.float16) * w

    def rotate_half(x):
        x1, x2 = x[..., :D_H // 2], x[..., D_H // 2:]
        return torch.cat((-x2, x1), dim=-1)

    # 1. Input RMSNorm -> SLQ [C1]
    xn = quantize_log8_fp4_csd(rmsnorm(X_all_fp16, layer0.input_layernorm.weight))  # [1, 32, 2048]

    # 2. Q/K/V Projections (Exact-Log8 offline weights)
    wq_src = layer0.self_attn.q_proj.weight * (c_attn if fold_wq else 1.0)
    wq_q = quantize_log8_fp4_exact_csd(wq_src)
    wk_q = quantize_log8_fp4_exact_csd(layer0.self_attn.k_proj.weight)
    wv_q = quantize_log8_fp4_exact_csd(layer0.self_attn.v_proj.weight)

    q = F.linear(xn, wq_q).view(1, N_KV, H_Q, D_H).transpose(1, 2)   # [1, 32, 32, 64]
    k = F.linear(xn, wk_q).view(1, N_KV, H_KV, D_H).transpose(1, 2)  # [1, 8, 32, 64]
    v = F.linear(xn, wv_q).view(1, N_KV, H_KV, D_H).transpose(1, 2)  # [1, 8, 32, 64]

    # 3. RoPE + SLQ [C1]; V transposed along N_KV + SLQ [C1]
    c_u = cos_all.unsqueeze(1)
    s_u = sin_all.unsqueeze(1)
    q = quantize_log8_fp4_csd((q * c_u) + (rotate_half(q) * s_u))
    k = quantize_log8_fp4_csd((k * c_u) + (rotate_half(k) * s_u))
    v = quantize_log8_fp4_csd(v.transpose(-2, -1).contiguous()).transpose(-2, -1)

    # 4. GQA FlashAttention (decode token #31 attending to all 32 tokens 0..31)
    q_last = q[:, :, -1:, :]  # [1, 32, 1, 64]
    k_rep  = k.repeat_interleave(H_Q // H_KV, dim=1)
    v_rep  = v.repeat_interleave(H_Q // H_KV, dim=1)
    scores = torch.matmul(q_last.float(), k_rep.float().transpose(-2, -1))
    if not fold_wq:
        scores = scores / math.sqrt(D_H)
        p = exp_free_softmax_requantizer(scores, attn_mask=None, base_scale_mode="log2e")
    else:
        # scores already scaled by log2(e)/sqrt(d_h); pass base_scale_mode by dividing out log2(e)
        p = exp_free_softmax_requantizer(scores * math.log(2.0), attn_mask=None, base_scale_mode="log2e")

    o_last = torch.matmul(p.float(), v_rep.float()).to(torch.float16)  # [1, 32, 1, 64]
    o_last = quantize_log8_fp4_csd(o_last).transpose(1, 2).reshape(1, 1, D_MODEL)

    # 5. O_proj + Residual 1
    wo_q = quantize_log8_fp4_exact_csd(layer0.self_attn.o_proj.weight)
    x_last = X_all_fp16[:, -1:, :]
    h1 = (F.linear(o_last, wo_q) + x_last).to(torch.float16)

    # 6. Post-Attn RMSNorm -> SLQ [C1]
    h1n = quantize_log8_fp4_csd(rmsnorm(h1, layer0.post_attention_layernorm.weight))

    # 7. SwiGLU FFN
    wup_q   = quantize_log8_fp4_exact_csd(layer0.mlp.up_proj.weight)
    wgate_q = quantize_log8_fp4_exact_csd(layer0.mlp.gate_proj.weight)
    wdown_q = quantize_log8_fp4_exact_csd(layer0.mlp.down_proj.weight)
    up   = F.linear(h1n, wup_q)
    gate = F.linear(h1n, wgate_q)
    ffn_mid = quantize_log8_fp4_csd((F.silu(gate.float()) * up.float()).to(torch.float16))

    # 8. Down_proj + Residual 2 -> Y_out FP16
    y_out = (F.linear(ffn_mid, wdown_q) + h1).to(torch.float16)

    return {
        "q_last":  q_last[0, :, 0, :].reshape(D_MODEL).float().cpu().numpy(),
        "k_last":  k[0, :, -1, :].reshape(D_KV).float().cpu().numpy(),
        "v_last":  v[0, :, -1, :].reshape(D_KV).float().cpu().numpy(),
        "o_last":  o_last[0, 0, :].float().cpu().numpy(),
        "h1":      h1[0, 0, :].float().cpu().numpy(),
        "y_out":   y_out[0, 0, :].float().cpu().numpy(),
        "k_cache": k[0].float().cpu().numpy(),   # [8, 32, 64]
        "v_cache": v[0].float().cpu().numpy(),   # [8, 32, 64]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen", action="store_true", help="Extract real Llama-3.2-1B Layer 0 & pack DRAM bin")
    parser.add_argument("--compare", action="store_true", help="Compare RTL DRAM dump vs PyTorch & Top-5 Token")
    args = parser.parse_args()

    out_dir   = os.path.join(SCRIPT_DIR, "sim_vecs")
    os.makedirs(out_dir, exist_ok=True)
    dram_bin  = os.path.join(out_dir, "llama3_1b_dram_init.bin")
    dump_bin  = os.path.join(out_dir, "llama3_1b_rtl_out.bin")
    refs_npz  = os.path.join(out_dir, "llama3_1b_refs.npz")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading {MODEL_ID} on {device} (local HF cache)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).to(device).eval()

    # Tokenize real prompt to exactly N_KV=32 tokens
    ids = tokenizer(PROMPT_TEXT, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] < N_KV:
        raise RuntimeError(f"Prompt too short ({ids.shape[1]} < {N_KV})")
    ids = ids[:, -N_KV:]  # exact 32 tokens ending with "The capital of France is"
    prompt_decoded = tokenizer.decode(ids[0])
    print(f"[INFO] Prompt ({N_KV} tokens): {prompt_decoded!r}")

    layer0 = model.model.layers[0]
    with torch.no_grad():
        X_all = model.model.embed_tokens(ids)  # [1, 32, 2048] FP16
        pos_ids = torch.arange(N_KV, device=device).unsqueeze(0)
        cos_all, sin_all = model.model.rotary_emb(X_all, pos_ids)  # [1, 32, 64]

        # Exact PyTorch FP16 full model forward (also capture Layer 0 output)
        l0_fp16_out = []
        def hook_l0(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            l0_fp16_out.append(t.detach().clone())
        h_hook = layer0.register_forward_hook(hook_l0)
        fp16_logits = model(input_ids=ids).logits[0, -1, :].float()
        h_hook.remove()
        Y_all_fp16 = l0_fp16_out[0]  # [1, 32, 2048]
        Y_last_fp16 = Y_all_fp16[0, -1, :].float().cpu().numpy()

    if args.gen:
        # Run PyTorch Quantized Layer 0 (both unfolded eval_edge & W_Q-folded)
        ref_qeval = run_pytorch_layer0_quant(layer0, X_all, cos_all, sin_all, fold_wq=False)
        ref_qfold = run_pytorch_layer0_quant(layer0, X_all, cos_all, sin_all, fold_wq=True)

        # Pack 40 MB binary DRAM image for Verilator RTL
        dram = bytearray(DRAM_SIZE)
        c_attn = (1.0 / math.log(2.0)) / math.sqrt(D_H)

        # 1. X_in (token #31), gamma1, gamma2
        X_last_np = X_all[0, -1, :].detach().float().cpu().numpy()
        g1_np     = layer0.input_layernorm.weight.detach().float().cpu().numpy()
        g2_np     = layer0.post_attention_layernorm.weight.detach().float().cpu().numpy()

        b = pack_fp16_1d(X_last_np); dram[DRAM_X_IN:DRAM_X_IN+len(b)] = b
        b = pack_fp16_1d(g1_np);     dram[DRAM_GAMMA1:DRAM_GAMMA1+len(b)] = b
        b = pack_fp16_1d(g2_np);     dram[DRAM_GAMMA2:DRAM_GAMMA2+len(b)] = b

        # 2. RoPE interleaved [cos0, sin0, cos1, sin1, ...] at pos=31
        c31 = cos_all[0, -1, :D_H // 2].float().cpu().numpy()
        s31 = sin_all[0, -1, :D_H // 2].float().cpu().numpy()
        rope_1h = np.empty(D_H, dtype=np.float32)
        rope_1h[0::2] = c31
        rope_1h[1::2] = s31
        b = pack_fp16_1d(np.tile(rope_1h, H_Q));  dram[DRAM_ROPE_Q:DRAM_ROPE_Q+len(b)] = b
        b = pack_fp16_1d(np.tile(rope_1h, H_KV)); dram[DRAM_ROPE_K:DRAM_ROPE_K+len(b)] = b

        # 3. K_cache & V_cache (8 KV-heads x 2 KV-blocks x 576 B)
        #    Permute K_cache along head_dim=64 to match interleaved RoPE!
        k_cache_perm = ref_qfold["k_cache"][..., ROPE_PERM_64]  # [8, 32, 64]
        v_cache_orig = ref_qfold["v_cache"]                     # [8, 32, 64]

        off_k = DRAM_K_CACHE
        off_v = DRAM_V_CACHE
        for hkv in range(H_KV):
            for kv in range(N_KV // 16):
                # K_blk: [16(keys), 4(kb), 16(elem)] -> [4(kb), 16(keys), 16(elem)]
                k_blk = k_cache_perm[hkv, kv*16:(kv+1)*16, :].reshape(16, 4, 16).transpose(1, 0, 2)
                kb_bytes = quant_slq_pack_blocks(k_blk)
                dram[off_k:off_k+len(kb_bytes)] = kb_bytes
                off_k += len(kb_bytes)
                # V_blk transposed along 16 keys: [64(ch), 16(keys)] -> [4(dv), 16(ch), 16(keys)]
                v_blk = v_cache_orig[hkv, kv*16:(kv+1)*16, :].T.reshape(4, 16, 16)
                vb_bytes = quant_slq_pack_blocks(v_blk)
                dram[off_v:off_v+len(vb_bytes)] = vb_bytes
                off_v += len(vb_bytes)

        # 4. Pack ALL 7 real Llama-3.2-1B Layer 0 weight matrices (Exact-Log8 offline!)
        #    Permute W_Q (with c_attn folded!) and W_K output rows for interleaved RoPE!
        wq_np    = permute_heads_rows(layer0.self_attn.q_proj.weight.detach().float().cpu().numpy() * c_attn, H_Q)
        wk_np    = permute_heads_rows(layer0.self_attn.k_proj.weight.detach().float().cpu().numpy(), H_KV)
        wv_np    = layer0.self_attn.v_proj.weight.detach().float().cpu().numpy()
        wo_np    = layer0.self_attn.o_proj.weight.detach().float().cpu().numpy()
        wup_np   = layer0.mlp.up_proj.weight.detach().float().cpu().numpy()
        wgate_np = layer0.mlp.gate_proj.weight.detach().float().cpu().numpy()
        wdown_np = layer0.mlp.down_proj.weight.detach().float().cpu().numpy()

        for name, addr, mat in [
            ("W_Q (folded+perm)", DRAM_WQ,    wq_np),
            ("W_K (perm)",        DRAM_WK,    wk_np),
            ("W_V",               DRAM_WV,    wv_np),
            ("W_O",               DRAM_WO,    wo_np),
            ("W_up",              DRAM_WUP,   wup_np),
            ("W_gate",            DRAM_WGATE, wgate_np),
            ("W_down",            DRAM_WDOWN, wdown_np),
        ]:
            wb = quant_exact_pack_weight(mat)
            dram[addr:addr+len(wb)] = wb
            print(f"  [PACK] {name:<18s} {str(mat.shape):<14s} -> DRAM 0x{addr:08x} ({len(wb):,} B)")

        with open(dram_bin, "wb") as f:
            f.write(dram)

        np.savez(
            refs_npz,
            fp16_Y=Y_last_fp16,
            qeval_Y=ref_qeval["y_out"], qeval_H1=ref_qeval["h1"], qeval_O=ref_qeval["o_last"],
            qfold_Y=ref_qfold["y_out"], qfold_H1=ref_qfold["h1"], qfold_O=ref_qfold["o_last"],
            qfold_Q=permute_heads_last(ref_qfold["q_last"], H_Q),
            qfold_K=permute_heads_last(ref_qfold["k_last"], H_KV),
        )
        print(f"\n[GEN] Saved {dram_bin} ({DRAM_SIZE // (1024*1024)} MB) & {refs_npz}")
        report_metrics("Software Sanity: QFold vs QEval (Y_out)", ref_qfold["y_out"], ref_qeval["y_out"])
        report_metrics("Software Sanity: QEval vs FP16  (Y_out)", ref_qeval["y_out"], Y_last_fp16)

    if args.compare:
        refs = np.load(refs_npz)
        with open(dump_bin, "rb") as f:
            out_buf = f.read()

        rtl_Y = read_fp16_1d(out_buf, DRAM_Y_OUT  - DRAM_OUT_BASE, D_MODEL)
        rtl_H1= read_fp16_1d(out_buf, DRAM_H1_OUT - DRAM_OUT_BASE, D_MODEL)
        rtl_O = read_log8_1d(out_buf, DRAM_O_ATTN - DRAM_OUT_BASE, D_MODEL)
        rtl_Q = read_log8_1d(out_buf, DRAM_Q_OUT  - DRAM_OUT_BASE, D_MODEL)
        rtl_K = read_log8_1d(out_buf, DRAM_K_OUT  - DRAM_OUT_BASE, D_KV)

        print("\n================================================================================================")
        print("  REAL LLAMA-3.2-1B LAYER 0 VERIFICATION: Verilator RTL vs PyTorch Quant vs PyTorch FP16")
        print("  Full Scale: d_model=2048, d_ff=8192, H_q=32, H_kv=8 (GQA 4:1), d_h=64 (Auto-dv=4), N_KV=32")
        print("================================================================================================")
        print("\n[Intermediate Checkpoints on Real Llama-3.2-1B Layer 0]")
        report_metrics("Q_proj + RoPE + SLQ [C1] (RTL vs QFold)", rtl_Q,  refs["qfold_Q"])
        report_metrics("K_proj + RoPE + SLQ [C1] (RTL vs QFold)", rtl_K,  refs["qfold_K"])
        report_metrics("FlashAttn GQA O + SLQ    (RTL vs QFold)", rtl_O,  refs["qfold_O"])
        report_metrics("Fused O_proj + Res1 H1   (RTL vs QFold)", rtl_H1, refs["qfold_H1"])

        print("\n[Final Layer 0 Output Y_out (2,048 FP16 read from Verilator DRAM)]")
        report_metrics("RTL vs PyTorch Quant (W_Q Folded)",       rtl_Y, refs["qfold_Y"])
        report_metrics("RTL vs PyTorch Quant (eval_edge_llm.py)", rtl_Y, refs["qeval_Y"])
        report_metrics("RTL vs Exact PyTorch FP16",               rtl_Y, refs["fp16_Y"])
        report_metrics("PyTorch Quant (eval_edge) vs FP16",       refs["qeval_Y"], refs["fp16_Y"])

        # Hybrid RTL-in-the-Loop Next-Token Prediction:
        # Inject RTL Layer 0 Y_out into Layers 1..15 of real PyTorch Llama-3.2-1B!
        with torch.no_grad():
            Y_rtl_tensor = Y_all_fp16.clone()
            Y_rtl_tensor[0, -1, :] = torch.from_numpy(rtl_Y).to(device=device, dtype=torch.float16)

            def replace_l0_out(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (Y_rtl_tensor,) + out[1:]
                return Y_rtl_tensor

            h_rep = layer0.register_forward_hook(replace_l0_out)
            rtl_logits = model(input_ids=ids).logits[0, -1, :].float()
            h_rep.remove()

            fp16_top5 = torch.topk(fp16_logits, 5)
            rtl_top5  = torch.topk(rtl_logits, 5)
            print("\n[Hybrid RTL-in-the-Loop Next-Token Prediction (RTL Layer 0 -> PyTorch Layers 1..15)]")
            print(f"  Prompt ends with: \"...The capital of France is\"")
            print("  Pure PyTorch FP16 Top-5 : " + ", ".join(
                f"{tokenizer.decode([i])!r} ({v:.2f})"
                for i, v in zip(fp16_top5.indices.tolist(), fp16_top5.values.tolist())
            ))
            print("  RTL-L0 + PT-L1..15 Top-5: " + ", ".join(
                f"{tokenizer.decode([i])!r} ({v:.2f})"
                for i, v in zip(rtl_top5.indices.tolist(), rtl_top5.values.tolist())
            ))
            logit_cos = F.cosine_similarity(rtl_logits.unsqueeze(0), fp16_logits.unsqueeze(0)).item()
            print(f"  Full 128,256-Vocab Logits Cosine Similarity (RTL-L0 vs FP16): {logit_cos:.6f}")
        print("================================================================================================\n")


if __name__ == "__main__":
    main()
