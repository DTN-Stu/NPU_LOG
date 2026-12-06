"""Full 6-stage Transformer decoder layer simulation (Prefill & Decode)."""

from typing import Dict, Tuple

from .hw_configs import ArchConfig
from .llm_profiles import LLMProfile
from .sim_kernels import (
    OpStats,
    sim_attention_log8_flash,
    sim_attention_unfused,
    sim_gemm,
    sim_sfu_op,
)


def simulate_layer(
    model: LLMProfile,
    arch: ArchConfig,
    M: int,
    N_kv: int,
    is_decode: bool = False,
) -> Tuple[Dict[str, OpStats], OpStats]:
    """Simulate all 6 canonical stages of one Transformer layer matching tb_log8llm_full_layer.sv.

    Stages:
      0_RMSNorm           : Pre-Attn RMSNorm + Post-Attn RMSNorm (2-pass each, can_fuse=False)
      1_QKV_RoPE_VTrans   : q_proj, k_proj, v_proj + RoPE(Q,K) + V-Transpose
      2_Attention         : Log8 Exp-Free FlashAttn [C3] or Unfused SoftEx 2-Pass
      3_Oproj_Res1        : o_proj + Residual Add 1
      4_FFN_GateUp_SwiGLU : gate_proj, up_proj + SwiGLU activation
      5_Down_Res2         : down_proj + Residual Add 2
    """
    d_m = model.d_model
    d_ff = model.d_ff
    d_q = model.d_q
    d_kv = model.d_kv

    stages: Dict[str, OpStats] = {}

    # Stage 0: Pre-Attn RMSNorm & Post-Attn RMSNorm (both read activation from TCDM)
    s0 = OpStats(name="0_RMSNorm")
    s0.add(sim_sfu_op(M, d_m, arch, "rmsnorm_pre", passes_read=2, can_fuse=False, quantize_out=True))
    s0.add(sim_sfu_op(M, d_m, arch, "rmsnorm_post", passes_read=2, can_fuse=False, quantize_out=True))
    stages["0_RMSNorm"] = s0

    # Stage 1: QKV projections + RoPE (Q, K) + V-Transpose
    s1 = OpStats(name="1_QKV_RoPE_VTrans")
    s1.add(sim_gemm(M, d_m, d_q, arch, op_name="q_proj", quantize_out=False, fused_with_sfu=True))
    s1.add(sim_gemm(M, d_m, d_kv, arch, op_name="k_proj", quantize_out=False, fused_with_sfu=True))
    s1.add(sim_gemm(M, d_m, d_kv, arch, op_name="v_proj", quantize_out=True, fused_with_sfu=True))
    s1.add(sim_sfu_op(M, d_q + d_kv, arch, "rope_qk", passes_read=1, can_fuse=True, quantize_out=True))
    stages["1_QKV_RoPE_VTrans"] = s1

    # Stage 2: Attention
    if arch.attn_mode == "log8_flash":
        s2 = sim_attention_log8_flash(M, N_kv, model, arch, is_decode=is_decode)
    else:
        s2 = sim_attention_unfused(M, N_kv, model, arch, is_decode=is_decode)
    s2.name = "2_Attention"
    stages["2_Attention"] = s2

    # Stage 3: O_proj + Residual 1
    s3 = OpStats(name="3_Oproj_Res1")
    s3.add(sim_gemm(M, d_q, d_m, arch, op_name="o_proj", quantize_out=False, fused_with_sfu=True))
    s3.add(sim_sfu_op(M, d_m, arch, "res1", passes_read=2, can_fuse=True, quantize_out=False))
    stages["3_Oproj_Res1"] = s3

    # Stage 4: FFN Gate/Up + SwiGLU (matches tb_log8llm_full_layer.sv:626-627)
    # Single MAC array cannot fuse both projections simultaneously: gate_proj writes
    # FP16 intermediate first (unfused), then up_proj streams fused into SwiGLU while
    # u_read_256b streams gate from TCDM/DRAM.
    s4 = OpStats(name="4_FFN_GateUp_SwiGLU")
    s4.add(sim_gemm(M, d_m, d_ff, arch, op_name="gate_proj", quantize_out=False, fused_with_sfu=False))
    s4.add(sim_gemm(M, d_m, d_ff, arch, op_name="up_proj", quantize_out=False, fused_with_sfu=True))
    s4.add(sim_sfu_op(M, d_ff, arch, "swiglu", passes_read=2, can_fuse=True, quantize_out=True))
    stages["4_FFN_GateUp_SwiGLU"] = s4

    # Stage 5: Down_proj + Residual 2
    s5 = OpStats(name="5_Down_Res2")
    s5.add(sim_gemm(M, d_ff, d_m, arch, op_name="down_proj", quantize_out=False, fused_with_sfu=True))
    s5.add(sim_sfu_op(M, d_m, arch, "res2", passes_read=2, can_fuse=True, quantize_out=False))
    stages["5_Down_Res2"] = s5

    total = OpStats(name="TOTAL_LAYER")
    for st in stages.values():
        total.add(st)

    return stages, total


def scale_to_full_model(layer_stats: OpStats, num_layers: int) -> OpStats:
    """Scale single-layer stats across all decoder layers."""
    full = layer_stats.scaled(float(num_layers))
    full.name = "TOTAL_MODEL"
    return full
