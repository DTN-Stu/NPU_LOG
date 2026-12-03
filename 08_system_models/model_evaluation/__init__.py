"""Log8LLM IEEE TCAS-I System-Level Evaluation & RTL-Calibrated Modeling Suite."""

from .hw_configs import (
    ArchConfig,
    build_iso_resource_baselines,
    build_rtl_ablation_ladder,
    load_hw_params,
)
from .llm_profiles import (
    LLMProfile,
    get_llm_profile,
    llama_3_1_8b,
    llama_3_2_1b,
    llama_3_2_3b,
    qwen_2_5_1_5b,
    rtl_micro_layer,
)
from .layer_runner import scale_to_full_model, simulate_layer
from .sim_kernels import (
    OpStats,
    sim_attention_log8_flash,
    sim_attention_unfused,
    sim_gemm,
    sim_sfu_op,
)

__all__ = [
    "ArchConfig",
    "LLMProfile",
    "OpStats",
    "build_iso_resource_baselines",
    "build_rtl_ablation_ladder",
    "get_llm_profile",
    "llama_3_1_8b",
    "llama_3_2_1b",
    "llama_3_2_3b",
    "load_hw_params",
    "qwen_2_5_1_5b",
    "rtl_micro_layer",
    "scale_to_full_model",
    "sim_attention_log8_flash",
    "sim_attention_unfused",
    "sim_gemm",
    "sim_sfu_op",
    "simulate_layer",
]
