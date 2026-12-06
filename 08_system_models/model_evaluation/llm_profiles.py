"""Edge & Mainstream LLM Architecture Profiles."""

from dataclasses import dataclass
from typing import Callable, Dict


@dataclass(frozen=True)
class LLMProfile:
    """Transformer decoder architecture dimensions."""

    name: str
    num_layers: int
    d_model: int
    d_ff: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    is_swiglu: bool = True

    @property
    def gqa_ratio(self) -> int:
        return self.num_q_heads // self.num_kv_heads

    @property
    def d_q(self) -> int:
        return self.num_q_heads * self.head_dim

    @property
    def d_kv(self) -> int:
        return self.num_kv_heads * self.head_dim


def rtl_micro_layer() -> LLMProfile:
    """Exact single-layer config matching tb_log8llm_full_layer.sv."""
    return LLMProfile(
        name="RTL-Micro-512",
        num_layers=1,
        d_model=512,
        d_ff=1536,
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        is_swiglu=True,
    )


def llama_3_2_1b() -> LLMProfile:
    """Llama-3.2-1B (16 layers, GQA 4:1)."""
    return LLMProfile(
        name="Llama-3.2-1B",
        num_layers=16,
        d_model=2048,
        d_ff=8192,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=64,
        is_swiglu=True,
    )


def llama_3_2_3b() -> LLMProfile:
    """Llama-3.2-3B (28 layers, GQA 3:1)."""
    return LLMProfile(
        name="Llama-3.2-3B",
        num_layers=28,
        d_model=3072,
        d_ff=8192,
        num_q_heads=24,
        num_kv_heads=8,
        head_dim=128,
        is_swiglu=True,
    )


def llama_3_1_8b() -> LLMProfile:
    """Llama-3.1-8B (32 layers, GQA 4:1)."""
    return LLMProfile(
        name="Llama-3.1-8B",
        num_layers=32,
        d_model=4096,
        d_ff=14336,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        is_swiglu=True,
    )


def qwen_2_5_1_5b() -> LLMProfile:
    """Qwen2.5-1.5B (28 layers, GQA 6:1)."""
    return LLMProfile(
        name="Qwen2.5-1.5B",
        num_layers=28,
        d_model=1536,
        d_ff=8960,
        num_q_heads=12,
        num_kv_heads=2,
        head_dim=128,
        is_swiglu=True,
    )


def smollm2_1_7b() -> LLMProfile:
    """SmolLM2-1.7B (24 layers, MHA 32:32)."""
    return LLMProfile(
        name="SmolLM2-1.7B",
        num_layers=24,
        d_model=2048,
        d_ff=8192,
        num_q_heads=32,
        num_kv_heads=32,
        head_dim=64,
        is_swiglu=True,
    )


def qwen3_1_7b() -> LLMProfile:
    """Qwen3-1.7B-Base (28 layers, GQA 2:1, d_h=128)."""
    return LLMProfile(
        name="Qwen3-1.7B",
        num_layers=28,
        d_model=2048,
        d_ff=6144,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=128,
        is_swiglu=True,
    )


MODEL_REGISTRY: Dict[str, Callable[[], LLMProfile]] = {
    "rtl_micro": rtl_micro_layer,
    "llama3_1b": llama_3_2_1b,
    "smollm2_1_7b": smollm2_1_7b,
    "qwen3_1_7b": qwen3_1_7b,
    "llama3_3b": llama_3_2_3b,
    "llama3_8b": llama_3_1_8b,
    "qwen25_1_5b": qwen_2_5_1_5b,
}


def get_llm_profile(name: str) -> LLMProfile:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown LLM profile '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]()
