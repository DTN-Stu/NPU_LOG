"""Hardware configuration objects and Iso-Resource / Ablation builders."""

from dataclasses import dataclass, field
import json
import math
import os
from typing import Any, Dict, List, Optional


DEFAULT_PARAMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hw_params_7nm.json")


def load_hw_params(json_path: Optional[str] = None) -> Dict[str, Any]:
    """Load physical ASAP7 7nm hardware parameters from JSON."""
    path = json_path or DEFAULT_PARAMS_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class ArchConfig:
    """Complete architectural and physical specification for one evaluated system."""

    name: str
    # Data precision (effective bits/element)
    w_bits: float
    a_bits: float
    kv_bits: float

    # Compute & memory resources (Iso-Throughput, Iso-SRAM)
    freq_hz: float
    macs_per_cycle: int
    sram_bytes: int
    sram_e_rd_pJ_per_bit: float
    sram_e_wr_pJ_per_bit: float
    sram_p_leak_mw: float

    # DRAM interface
    dram_bw_gbps: float
    dram_e_pJ_per_bit: float

    # Logic subsystem power (mW at freq_hz) & area (um^2)
    mac_power_mw: float
    mac_area_um2: float
    quant_power_mw: float
    quant_area_um2: float
    quant_latency_cycles: int
    softmax_power_mw: float
    softmax_area_um2: float
    softmax_nr_div_cycles: int
    sfu_power_mw: float
    sfu_area_um2: float
    sfu_lanes: int
    uncore_power_mw: float

    # Microarchitectural timing & datapath behavior
    attn_mode: str  # "unfused_softex" or "log8_flash"
    fused_sfu: bool
    has_pingpong: bool
    auto_dv: bool
    use_ep_skip: bool
    tile_overhead_cycles: int = 12
    pingpong_prologue_epilogue_cycles: int = 24
    cpu_dv_irq_stall_cycles: int = 24
    dma_efficiency: float = 0.82
    sfu_rmsnorm_cyc_per_vec_pass: float = 11.0
    sfu_rmsnorm_token_overhead_cycles: int = 25
    sfu_elem_cyc_per_vec: float = 4.0
    attn_bk: int = 16
    attn_blk_csr_overhead_cycles: int = 175
    ep_skip_cycle_mode: bool = False
    ep_skip_prefill: Dict[int, float] = field(default_factory=dict)
    ep_skip_decode: Dict[int, float] = field(default_factory=dict)

    @property
    def w_bytes(self) -> float:
        return self.w_bits / 8.0

    @property
    def a_bytes(self) -> float:
        return self.a_bits / 8.0

    @property
    def kv_bytes(self) -> float:
        return self.kv_bits / 8.0

    @property
    def dram_bytes_per_cycle(self) -> float:
        return (self.dram_bw_gbps * 1e9) / self.freq_hz

    @property
    def dram_eff_bytes_per_cycle(self) -> float:
        return self.dram_bytes_per_cycle * self.dma_efficiency

    def get_ep_skip_rate(self, n_kv: int, is_decode: bool) -> float:
        """Return e_P underflow skip fraction in [0, 1) using log-linear interpolation."""
        if not self.use_ep_skip:
            return 0.0
        table = self.ep_skip_decode if is_decode else self.ep_skip_prefill
        if not table:
            return 0.0
        keys = sorted(table.keys())
        if n_kv <= keys[0]:
            return float(table[keys[0]])
        if n_kv >= keys[-1]:
            return float(table[keys[-1]])
        if n_kv in table:
            return float(table[n_kv])
        for lo, hi in zip(keys[:-1], keys[1:]):
            if lo < n_kv < hi:
                t = (math.log2(n_kv) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))
                return float(table[lo] + t * (table[hi] - table[lo]))
        return 0.0


def _parse_skip_table(raw: Dict[str, float]) -> Dict[int, float]:
    return {int(k): float(v) for k, v in raw.items()}


def _make_common_kwargs(
    params: Dict[str, Any],
    dram_std: str,
    dram_bw_gbps: Optional[float],
    dram_e_pJ_per_bit: Optional[float],
    freq_hz: Optional[float],
) -> Dict[str, Any]:
    meta = params["metadata"]
    sram = params["sram_288kb"]
    dram = params["dram_standards"][dram_std]
    uncore = params["uncore_and_timing"]
    skip = params["ep_skip_rates"]

    return {
        "freq_hz": float(freq_hz if freq_hz is not None else meta["clock_freq_hz"]),
        "macs_per_cycle": int(meta["macs_per_cycle"]),
        "sram_bytes": int(sram["capacity_bytes"]),
        "sram_e_rd_pJ_per_bit": float(sram["e_rd_pJ_per_bit"]),
        "sram_e_wr_pJ_per_bit": float(sram["e_wr_pJ_per_bit"]),
        "sram_p_leak_mw": float(sram["p_leak_mw"]),
        "dram_bw_gbps": float(dram_bw_gbps if dram_bw_gbps is not None else dram["bw_gbps"]),
        "dram_e_pJ_per_bit": float(dram_e_pJ_per_bit if dram_e_pJ_per_bit is not None else dram["e_pJ_per_bit"]),
        "uncore_power_mw": float(uncore["interconnect_dma_ctrl_mw"]),
        "dma_efficiency": float(uncore.get("dma_efficiency", 0.82)),
        "tile_overhead_cycles": int(uncore["tile_overhead_cycles"]),
        "pingpong_prologue_epilogue_cycles": int(uncore["pingpong_prologue_epilogue_cycles"]),
        "cpu_dv_irq_stall_cycles": int(uncore["cpu_dv_irq_stall_cycles"]),
        "sfu_rmsnorm_cyc_per_vec_pass": float(uncore.get("sfu_rmsnorm_cyc_per_vec_pass", 11.0)),
        "sfu_rmsnorm_token_overhead_cycles": int(uncore.get("sfu_rmsnorm_token_overhead_cycles", 25)),
        "sfu_elem_cyc_per_vec": float(uncore.get("sfu_elem_cyc_per_vec", 4.0)),
        "attn_bk": int(uncore.get("attn_bk", 16)),
        "attn_blk_csr_overhead_cycles": int(uncore.get("attn_blk_csr_overhead_cycles", 175)),
        "ep_skip_cycle_mode": bool(uncore.get("ep_skip_cycle_mode", False)),
        "ep_skip_prefill": _parse_skip_table(skip["prefill"]),
        "ep_skip_decode": _parse_skip_table(skip["decode"]),
    }


def build_iso_resource_baselines(
    params: Dict[str, Any],
    dram_std: str = "lpddr5_6400",
    dram_bw_gbps: Optional[float] = None,
    dram_e_pJ_per_bit: Optional[float] = None,
    freq_hz: Optional[float] = None,
) -> List[ArchConfig]:
    """Return the 4 strictly fair Iso-Throughput (256 MACs) & Iso-SRAM (288 KB) systems.

    All 4 systems share GQA, 1-pass streaming quantization (where applicable), fused
    in-line SFU, and double-buffered DMA || Compute ping-pong so differences stem
    strictly from format, circuit efficiency ([C1]/[C2]), and Exp-Free FlashAttention ([C3]).
    """
    common = _make_common_kwargs(params, dram_std, dram_bw_gbps, dram_e_pJ_per_bit, freq_hz)
    macs = params["mac_arrays_iso256"]
    quants = params["quantizers_16lane"]
    smax = params["softmax_units_16lane"]
    sfus = params["sfu_units"]

    fp16 = ArchConfig(
        name="FP16_Unfused",
        w_bits=16.0,
        a_bits=16.0,
        kv_bits=16.0,
        mac_power_mw=float(macs["fp16_fp32_ff"]["power_mw"]),
        mac_area_um2=float(macs["fp16_fp32_ff"]["area_um2"]),
        quant_power_mw=0.0,
        quant_area_um2=0.0,
        quant_latency_cycles=0,
        softmax_power_mw=float(smax["softex_bf16_16lane"]["power_mw"]),
        softmax_area_um2=float(smax["softex_bf16_16lane"]["area_um2"]),
        softmax_nr_div_cycles=int(smax["softex_bf16_16lane"]["nr_div_cycles"]),
        sfu_power_mw=float(sfus["custom_fp20_8lane"]["power_mw"]),
        sfu_area_um2=float(sfus["custom_fp20_8lane"]["area_um2"]),
        sfu_lanes=int(sfus["custom_fp20_8lane"]["lanes"]),
        attn_mode="unfused_softex",
        fused_sfu=True,
        has_pingpong=True,
        auto_dv=False,
        use_ep_skip=False,
        **common,
    )

    fp8 = ArchConfig(
        name="FP8_Unfused",
        w_bits=8.0,
        a_bits=8.0,
        kv_bits=8.0,
        mac_power_mw=float(macs["fp8_e4m3_fp32_ff"]["power_mw"]),
        mac_area_um2=float(macs["fp8_e4m3_fp32_ff"]["area_um2"]),
        quant_power_mw=float(quants["fp8_dyn_quantizer"]["power_mw"]),
        quant_area_um2=float(quants["fp8_dyn_quantizer"]["area_um2"]),
        quant_latency_cycles=int(quants["fp8_dyn_quantizer"]["latency_cycles"]),
        softmax_power_mw=float(smax["softex_bf16_16lane"]["power_mw"]),
        softmax_area_um2=float(smax["softex_bf16_16lane"]["area_um2"]),
        softmax_nr_div_cycles=int(smax["softex_bf16_16lane"]["nr_div_cycles"]),
        sfu_power_mw=float(sfus["custom_fp20_8lane"]["power_mw"]),
        sfu_area_um2=float(sfus["custom_fp20_8lane"]["area_um2"]),
        sfu_lanes=int(sfus["custom_fp20_8lane"]["lanes"]),
        attn_mode="unfused_softex",
        fused_sfu=True,
        has_pingpong=True,
        auto_dv=False,
        use_ep_skip=False,
        **common,
    )

    nvfp4 = ArchConfig(
        name="NVFP4_Unfused",
        w_bits=4.5,
        a_bits=4.5,
        kv_bits=4.5,
        mac_power_mw=float(macs["nvfp4_fp32_ff"]["power_mw"]),
        mac_area_um2=float(macs["nvfp4_fp32_ff"]["area_um2"]),
        quant_power_mw=float(quants["nvfp4_dyn_quantizer"]["power_mw"]),
        quant_area_um2=float(quants["nvfp4_dyn_quantizer"]["area_um2"]),
        quant_latency_cycles=int(quants["nvfp4_dyn_quantizer"]["latency_cycles"]),
        softmax_power_mw=float(smax["softex_bf16_16lane"]["power_mw"]),
        softmax_area_um2=float(smax["softex_bf16_16lane"]["area_um2"]),
        softmax_nr_div_cycles=int(smax["softex_bf16_16lane"]["nr_div_cycles"]),
        sfu_power_mw=float(sfus["custom_fp20_8lane"]["power_mw"]),
        sfu_area_um2=float(sfus["custom_fp20_8lane"]["area_um2"]),
        sfu_lanes=int(sfus["custom_fp20_8lane"]["lanes"]),
        attn_mode="unfused_softex",
        fused_sfu=True,
        has_pingpong=True,
        auto_dv=False,
        use_ep_skip=False,
        **common,
    )

    log8_full = ArchConfig(
        name="Log8LLM_Full",
        w_bits=4.5,
        a_bits=4.5,
        kv_bits=4.5,
        mac_power_mw=float(macs["log8_csd_latch"]["power_mw"]),
        mac_area_um2=float(macs["log8_csd_latch"]["area_um2"]),
        quant_power_mw=float(quants["slq_encoder_log8"]["power_mw"]),
        quant_area_um2=float(quants["slq_encoder_log8"]["area_um2"]),
        quant_latency_cycles=int(quants["slq_encoder_log8"]["latency_cycles"]),
        softmax_power_mw=float(smax["exp_free_log8_c3"]["power_mw"]),
        softmax_area_um2=float(smax["exp_free_log8_c3"]["area_um2"]),
        softmax_nr_div_cycles=int(smax["exp_free_log8_c3"]["nr_div_cycles"]),
        sfu_power_mw=float(sfus["custom_fp20_8lane"]["power_mw"]),
        sfu_area_um2=float(sfus["custom_fp20_8lane"]["area_um2"]),
        sfu_lanes=int(sfus["custom_fp20_8lane"]["lanes"]),
        attn_mode="log8_flash",
        fused_sfu=True,
        has_pingpong=True,
        auto_dv=True,
        use_ep_skip=False,
        **common,
    )

    return [fp16, fp8, nvfp4, log8_full]


def build_rtl_ablation_ladder(
    params: Dict[str, Any],
    dram_std: str = "lpddr5_6400",
    dram_bw_gbps: Optional[float] = None,
    dram_e_pJ_per_bit: Optional[float] = None,
    freq_hz: Optional[float] = None,
) -> List[ArchConfig]:
    """Return the 4 internal ablation steps isolating mechanisms in log8llm_top.sv."""
    common = _make_common_kwargs(params, dram_std, dram_bw_gbps, dram_e_pJ_per_bit, freq_hz)
    macs = params["mac_arrays_iso256"]["log8_csd_latch"]
    quants = params["quantizers_16lane"]["slq_encoder_log8"]
    smax = params["softmax_units_16lane"]["exp_free_log8_c3"]
    sfus = params["sfu_units"]["custom_fp20_8lane"]

    base_hw = dict(
        w_bits=4.5,
        a_bits=4.5,
        kv_bits=4.5,
        mac_power_mw=float(macs["power_mw"]),
        mac_area_um2=float(macs["area_um2"]),
        quant_power_mw=float(quants["power_mw"]),
        quant_area_um2=float(quants["area_um2"]),
        quant_latency_cycles=int(quants["latency_cycles"]),
        softmax_power_mw=float(smax["power_mw"]),
        softmax_area_um2=float(smax["area_um2"]),
        softmax_nr_div_cycles=int(smax["nr_div_cycles"]),
        sfu_power_mw=float(sfus["power_mw"]),
        sfu_area_um2=float(sfus["area_um2"]),
        sfu_lanes=int(sfus["lanes"]),
        attn_mode="log8_flash",
        **common,
    )

    return [
        ArchConfig(name="Log8_Seq", fused_sfu=False, has_pingpong=False, auto_dv=False, use_ep_skip=False, **base_hw),
        ArchConfig(name="Log8_PingPong", fused_sfu=False, has_pingpong=True, auto_dv=False, use_ep_skip=False, **base_hw),
        ArchConfig(name="Log8_Fused_AutoDV", fused_sfu=True, has_pingpong=True, auto_dv=True, use_ep_skip=False, **base_hw),
    ]
