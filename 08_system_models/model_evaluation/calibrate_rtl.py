"""RTL-to-Model Calibration Utility for Log8LLM (tb_log8llm_full_layer & tb_log8llm_llm_bench)."""

from typing import Any, Dict, Optional

from .hw_configs import ArchConfig, build_iso_resource_baselines, load_hw_params
from .layer_runner import simulate_layer
from .llm_profiles import rtl_micro_layer
from .sim_kernels import sim_gemm


def _fmt_err(model_val: float, rtl_val: Optional[float]) -> str:
    if rtl_val is None or rtl_val == 0:
        return "PENDING"
    err = (model_val - rtl_val) / rtl_val * 100.0
    return f"{err:+.2f}%"


def _build_log8_at(params: Dict[str, Any], freq_hz: float, bw_gbps: float) -> ArchConfig:
    baselines = build_iso_resource_baselines(
        params, dram_std="lpddr5_6400", dram_bw_gbps=bw_gbps, freq_hz=freq_hz
    )
    arch = [a for a in baselines if a.name == "Log8LLM_Full"][0]
    # Match exact B_K = 64 and sequential TB CSR polling used inside tb_log8llm_full_layer.sv
    arch.attn_bk = int(params["uncore_and_timing"].get("attn_bk_rtl_tb", 64))
    arch.attn_blk_csr_overhead_cycles = int(
        params["uncore_and_timing"].get("attn_blk_csr_overhead_rtl_tb", 120)
    )
    return arch


def print_full_layer_calibration(params: Dict[str, Any]) -> None:
    targets = params["rtl_calibration_targets"]["tb_log8llm_full_layer"]
    freq_hz = float(targets["freq_hz"])
    bw_gbps = float(targets["dram_bw_gbps"])
    arch = _build_log8_at(params, freq_hz, bw_gbps)
    model = rtl_micro_layer()

    cases = [
        ("PREFILL (M=64, N_kv=64)", 64, 64, False, targets["prefill_m64_nkv64"]),
        ("DECODE  (M=1, N_kv=256)", 1, 256, True, targets["decode_m1_nkv256"]),
    ]

    for title, m_toks, n_kv, is_dec, ref_map in cases:
        stages, total = simulate_layer(model, arch, M=m_toks, N_kv=n_kv, is_decode=is_dec)
        print(f"\n=== RTL CALIBRATION: tb_log8llm_full_layer | {title} @ {freq_hz/1e6:.0f} MHz, {bw_gbps:.1f} GB/s ===")
        hdr = (
            f"{'Stage':<22} {'Model Cyc':>10} {'RTL Cyc':>10} {'Err%':>9} "
            f"{'Model DRAM(B)':>14} {'RTL DRAM(B)':>12} {'Model TCDM(W)':>14}"
        )
        print(hdr)
        print("-" * len(hdr))
        for st_name, st in list(stages.items()) + [("TOTAL", total)]:
            ref = ref_map.get(st_name, {})
            rtl_c = ref.get("cycles")
            rtl_d = ref.get("dram_bytes")
            tcdm_words = st.sram_total_bytes / 9.0
            rtl_c_str = f"{rtl_c:,.0f}" if rtl_c is not None else "PENDING"
            rtl_d_str = f"{rtl_d:,.0f}" if rtl_d is not None else "PENDING"
            print(
                f"{st_name:<22} {st.total_cycles:>10,.0f} {rtl_c_str:>10} {_fmt_err(st.total_cycles, rtl_c):>9} "
                f"{st.dram_total_bytes:>14,.0f} {rtl_d_str:>12} {tcdm_words:>14,.0f}"
            )


def print_gemm_bench_calibration(params: Dict[str, Any]) -> None:
    targets = params["rtl_calibration_targets"]["tb_log8llm_llm_bench"]
    freq_hz = float(targets["freq_hz"])
    bw_gbps = float(targets["dram_bw_gbps"])
    arch = _build_log8_at(params, freq_hz, bw_gbps)

    print(f"\n=== RTL CALIBRATION: tb_log8llm_llm_bench (K=2048, N=2048) @ {freq_hz/1e6:.0f} MHz, {bw_gbps:.1f} GB/s ===")
    hdr = f"{'Benchmark':<30} {'Model Cyc':>10} {'RTL Cyc':>10} {'Err%':>9} {'MAC Util%':>10} {'Model DRAM(B)':>14}"
    print(hdr)
    print("-" * len(hdr))

    for key, m_toks in [("gemm_prefill_m64_k2048_n2048", 64), ("gemm_decode_m1_k2048_n2048", 1)]:
        st = sim_gemm(m_toks, 2048, 2048, arch, op_name=key, quantize_out=True, fused_with_sfu=False)
        ideal_mac_cyc = (m_toks * 2048 * 2048) / arch.macs_per_cycle
        mac_util = ideal_mac_cyc / st.total_cycles * 100.0
        ref = targets[key]
        rtl_c = ref.get("cycles")
        rtl_c_str = f"{rtl_c:,.0f}" if rtl_c is not None else "PENDING"
        print(
            f"{key:<30} {st.total_cycles:>10,.0f} {rtl_c_str:>10} {_fmt_err(st.total_cycles, rtl_c):>9} "
            f"{mac_util:>9.1f}% {st.dram_total_bytes:>14,.0f}"
        )


def main() -> None:
    params = load_hw_params()
    print_full_layer_calibration(params)
    print_gemm_bench_calibration(params)
    print(
        "\n[Note] To calibrate against Verilator/VCS runs, populate "
        "'rtl_calibration_targets' in model_evaluation/hw_params_7nm.json "
        "and re-run: python -m model_evaluation.calibrate_rtl"
    )


if __name__ == "__main__":
    main()
