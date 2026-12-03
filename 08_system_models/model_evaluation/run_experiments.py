"""Run all Exp 4 IEEE TCAS-I system-level experiments and export CSV summaries."""

import csv
import os
from typing import Any, Dict, List

from .hw_configs import (
    ArchConfig,
    build_iso_resource_baselines,
    build_rtl_ablation_ladder,
    load_hw_params,
)
from .layer_runner import scale_to_full_model, simulate_layer
from .llm_profiles import (
    LLMProfile,
    llama_3_1_8b,
    llama_3_2_1b,
    llama_3_2_3b,
    qwen_2_5_1_5b,
)
from .sim_kernels import OpStats


OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def _stats_to_row(
    arch: ArchConfig,
    model: LLMProfile,
    phase: str,
    seq_len: int,
    stats_full: OpStats,
    tokens_processed: int,
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    latency_ms = (stats_full.total_cycles / arch.freq_hz) * 1e3
    tok_per_s = tokens_processed / (stats_full.total_cycles / arch.freq_hz)
    denom_uJ = tokens_processed * 1e6  # pJ -> uJ/token
    row = {
        "model": model.name,
        "phase": phase,
        "seq_len": seq_len,
        "arch": arch.name,
        "dram_bw_gbps": arch.dram_bw_gbps,
        "total_cycles": round(stats_full.total_cycles, 2),
        "compute_cycles": round(stats_full.compute_cycles, 2),
        "dma_cycles": round(stats_full.dma_cycles, 2),
        "latency_ms": round(latency_ms, 4),
        "tok_per_s": round(tok_per_s, 2),
        "dram_MB": round(stats_full.dram_total_bytes / (1024.0 * 1024.0), 4),
        "sram_MB": round(stats_full.sram_total_bytes / (1024.0 * 1024.0), 4),
        "e_logic_uJ_per_tok": round(stats_full.e_logic_pJ / denom_uJ, 4),
        "e_sram_dyn_uJ_per_tok": round(stats_full.e_sram_dyn_pJ / denom_uJ, 4),
        "e_sram_leak_uJ_per_tok": round(stats_full.e_sram_leak_pJ / denom_uJ, 4),
        "e_sram_uJ_per_tok": round(stats_full.e_sram_pJ / denom_uJ, 4),
        "e_dram_uJ_per_tok": round(stats_full.e_dram_pJ / denom_uJ, 4),
        "e_onchip_uJ_per_tok": round(stats_full.e_onchip_pJ / denom_uJ, 4),
        "e_total_uJ_per_tok": round(stats_full.e_total_pJ / denom_uJ, 4),
    }
    row.update(extra)
    return row


def _write_csv(filename: str, rows: List[Dict[str, Any]]) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    if not rows:
        return path
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_exp4_1_iso_baselines(params: Dict[str, Any]) -> None:
    """Exp 4.1: 4 Iso-Resource baselines across 4 LLMs (Prefill + Decode)."""
    baselines = build_iso_resource_baselines(params, dram_std="lpddr5_6400")
    models = [llama_3_2_1b(), qwen_2_5_1_5b(), llama_3_2_3b(), llama_3_1_8b()]
    workloads = [("Prefill", 512, 512, False), ("Decode", 1, 1024, True)]

    rows: List[Dict[str, Any]] = []
    stage_rows: List[Dict[str, Any]] = []

    for model in models:
        for phase, m_toks, n_kv, is_dec in workloads:
            group_rows = []
            for arch in baselines:
                stages, layer_tot = simulate_layer(model, arch, M=m_toks, N_kv=n_kv, is_decode=is_dec)
                full_tot = scale_to_full_model(layer_tot, model.num_layers)
                row = _stats_to_row(arch, model, phase, n_kv, full_tot, m_toks, {})
                group_rows.append(row)

                if model.name == "Llama-3.2-1B":
                    denom_uJ = m_toks * 1e6
                    for st_name, st in stages.items():
                        st_full = st.scaled(float(model.num_layers))
                        stage_rows.append({
                            "model": model.name,
                            "phase": phase,
                            "seq_len": n_kv,
                            "arch": arch.name,
                            "stage": st_name,
                            "cycles": round(st_full.total_cycles, 2),
                            "dram_MB": round(st_full.dram_total_bytes / (1024.0 * 1024.0), 4),
                            "sram_MB": round(st_full.sram_total_bytes / (1024.0 * 1024.0), 4),
                            "e_logic_uJ_per_tok": round(st_full.e_logic_pJ / denom_uJ, 4),
                            "e_sram_uJ_per_tok": round(st_full.e_sram_pJ / denom_uJ, 4),
                            "e_dram_uJ_per_tok": round(st_full.e_dram_pJ / denom_uJ, 4),
                            "e_total_uJ_per_tok": round(st_full.e_total_pJ / denom_uJ, 4),
                        })

            fp16_r = [r for r in group_rows if r["arch"] == "FP16_Unfused"][0]
            nvfp4_r = [r for r in group_rows if r["arch"] == "NVFP4_Unfused"][0]
            for r in group_rows:
                r["speedup_vs_fp16"] = round(fp16_r["latency_ms"] / r["latency_ms"], 3)
                r["norm_energy_vs_fp16"] = round(r["e_total_uJ_per_tok"] / fp16_r["e_total_uJ_per_tok"], 4)
                r["energy_red_vs_fp16"] = round(fp16_r["e_total_uJ_per_tok"] / r["e_total_uJ_per_tok"], 3)
                r["energy_red_vs_nvfp4"] = round(nvfp4_r["e_total_uJ_per_tok"] / r["e_total_uJ_per_tok"], 3)
                r["onchip_red_vs_nvfp4"] = round(nvfp4_r["e_onchip_uJ_per_tok"] / r["e_onchip_uJ_per_tok"], 3)
            rows.extend(group_rows)

    _write_csv("exp4_1_iso_baselines.csv", rows)
    _write_csv("exp4_1_stage_breakdown.csv", stage_rows)

    print("\n=== EXP 4.1: ISO-RESOURCE BASELINES (LPDDR5-6400 25.6 GB/s, 600 MHz, 288 KB SRAM) ===")
    hdr = (
        f"{'Model':<13} {'Phase':<8} {'Arch':<15} {'Lat(ms)':>9} {'Tok/s':>8} "
        f"{'SpdUp':>6} {'DRAM(MB)':>9} {'SRAM(MB)':>9} {'OnChip(uJ)':>11} {'Tot(uJ/t)':>10} {'E_Red':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['model']:<13} {r['phase']:<8} {r['arch']:<15} {r['latency_ms']:>9.2f} {r['tok_per_s']:>8.1f} "
            f"{r['speedup_vs_fp16']:>5.2f}x {r['dram_MB']:>9.2f} {r['sram_MB']:>9.2f} "
            f"{r['e_onchip_uJ_per_tok']:>11.2f} {r['e_total_uJ_per_tok']:>10.2f} {r['energy_red_vs_fp16']:>5.2f}x"
        )


def run_exp4_2_context_scaling(params: Dict[str, Any]) -> None:
    """Exp 4.2: Context length scaling L / N_kv in [128..4096] on Llama-3.2-1B."""
    baselines = build_iso_resource_baselines(params, dram_std="lpddr5_6400")
    model = llama_3_2_1b()
    seq_lens = [128, 256, 512, 1024, 2048, 4096]
    rows: List[Dict[str, Any]] = []

    for phase, is_dec in [("Prefill", False), ("Decode", True)]:
        for L in seq_lens:
            m_toks = 1 if is_dec else L
            for arch in baselines:
                stages, layer_tot = simulate_layer(model, arch, M=m_toks, N_kv=L, is_decode=is_dec)
                full_tot = scale_to_full_model(layer_tot, model.num_layers)
                attn_full = stages["2_Attention"].scaled(float(model.num_layers))
                row = _stats_to_row(
                    arch, model, phase, L, full_tot, m_toks,
                    {
                        "attn_dram_MB": round(attn_full.dram_total_bytes / (1024.0 * 1024.0), 4),
                        "attn_latency_ms": round((attn_full.total_cycles / arch.freq_hz) * 1e3, 4),
                        "ep_skip_rate": round(arch.get_ep_skip_rate(L, is_dec), 3),
                    },
                )
                rows.append(row)

    _write_csv("exp4_2_context_scaling.csv", rows)


def run_exp4_3_ablation_ladder(params: Dict[str, Any]) -> None:
    """Exp 4.3: 4-step RTL internal ablation ladder on log8llm_top.sv."""
    ladder = build_rtl_ablation_ladder(params, dram_std="lpddr5_6400")
    model = llama_3_2_1b()
    rows: List[Dict[str, Any]] = []

    for phase, m_toks, n_kv, is_dec in [("Prefill", 512, 512, False), ("Decode", 1, 1024, True)]:
        group_rows = []
        for arch in ladder:
            _, layer_tot = simulate_layer(model, arch, M=m_toks, N_kv=n_kv, is_decode=is_dec)
            full_tot = scale_to_full_model(layer_tot, model.num_layers)
            group_rows.append(_stats_to_row(arch, model, phase, n_kv, full_tot, m_toks, {}))

        base = group_rows[0]
        for r in group_rows:
            r["speedup_vs_seq"] = round(base["latency_ms"] / r["latency_ms"], 3)
            r["energy_red_vs_seq"] = round(base["e_total_uJ_per_tok"] / r["e_total_uJ_per_tok"], 3)
        rows.extend(group_rows)

    _write_csv("exp4_3_ablation_ladder.csv", rows)

    print("\n=== EXP 4.3: LOG8LLM INTERNAL ABLATION LADDER (Llama-3.2-1B) ===")
    hdr = f"{'Phase':<8} {'Step':<20} {'Lat(ms)':>9} {'SpdUp':>7} {'DRAM(MB)':>9} {'SRAM(MB)':>9} {'Tot(uJ/t)':>10} {'E_Red':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r['phase']:<8} {r['arch']:<20} {r['latency_ms']:>9.2f} {r['speedup_vs_seq']:>6.2f}x "
            f"{r['dram_MB']:>9.2f} {r['sram_MB']:>9.2f} {r['e_total_uJ_per_tok']:>10.2f} {r['energy_red_vs_seq']:>6.2f}x"
        )


def run_exp4_4_bw_sensitivity(params: Dict[str, Any]) -> None:
    """Exp 4.4: DRAM bandwidth sensitivity sweep [8.0 .. 32.0] GB/s on Llama-3.2-1B."""
    model = llama_3_2_1b()
    bws = [8.0, 12.8, 16.0, 25.6, 32.0]
    rows: List[Dict[str, Any]] = []

    for bw in bws:
        baselines = build_iso_resource_baselines(params, dram_std="lpddr5_6400", dram_bw_gbps=bw)
        for phase, m_toks, n_kv, is_dec in [("Prefill", 512, 512, False), ("Decode", 1, 1024, True)]:
            for arch in baselines:
                _, layer_tot = simulate_layer(model, arch, M=m_toks, N_kv=n_kv, is_decode=is_dec)
                full_tot = scale_to_full_model(layer_tot, model.num_layers)
                rows.append(_stats_to_row(arch, model, phase, n_kv, full_tot, m_toks, {}))

    _write_csv("exp4_4_bw_sensitivity.csv", rows)


def main() -> None:
    params = load_hw_params()
    run_exp4_1_iso_baselines(params)
    run_exp4_2_context_scaling(params)
    run_exp4_3_ablation_ladder(params)
    run_exp4_4_bw_sensitivity(params)
    print(f"\nAll Exp 4 CSVs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
