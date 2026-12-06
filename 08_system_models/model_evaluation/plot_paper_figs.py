"""Generate publication-quality IEEE TCAS-I figures (PDF + 300-DPI PNG) from Exp 4 CSVs."""

import csv
import os
import sys
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
REPO_ROOT = os.path.dirname(PARENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figs")
PAPER_FIG_DIR = os.path.join(REPO_ROOT, "paper", "figs")

from model_evaluation.hw_configs import build_iso_resource_baselines, load_hw_params
from model_evaluation.layer_runner import simulate_layer
from model_evaluation.llm_profiles import llama_3_2_1b

ARCH_ORDER = ["FP16_Unfused", "FP8_Unfused", "NVFP4_Unfused", "Log8LLM_Full"]
ARCH_LABELS = {
    "FP16_Unfused": "FP16\nUnfused",
    "FP8_Unfused": "FP8\nUnfused",
    "NVFP4_Unfused": "NVFP4\nUnfused",
    "Log8LLM_Full": "Log8LLM\n(Ours)",
}
ARCH_COLORS = {
    "FP16_Unfused": "#636363",
    "FP8_Unfused": "#3182bd",
    "NVFP4_Unfused": "#e6550d",
    "Log8LLM_Full": "#2ca02c",
}


def _read_csv(name: str) -> List[Dict[str, str]]:
    path = os.path.join(OUTPUT_DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.4,
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        out = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_1_iso_baselines() -> None:
    rows = [r for r in _read_csv("exp4_1_iso_baselines.csv") if r["model"] == "Llama-3.2-1B"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))

    for col_idx, phase in enumerate(["Prefill", "Decode"]):
        sub = {r["arch"]: r for r in rows if r["phase"] == phase}
        x = np.arange(len(ARCH_ORDER))

        e_logic = [float(sub[a]["e_logic_uJ_per_tok"]) for a in ARCH_ORDER]
        e_sram = [float(sub[a]["e_sram_uJ_per_tok"]) for a in ARCH_ORDER]
        e_dram = [float(sub[a]["e_dram_uJ_per_tok"]) for a in ARCH_ORDER]

        ax_top = axes[0, col_idx]
        ax_top.bar(x, e_logic, width=0.55, label="Logic", color="#4c72b0")
        ax_top.bar(x, e_sram, width=0.55, bottom=e_logic, label="288KB SRAM (Dyn+Leak)", color="#dd8452")
        bot = np.array(e_logic) + np.array(e_sram)
        ax_top.bar(x, e_dram, width=0.55, bottom=bot, label="Off-chip LPDDR5", color="#c44e52")
        ax_top.set_xticks(x)
        ax_top.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER])
        ax_top.set_ylabel("Energy / Token (uJ/tok)")
        seq = "L=512" if phase == "Prefill" else "N_KV=1024"
        ax_top.set_title(f"{phase} ({seq}) Total Energy Breakdown")
        for i, a in enumerate(ARCH_ORDER):
            tot = float(sub[a]["e_total_uJ_per_tok"])
            ax_top.text(i, tot * 1.02, f"{tot:.1f}", ha="center", va="bottom", fontsize=7.5)
        if col_idx == 0:
            ax_top.legend(loc="upper right")

        ax_bot = axes[1, col_idx]
        ax_bot.bar(x, e_logic, width=0.55, label="Logic", color="#4c72b0")
        ax_bot.bar(x, e_sram, width=0.55, bottom=e_logic, label="288KB SRAM", color="#dd8452")
        ax_bot.set_xticks(x)
        ax_bot.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER])
        ax_bot.set_ylabel("On-Chip Energy / Token (uJ/tok)")
        ax_bot.set_title(f"{phase} On-Chip Energy (Logic + SRAM)")
        for i, a in enumerate(ARCH_ORDER):
            oc = float(sub[a]["e_onchip_uJ_per_tok"])
            spd = float(sub[a]["speedup_vs_fp16"])
            ax_bot.text(i, oc * 1.02, f"{oc:.1f}\n({spd:.2f}x)", ha="center", va="bottom", fontsize=7.5)
        if col_idx == 0:
            ax_bot.legend(loc="upper right")

    fig.suptitle("Exp 4.1: Llama-3.2-1B Iso-Resource Comparison (256 MACs @ 600 MHz, 288 KB SRAM, LPDDR5)", y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig4_1_iso_baselines")


def plot_fig4_2_context_scaling() -> None:
    rows = _read_csv("exp4_2_context_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    seq_lens = [128, 256, 512, 1024, 2048, 4096]
    x = np.arange(len(seq_lens))

    # Left: Prefill Attention DRAM Traffic (shows 288 KB TCDM spill cliff at L > 384)
    ax0 = axes[0]
    for arch in ARCH_ORDER:
        y = [
            float([r for r in rows if r["phase"] == "Prefill" and r["arch"] == arch and int(r["seq_len"]) == L][0]["attn_dram_MB"])
            for L in seq_lens
        ]
        ax0.plot(x, y, marker="o", linewidth=2, label=arch, color=ARCH_COLORS[arch])
    ax0.axvline(1.5, color="black", linestyle=":", linewidth=1.2)
    ax0.text(1.55, ax0.get_ylim()[1] * 0.75 if ax0.get_ylim()[1] > 0 else 10, "288 KB TCDM\nSpill (L>384)", fontsize=7.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels([str(s) for s in seq_lens])
    ax0.set_xlabel("Prefill Sequence Length L")
    ax0.set_ylabel("Attention DRAM Traffic (MB)")
    ax0.set_title("Prefill Attention DRAM Spill Scaling")
    ax0.legend(loc="upper left")

    # Right: Decode Energy per Token vs N_KV
    ax1 = axes[1]
    for arch in ARCH_ORDER:
        y = [
            float([r for r in rows if r["phase"] == "Decode" and r["arch"] == arch and int(r["seq_len"]) == L][0]["e_total_uJ_per_tok"])
            for L in seq_lens
        ]
        ax1.plot(x, y, marker="s", linewidth=2, label=arch, color=ARCH_COLORS[arch])
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(s) for s in seq_lens])
    ax1.set_xlabel("Decode KV-Cache Length N_KV")
    ax1.set_ylabel("Decode Energy / Token (uJ/tok)")
    ax1.set_title("Decode Total Energy Scaling")
    ax1.legend(loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig4_2_context_scaling")


def plot_fig4_3_ablation_ladder() -> None:
    rows = _read_csv("exp4_3_ablation_ladder.csv")
    steps = ["Log8_Seq", "Log8_PingPong", "Log8_Fused_AutoDV"]
    labels = ["Seq\nBase", "+PingPong\n(addr[18])", "+Fused SFU\n& Auto-dv"]
    x = np.arange(len(steps))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for idx, phase in enumerate(["Prefill", "Decode"]):
        sub = {r["arch"]: r for r in rows if r["phase"] == phase}
        lat = [float(sub[s]["latency_ms"]) for s in steps]
        eng = [float(sub[s]["e_total_uJ_per_tok"]) for s in steps]
        spd = [float(sub[s]["speedup_vs_seq"]) for s in steps]

        ax = axes[idx]
        bars = ax.bar(x - 0.18, lat, width=0.34, color="#4c72b0", label="Latency (ms)")
        ax2 = ax.twinx()
        ax2.plot(x + 0.18, eng, marker="o", color="#c44e52", linewidth=2, label="Energy (uJ/tok)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Latency (ms)", color="#4c72b0")
        ax2.set_ylabel("Energy (uJ/tok)", color="#c44e52")
        ax.set_title(f"{phase} Internal Ablation (log8llm_top.sv)")
        for i, b in enumerate(bars):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02, f"{spd[i]:.2f}x", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, "fig4_3_ablation_ladder")


def plot_fig4_4_bw_sensitivity() -> None:
    rows = _read_csv("exp4_4_bw_sensitivity.csv")
    bws = [8.0, 12.8, 16.0, 25.6, 32.0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    for idx, phase in enumerate(["Prefill", "Decode"]):
        ax = axes[idx]
        for arch in ARCH_ORDER:
            y = [
                float([r for r in rows if r["phase"] == phase and r["arch"] == arch and abs(float(r["dram_bw_gbps"]) - bw) < 1e-6][0]["tok_per_s"])
                for bw in bws
            ]
            ax.plot(bws, y, marker="o", linewidth=2, label=arch, color=ARCH_COLORS[arch])
        ax.set_xlabel("Off-Chip DRAM Bandwidth (GB/s)")
        ax.set_ylabel("Throughput (tokens/s)")
        ax.set_title(f"{phase} Throughput vs. DRAM Bandwidth")
        ax.legend(loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig4_4_bw_sensitivity")


def _draw_normalized_stacked_panel(
    ax: plt.Axes,
    rows: List[Dict[str, str]],
    models: List[str],
    phase: str,
    title: str,
    onchip_only: bool = False,
) -> None:
    """Draw an OFQ-LLM Fig. 17-style normalized stacked bar chart with Geomean."""
    short_names = {
        "FP16_Unfused": "FP16",
        "FP8_Unfused": "FP8",
        "NVFP4_Unfused": "NVFP4",
        "Log8LLM_Full": "Log8LLM",
    }
    group_labels = models + ["Geomean"]

    xs, tick_labels, is_ours = [], [], []
    dram_vals, sram_vals, logic_vals, tot_vals = [], [], [], []
    sep_xs = []

    stride = len(ARCH_ORDER) + 1.0
    for g_idx, m_name in enumerate(group_labels):
        base_x = g_idx * stride
        if g_idx > 0:
            sep_xs.append(base_x - 1.0)
        for a_idx, arch in enumerate(ARCH_ORDER):
            x_pos = base_x + a_idx
            xs.append(x_pos)
            tick_labels.append(short_names[arch])
            is_ours.append(arch == "Log8LLM_Full")

            if m_name != "Geomean":
                base_r = [r for r in rows if r["model"] == m_name and r["phase"] == phase and r["arch"] == "FP16_Unfused"][0]
                cur_r = [r for r in rows if r["model"] == m_name and r["phase"] == phase and r["arch"] == arch][0]
                denom = float(base_r["e_onchip_uJ_per_tok"] if onchip_only else base_r["e_total_uJ_per_tok"])
                d_v = 0.0 if onchip_only else float(cur_r["e_dram_uJ_per_tok"]) / denom
                s_v = float(cur_r["e_sram_uJ_per_tok"]) / denom
                l_v = float(cur_r["e_logic_uJ_per_tok"]) / denom
                dram_vals.append(d_v)
                sram_vals.append(s_v)
                logic_vals.append(l_v)
                tot_vals.append(d_v + s_v + l_v)
            else:
                per_m_d, per_m_s, per_m_l, per_m_t = [], [], [], []
                for mm in models:
                    base_r = [r for r in rows if r["model"] == mm and r["phase"] == phase and r["arch"] == "FP16_Unfused"][0]
                    cur_r = [r for r in rows if r["model"] == mm and r["phase"] == phase and r["arch"] == arch][0]
                    denom = float(base_r["e_onchip_uJ_per_tok"] if onchip_only else base_r["e_total_uJ_per_tok"])
                    d_v = 0.0 if onchip_only else float(cur_r["e_dram_uJ_per_tok"]) / denom
                    s_v = float(cur_r["e_sram_uJ_per_tok"]) / denom
                    l_v = float(cur_r["e_logic_uJ_per_tok"]) / denom
                    per_m_d.append(d_v)
                    per_m_s.append(s_v)
                    per_m_l.append(l_v)
                    per_m_t.append(d_v + s_v + l_v)
                gmean_tot = float(np.exp(np.mean(np.log(per_m_t))))
                mean_sum = float(np.mean(per_m_t))
                scale = gmean_tot / mean_sum if mean_sum > 0 else 1.0
                dram_vals.append(float(np.mean(per_m_d)) * scale)
                sram_vals.append(float(np.mean(per_m_s)) * scale)
                logic_vals.append(float(np.mean(per_m_l)) * scale)
                tot_vals.append(gmean_tot)

    x_arr = np.array(xs)
    d_arr = np.array(dram_vals)
    s_arr = np.array(sram_vals)
    l_arr = np.array(logic_vals)

    w = 0.72
    if not onchip_only:
        ax.bar(x_arr, d_arr, width=w, color="#2b5c78", label="DRAM")
    ax.bar(x_arr, s_arr, width=w, bottom=d_arr, color="#1f9e75", label="288KB SRAM")
    ax.bar(x_arr, l_arr, width=w, bottom=d_arr + s_arr, color="#82cc4f", label="Logic")

    for sx in sep_xs:
        ax.axvline(sx, color="#444444", linestyle="--", linewidth=0.9)

    for i, (xp, tot, ours) in enumerate(zip(xs, tot_vals, is_ours)):
        if ours:
            ax.text(xp, tot + 0.025, f"{tot:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#c00000")

    ax.set_xticks(x_arr)
    ax.set_xticklabels(tick_labels, rotation=90, fontsize=7.5)
    for tick, ours in zip(ax.get_xticklabels(), is_ours):
        if ours:
            tick.set_color("#c00000")
            tick.set_fontweight("bold")

    for g_idx, m_name in enumerate(group_labels):
        cx = g_idx * stride + (len(ARCH_ORDER) - 1) / 2.0
        ax.text(
            cx, -0.34, m_name,
            transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, fontweight="bold",
        )

    ax.set_ylim(0.0, 1.16)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax.set_ylabel("Normalized Energy")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=(2 if onchip_only else 3), frameon=True, fontsize=7.5)


def plot_fig4_5_normalized_multi_model() -> None:
    """OFQ-LLM Fig. 17-style Normalized Energy & Speedup across 4 LLMs + Geomean."""
    rows = _read_csv("exp4_1_iso_baselines.csv")
    models = ["Llama-3.2-1B", "Qwen2.5-1.5B", "Llama-3.2-3B", "Llama-3.1-8B"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))

    _draw_normalized_stacked_panel(
        axes[0, 0], rows, models, "Prefill",
        "Prefill (L=512) Normalized Total Energy (FP16 = 1.0)", onchip_only=False,
    )
    _draw_normalized_stacked_panel(
        axes[0, 1], rows, models, "Decode",
        "Decode (N_KV=1024) Normalized Total Energy (FP16 = 1.0)", onchip_only=False,
    )
    _draw_normalized_stacked_panel(
        axes[1, 0], rows, models, "Prefill",
        "Prefill (L=512) Normalized On-Chip Energy (FP16 On-Chip = 1.0)", onchip_only=True,
    )

    # Bottom-Right: Decode Normalized Speedup across 4 LLMs + Geomean
    ax_sp = axes[1, 1]
    group_labels = models + ["Geomean"]
    x_g = np.arange(len(group_labels))
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(ARCH_ORDER))
    short_legend = {
        "FP16_Unfused": "FP16 Unfused",
        "FP8_Unfused": "FP8 Unfused",
        "NVFP4_Unfused": "NVFP4 Unfused",
        "Log8LLM_Full": "Log8LLM (Ours)",
    }

    for a_idx, arch in enumerate(ARCH_ORDER):
        vals = []
        for m_name in models:
            r = [x for x in rows if x["model"] == m_name and x["phase"] == "Decode" and x["arch"] == arch][0]
            vals.append(float(r["speedup_vs_fp16"]))
        gmean = float(np.exp(np.mean(np.log(vals))))
        vals.append(gmean)
        bars = ax_sp.bar(x_g + offsets[a_idx], vals, width=bar_w, label=short_legend[arch], color=ARCH_COLORS[arch])
        if arch == "Log8LLM_Full":
            for b, v in zip(bars, vals):
                ax_sp.text(
                    b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f}x",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#2ca02c",
                )

    for g_idx in range(1, len(group_labels)):
        ax_sp.axvline(g_idx - 0.5, color="#444444", linestyle="--", linewidth=0.9)

    ax_sp.set_xticks(x_g)
    ax_sp.set_xticklabels(group_labels, fontsize=8, fontweight="bold")
    ax_sp.set_ylim(0.0, 4.95)
    ax_sp.set_ylabel("Normalized Speedup (x)")
    ax_sp.set_title("Decode (N_KV=1024) Normalized Speedup (FP16 = 1.0x)")
    ax_sp.legend(loc="upper center", ncol=2, fontsize=7.5, frameon=True)

    fig.suptitle(
        "Multi-Model Normalized Energy & Speedup (ASAP7 7nm @ 600 MHz, 256 MACs, 288 KB SRAM, LPDDR5 25.6 GB/s)",
        y=1.01, fontsize=10.5, fontweight="bold",
    )
    fig.tight_layout(h_pad=3.2)
    _save_fig(fig, "fig4_5_normalized_energy_speedup")


def _compute_fig01_data() -> Tuple[Dict[str, Dict[str, Dict[str, float]]], List[int], Dict[str, List[float]]]:
    """Load exact calibrated Llama-3.2-1B (LPDDR5 25.6 GB/s) data for Fig. 1."""
    exp41_rows = [
        r for r in _read_csv("exp4_1_iso_baselines.csv")
        if r["model"] == "Llama-3.2-1B" and abs(float(r["dram_bw_gbps"]) - 25.6) < 1e-6
    ]
    energy_data: Dict[str, Dict[str, Dict[str, float]]] = {}
    for phase in ("Prefill", "Decode"):
        sub = {r["arch"]: r for r in exp41_rows if r["phase"] == phase}
        fp16_tot = float(sub["FP16_Unfused"]["e_total_uJ_per_tok"])
        energy_data[phase] = {}
        for arch in ("FP16_Unfused", "FP8_Unfused"):
            r = sub[arch]
            e_dram = float(r["e_dram_uJ_per_tok"])
            e_sram = float(r["e_sram_uJ_per_tok"])
            e_logic = float(r["e_logic_uJ_per_tok"])
            e_tot = float(r["e_total_uJ_per_tok"])
            energy_data[phase][arch] = {
                "dram_pct_fp16": 100.0 * e_dram / fp16_tot,
                "sram_pct_fp16": 100.0 * e_sram / fp16_tot,
                "logic_pct_fp16": 100.0 * e_logic / fp16_tot,
                "tot_pct_fp16": 100.0 * e_tot / fp16_tot,
                "dram_share_pct": 100.0 * e_dram / e_tot,
            }

    exp42_rows = [
        r for r in _read_csv("exp4_2_context_scaling.csv")
        if r["model"] == "Llama-3.2-1B"
        and r["phase"] == "Prefill"
        and abs(float(r["dram_bw_gbps"]) - 25.6) < 1e-6
    ]
    exp42_map = {(r["arch"], int(r["seq_len"])): float(r["attn_dram_MB"]) for r in exp42_rows}

    params = load_hw_params()
    baselines = {
        a.name: a for a in build_iso_resource_baselines(params, dram_std="lpddr5_6400")
    }
    model = llama_3_2_1b()
    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    attn_curves: Dict[str, List[float]] = {
        "FP16_Unfused": [],
        "NVFP4_Unfused": [],
        "Log8LLM_Full": [],
    }
    for L in seq_lens:
        for arch_name in attn_curves:
            stages, _ = simulate_layer(model, baselines[arch_name], M=L, N_kv=L, is_decode=False)
            attn_mb = stages["2_Attention"].scaled(float(model.num_layers)).dram_total_bytes / (1024.0 * 1024.0)
            if (arch_name, L) in exp42_map:
                assert abs(attn_mb - exp42_map[(arch_name, L)]) < 1e-3
            attn_curves[arch_name].append(attn_mb)

    return energy_data, seq_lens, attn_curves


def plot_fig01_motivation(out_pdf: str = os.path.join(PAPER_FIG_DIR, "fig01_motivation.pdf")) -> None:
    """Generate clean 1-column IEEE motivation figure (FP16/FP8 energy + attention DRAM wall)."""
    energy_data, seq_lens, attn_curves = _compute_fig01_data()

    rc_ieee_1col = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.7,
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
    }

    with plt.rc_context(rc_ieee_1col):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2,
            figsize=(3.50, 1.95),
            gridspec_kw={"width_ratios": [0.94, 1.18]},
        )

        # ---- Panel (a): Token Energy Breakdown (FP16 vs FP8 only) ----
        xs = np.array([0.0, 0.58, 1.48, 2.06])
        bar_w = 0.49
        pairs = [
            ("Prefill", "FP16_Unfused"),
            ("Prefill", "FP8_Unfused"),
            ("Decode", "FP16_Unfused"),
            ("Decode", "FP8_Unfused"),
        ]
        dram_v = np.array([energy_data[p][a]["dram_pct_fp16"] for p, a in pairs])
        sram_v = np.array([energy_data[p][a]["sram_pct_fp16"] for p, a in pairs])
        logic_v = np.array([energy_data[p][a]["logic_pct_fp16"] for p, a in pairs])
        tot_v = np.array([energy_data[p][a]["tot_pct_fp16"] for p, a in pairs])
        share_v = np.array([energy_data[p][a]["dram_share_pct"] for p, a in pairs])

        # Colorblind-safe Okabe-Ito palette
        c_dram = "#D55E00"
        c_sram = "#0072B2"
        c_logic = "#009E73"

        ax_a.bar(xs, dram_v, width=bar_w, color=c_dram, edgecolor="black", linewidth=0.4, label="DRAM", zorder=3)
        ax_a.bar(xs, sram_v, width=bar_w, bottom=dram_v, color=c_sram, edgecolor="black", linewidth=0.4, label="SRAM", zorder=3)
        ax_a.bar(xs, logic_v, width=bar_w, bottom=dram_v + sram_v, color=c_logic, edgecolor="black", linewidth=0.4, label="Logic", zorder=3)

        ax_a.axvline(1.03, color="#888888", linestyle="--", linewidth=0.65, zorder=2)

        for xi, tv, dv, sv in zip(xs, tot_v, dram_v, share_v):
            lbl = "100%" if abs(tv - 100.0) < 0.05 else f"{tv:.1f}%"
            ax_a.text(xi, tv + 1.8, lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#111111")
            if dv >= 35.0:
                in_lbl = f"{sv:.1f}%\nDRAM"
                ax_a.text(xi, dv * 0.48, in_lbl, ha="center", va="center", fontsize=4.6, fontweight="bold", color="white", zorder=4)

        ax_a.text(0.29, 121.5, "Prefill\n($L{=}4096$)", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#1F3B5C")
        ax_a.text(1.77, 121.5, "Decode\n($N_{\\mathrm{KV}}{=}4096$)", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#1F3B5C")

        ax_a.set_xticks(xs)
        ax_a.set_xticklabels(["FP16", "FP8", "FP16", "FP8"], fontsize=6.5)
        ax_a.tick_params(axis="x", pad=2, length=2.5)
        ax_a.tick_params(axis="y", pad=2, length=2.5)
        ax_a.set_xlim(-0.39, 2.45)
        ax_a.set_ylim(0, 154)
        ax_a.set_yticks([0, 25, 50, 75, 100])
        ax_a.set_ylabel("Norm. Energy (%)", labelpad=2)
        ax_a.set_title("(a) Energy Breakdown", pad=4)
        ax_a.grid(True, axis="y", zorder=0)
        ax_a.set_axisbelow(True)
        ax_a.legend(
            loc="upper center",
            ncol=3,
            fontsize=5.5,
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
            handlelength=0.8,
            handletextpad=0.25,
            columnspacing=0.5,
            borderpad=0.2,
        )

        # ---- Panel (b): Attention Memory Wall ----
        x_idx = np.arange(len(seq_lens))
        ax_b.plot(
            x_idx, attn_curves["FP16_Unfused"],
            color="#4D4D4D", linestyle="--", marker="s", markersize=3.0, linewidth=1.2,
            label="FP16 Unfused", zorder=3,
        )
        ax_b.plot(
            x_idx, attn_curves["NVFP4_Unfused"],
            color="#D55E00", linestyle="--", marker="^", markersize=3.3, linewidth=1.2,
            label="4-bit Unfused (NVFP4)", zorder=4,
        )
        ax_b.plot(
            x_idx, attn_curves["Log8LLM_Full"],
            color="#0072B2", linestyle="-", marker="o", markersize=3.0, linewidth=1.5,
            label="4-bit FlashAttention\n(No S/P Spill)", zorder=5,
        )

        ax_b.set_yscale("log")
        ax_b.set_xlim(-0.40, len(seq_lens) - 0.60)
        ax_b.set_ylim(2.0, 4.0e6)
        ax_b.set_xticks([0, 2, 5, 7])
        ax_b.set_xticklabels(["128", "512", "4K", "16K"], fontsize=6.6)
        ax_b.set_xticks(x_idx, minor=True)
        ax_b.set_yticks([1e1, 1e3, 1e5])
        ax_b.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=10))
        ax_b.yaxis.set_minor_formatter(NullFormatter())
        ax_b.tick_params(axis="x", which="both", pad=2, length=2.5)
        ax_b.tick_params(axis="y", which="major", pad=1.5, length=2.5)
        ax_b.tick_params(axis="y", which="minor", length=1.5)
        ax_b.set_xlabel("Sequence Length $L$", labelpad=2)
        ax_b.set_ylabel("Attn. DRAM Traffic (MB)", labelpad=2)
        ax_b.set_title("(b) Attn. Memory Wall", pad=4)
        ax_b.grid(True, which="both", axis="both", zorder=0)
        ax_b.set_axisbelow(True)

        # Subtle slope callouts strictly in empty whitespace
        ax_b.text(5.8, 1.5e4, "$O(L^2)$", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#D55E00")
        ax_b.text(5.8, 1.1e2, "$O(L)$", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#0072B2")

        ax_b.legend(
            loc="upper left",
            fontsize=5.5,
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
            handlelength=1.45,
            handletextpad=0.35,
            labelspacing=0.24,
            borderpad=0.25,
        )

        fig.tight_layout(pad=0.35, w_pad=0.75)
        os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def plot_fig12_system_e2e(
    out_pdf: str = os.path.join(PAPER_FIG_DIR, "fig12_system_e2e.pdf"),
    preview_png: str = None,
) -> None:
    """Generate clean IEEE TCAS-I double-column 3x2 system-level figure:
    Columns: Left = Prefill (L = 4096), Right = Decode (M = 1, N_KV = 4096).
    Row (a): Speedup (vs. FP16)
    Row (b): Normalized Total System Energy Breakdown (Logic / 288-KB SRAM / LPDDR5 DRAM)
    Row (c): Normalized On-Chip Energy Breakdown (MAC Array / 288-KB SRAM / Other)
    Models: Llama-3.2-1B, SmolLM2-1.7B, Qwen3-1.7B, and Geomean.
    """
    rows = _read_csv("exp4_1_iso_baselines.csv")
    models = ["Llama-3.2-1B", "SmolLM2-1.7B", "Qwen3-1.7B"]
    model_disp = {
        "Llama-3.2-1B": "Llama-3.2-1B",
        "SmolLM2-1.7B": "SmolLM2-1.7B",
        "Qwen3-1.7B": "Qwen3-1.7B",
        "Geomean": "Geomean",
    }
    group_labels = models + ["Geomean"]

    arch_short = {
        "FP16_Unfused": "FP16",
        "FP8_Unfused": "FP8",
        "NVFP4_Unfused": "NVFP4",
        "Log8LLM_Full": "Log8LLM",
    }
    arch_legend = {
        "FP16_Unfused": "FP16 (SoftEx)",
        "FP8_Unfused": "FP8 (SoftEx)",
        "NVFP4_Unfused": "NVFP4 (SoftEx)",
        "Log8LLM_Full": "Log8LLM (Ours)",
    }
    arch_colors = {
        "FP16_Unfused": "#2B2B2B",
        "FP8_Unfused": "#969696",
        "NVFP4_Unfused": "#9E7CC1",
        "Log8LLM_Full": "#D97A2B",
    }
    # Row (b): Total System Energy breakdown colors
    c_logic = "#3B75AF"
    c_sram = "#BDD7EE"
    c_dram = "#E6A96B"
    # Row (c): On-Chip Energy breakdown colors (MAC Array / 288-KB SRAM / Other)
    c_mac = "#2166AC"
    c_sram_oc = "#A6D854"
    c_other = "#92C5DE"

    rc_ieee_2col = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.75,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
    }

    with plt.rc_context(rc_ieee_2col):
        fig, axes = plt.subplots(
            3, 2,
            figsize=(7.16, 4.55),
            gridspec_kw={"height_ratios": [1.0, 1.0, 1.0], "hspace": 0.34, "wspace": 0.13},
        )

        phases = [
            ("Prefill", "Prefill ($L = 4096$)"),
            ("Decode", "Decode ($M = 1,\\ N_{\\mathrm{KV}} = 4096$)"),
        ]

        n_arch = len(ARCH_ORDER)
        stride = n_arch + 0.85
        bar_w = 0.76

        for col_idx, (phase, col_title) in enumerate(phases):
            ax_sp = axes[0, col_idx]
            ax_en = axes[1, col_idx]
            ax_oc = axes[2, col_idx]

            xs_all, xlabels_all, is_ours_all = [], [], []
            sp_vals = []
            l_vals, s_vals, d_vals, tot_vals = [], [], [], []
            oc_mac, oc_smq, oc_unc, oc_srm, oc_tot = [], [], [], [], []
            sep_xs = []
            group_centers = []

            for g_idx, g_name in enumerate(group_labels):
                base_x = g_idx * stride
                group_centers.append(base_x + (n_arch - 1) / 2.0)
                if g_idx > 0:
                    sep_xs.append(base_x - 0.925)

                for a_idx, arch in enumerate(ARCH_ORDER):
                    xp = base_x + a_idx
                    xs_all.append(xp)
                    xlabels_all.append(arch_short[arch])
                    is_ours_all.append(arch == "Log8LLM_Full")

                    if g_name != "Geomean":
                        fp16_r = [r for r in rows if r["model"] == g_name and r["phase"] == phase and r["arch"] == "FP16_Unfused"][0]
                        cur_r = [r for r in rows if r["model"] == g_name and r["phase"] == phase and r["arch"] == arch][0]
                        sp = float(fp16_r["latency_ms"]) / float(cur_r["latency_ms"])
                        denom = float(fp16_r["e_total_uJ_per_tok"])
                        lv = float(cur_r["e_logic_uJ_per_tok"]) / denom
                        sv = float(cur_r["e_sram_uJ_per_tok"]) / denom
                        dv = float(cur_r["e_dram_uJ_per_tok"]) / denom
                        sp_vals.append(sp)
                        l_vals.append(lv)
                        s_vals.append(sv)
                        d_vals.append(dv)
                        tot_vals.append(lv + sv + dv)

                        denom_oc = float(fp16_r["e_onchip_uJ_per_tok"])
                        mv = float(cur_r["e_mac_uJ_per_tok"]) / denom_oc
                        qv = (float(cur_r["e_sm_sfu_uJ_per_tok"]) + float(cur_r["e_quant_uJ_per_tok"])) / denom_oc
                        uv = float(cur_r["e_uncore_uJ_per_tok"]) / denom_oc
                        srv = float(cur_r["e_sram_uJ_per_tok"]) / denom_oc
                        oc_mac.append(mv)
                        oc_smq.append(qv)
                        oc_unc.append(uv)
                        oc_srm.append(srv)
                        oc_tot.append(mv + qv + uv + srv)
                    else:
                        per_sp, per_l, per_s, per_d, per_t = [], [], [], [], []
                        per_m, per_q, per_u, per_sr, per_ot = [], [], [], [], []
                        for mm in models:
                            fp16_r = [r for r in rows if r["model"] == mm and r["phase"] == phase and r["arch"] == "FP16_Unfused"][0]
                            cur_r = [r for r in rows if r["model"] == mm and r["phase"] == phase and r["arch"] == arch][0]
                            per_sp.append(float(fp16_r["latency_ms"]) / float(cur_r["latency_ms"]))
                            denom = float(fp16_r["e_total_uJ_per_tok"])
                            lv = float(cur_r["e_logic_uJ_per_tok"]) / denom
                            sv = float(cur_r["e_sram_uJ_per_tok"]) / denom
                            dv = float(cur_r["e_dram_uJ_per_tok"]) / denom
                            per_l.append(lv)
                            per_s.append(sv)
                            per_d.append(dv)
                            per_t.append(lv + sv + dv)

                            denom_oc = float(fp16_r["e_onchip_uJ_per_tok"])
                            mv = float(cur_r["e_mac_uJ_per_tok"]) / denom_oc
                            qv = (float(cur_r["e_sm_sfu_uJ_per_tok"]) + float(cur_r["e_quant_uJ_per_tok"])) / denom_oc
                            uv = float(cur_r["e_uncore_uJ_per_tok"]) / denom_oc
                            srv = float(cur_r["e_sram_uJ_per_tok"]) / denom_oc
                            per_m.append(mv)
                            per_q.append(qv)
                            per_u.append(uv)
                            per_sr.append(srv)
                            per_ot.append(mv + qv + uv + srv)

                        gm_sp = float(np.exp(np.mean(np.log(per_sp))))
                        gm_tot = float(np.exp(np.mean(np.log(per_t))))
                        mean_tot = float(np.mean(per_t))
                        sc = gm_tot / mean_tot if mean_tot > 0 else 1.0
                        sp_vals.append(gm_sp)
                        l_vals.append(float(np.mean(per_l)) * sc)
                        s_vals.append(float(np.mean(per_s)) * sc)
                        d_vals.append(float(np.mean(per_d)) * sc)
                        tot_vals.append(gm_tot)

                        gm_ot = float(np.exp(np.mean(np.log(per_ot))))
                        mean_ot = float(np.mean(per_ot))
                        sc_o = gm_ot / mean_ot if mean_ot > 0 else 1.0
                        oc_mac.append(float(np.mean(per_m)) * sc_o)
                        oc_smq.append(float(np.mean(per_q)) * sc_o)
                        oc_unc.append(float(np.mean(per_u)) * sc_o)
                        oc_srm.append(float(np.mean(per_sr)) * sc_o)
                        oc_tot.append(gm_ot)

            x_arr = np.array(xs_all)
            l_arr = np.array(l_vals)
            s_arr = np.array(s_vals)
            d_arr = np.array(d_vals)
            om_arr = np.array(oc_mac)
            oq_arr = np.array(oc_smq)
            ou_arr = np.array(oc_unc)
            os_arr = np.array(oc_srm)
            gm_start = len(models) * n_arch

            # ---- Row (a): Speedup ----
            for a_idx, arch in enumerate(ARCH_ORDER):
                idx_a = [i for i in range(len(xs_all)) if (i % n_arch) == a_idx]
                ax_sp.bar(
                    x_arr[idx_a],
                    [sp_vals[i] for i in idx_a],
                    width=bar_w,
                    color=arch_colors[arch],
                    edgecolor="black",
                    linewidth=0.5,
                    label=arch_legend[arch] if col_idx == 0 else None,
                    zorder=3,
                )
            ax_sp.axhline(1.0, color="#666666", linestyle=":", linewidth=0.7, zorder=2)
            for s_idx, sx in enumerate(sep_xs):
                ls = "--" if s_idx == len(sep_xs) - 1 else ":"
                lw = 0.85 if s_idx == len(sep_xs) - 1 else 0.55
                ax_sp.axvline(sx, color="#555555", linestyle=ls, linewidth=lw, zorder=2)

            y_top_sp = 1.88 if phase == "Prefill" else 4.75
            y_off_sp = 0.04 if phase == "Prefill" else 0.11
            for i, (xp, val, ours) in enumerate(zip(xs_all, sp_vals, is_ours_all)):
                is_nv4 = (i % n_arch) == 2
                if i >= gm_start or ours or (is_nv4 and phase == "Prefill"):
                    ax_sp.text(
                        xp, val + y_off_sp, f"{val:.2f}x",
                        ha="center", va="bottom", rotation=90,
                        fontsize=6.3, fontweight=("bold" if ours else "normal"),
                        color=("#B24A00" if ours else "#333333"),
                    )

            ax_sp.set_xlim(xs_all[0] - 0.7, xs_all[-1] + 0.7)
            ax_sp.set_ylim(0.0, y_top_sp)
            ax_sp.set_yticks([0.0, 0.5, 1.0, 1.5] if phase == "Prefill" else [0.0, 1.0, 2.0, 3.0, 4.0])
            ax_sp.set_xticks(x_arr)
            ax_sp.set_xticklabels([])
            ax_sp.tick_params(axis="x", length=0)
            ax_sp.tick_params(axis="y", pad=2, length=2.5)
            ax_sp.grid(True, axis="y", zorder=0)
            ax_sp.set_axisbelow(True)
            ax_sp.set_title(col_title, pad=6.0)
            if col_idx == 0:
                ax_sp.set_ylabel("Speedup (vs. FP16)", fontweight="bold", labelpad=3)

            # ---- Row (b): Normalized Total System Energy Breakdown ----
            ax_en.bar(
                x_arr, l_arr, width=bar_w, color=c_logic, edgecolor="black", linewidth=0.45,
                label="Logic" if col_idx == 0 else None, zorder=3,
            )
            ax_en.bar(
                x_arr, s_arr, width=bar_w, bottom=l_arr, color=c_sram, edgecolor="black", linewidth=0.45,
                label="288-KB SRAM" if col_idx == 0 else None, zorder=3,
            )
            ax_en.bar(
                x_arr, d_arr, width=bar_w, bottom=l_arr + s_arr, color=c_dram, edgecolor="black", linewidth=0.45,
                label="LPDDR5 DRAM" if col_idx == 0 else None, zorder=3,
            )
            for s_idx, sx in enumerate(sep_xs):
                ls = "--" if s_idx == len(sep_xs) - 1 else ":"
                lw = 0.85 if s_idx == len(sep_xs) - 1 else 0.55
                ax_en.axvline(sx, color="#555555", linestyle=ls, linewidth=lw, zorder=2)

            for i, (xp, tv, ours) in enumerate(zip(xs_all, tot_vals, is_ours_all)):
                is_nv4 = (i % n_arch) == 2
                if i >= gm_start or ours or (is_nv4 and phase == "Prefill"):
                    ax_en.text(
                        xp, tv + 0.028, f"{tv:.2f}",
                        ha="center", va="bottom", rotation=90,
                        fontsize=6.3, fontweight=("bold" if ours else "normal"),
                        color=("#B24A00" if ours else "#333333"),
                    )

            ax_en.set_xlim(xs_all[0] - 0.7, xs_all[-1] + 0.7)
            ax_en.set_ylim(0.0, 1.35)
            ax_en.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax_en.set_xticks(x_arr)
            ax_en.set_xticklabels([])
            ax_en.tick_params(axis="x", length=0)
            ax_en.tick_params(axis="y", pad=2, length=2.5)
            ax_en.grid(True, axis="y", zorder=0)
            ax_en.set_axisbelow(True)
            if col_idx == 0:
                ax_en.set_ylabel("Norm. Total Energy", fontweight="bold", labelpad=3)

            # ---- Row (c): Normalized On-Chip Energy Breakdown (MAC Array / 288-KB SRAM / Other) ----
            o_other_arr = oq_arr + ou_arr
            ax_oc.bar(
                x_arr, om_arr, width=bar_w, color=c_mac, edgecolor="black", linewidth=0.45,
                label="MAC Array" if col_idx == 0 else None, zorder=3,
            )
            ax_oc.bar(
                x_arr, os_arr, width=bar_w, bottom=om_arr, color=c_sram_oc, edgecolor="black", linewidth=0.45,
                label="288-KB SRAM" if col_idx == 0 else None, zorder=3,
            )
            ax_oc.bar(
                x_arr, o_other_arr, width=bar_w, bottom=om_arr + os_arr, color=c_other, edgecolor="black", linewidth=0.45,
                label="Other" if col_idx == 0 else None, zorder=3,
            )
            for s_idx, sx in enumerate(sep_xs):
                ls = "--" if s_idx == len(sep_xs) - 1 else ":"
                lw = 0.85 if s_idx == len(sep_xs) - 1 else 0.55
                ax_oc.axvline(sx, color="#555555", linestyle=ls, linewidth=lw, zorder=2)

            for i, (xp, tv, ours) in enumerate(zip(xs_all, oc_tot, is_ours_all)):
                is_nv4 = (i % n_arch) == 2
                if i >= gm_start or ours or is_nv4:
                    ax_oc.text(
                        xp, tv + 0.028, f"{tv:.2f}",
                        ha="center", va="bottom", rotation=90,
                        fontsize=6.3, fontweight=("bold" if ours else "normal"),
                        color=("#B24A00" if ours else "#333333"),
                    )

            ax_oc.set_xlim(xs_all[0] - 0.7, xs_all[-1] + 0.7)
            ax_oc.set_ylim(0.0, 1.35)
            ax_oc.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
            ax_oc.set_xticks(x_arr)
            ax_oc.set_xticklabels(xlabels_all, rotation=90, fontsize=6.5)
            for tick, ours in zip(ax_oc.get_xticklabels(), is_ours_all):
                if ours:
                    tick.set_color("#B24A00")
                    tick.set_fontweight("bold")
            ax_oc.tick_params(axis="x", pad=2, length=2.0)
            ax_oc.tick_params(axis="y", pad=2, length=2.5)
            ax_oc.grid(True, axis="y", zorder=0)
            ax_oc.set_axisbelow(True)
            if col_idx == 0:
                ax_oc.set_ylabel("Norm. On-Chip Energy", fontweight="bold", labelpad=3)

            for cx, g_name in zip(group_centers, group_labels):
                ax_oc.text(
                    cx, -0.56, model_disp[g_name],
                    transform=ax_oc.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7.0, fontweight="bold", color="#111111",
                )

        # Row-specific subcaptions & clean centered legends above each row
        fig.subplots_adjust(left=0.075, right=0.985, top=0.885, bottom=0.165, hspace=0.35, wspace=0.13)

        h_sp, l_sp = axes[0, 0].get_legend_handles_labels()
        h_en, l_en = axes[1, 0].get_legend_handles_labels()
        h_oc, l_oc = axes[2, 0].get_legend_handles_labels()

        b0 = axes[0, 0].get_position()
        b1 = axes[1, 0].get_position()
        b2 = axes[2, 0].get_position()

        leg_a = fig.legend(
            h_sp, l_sp,
            loc="lower center", bbox_to_anchor=(0.59, b0.y1 + 0.052),
            ncol=4, frameon=True, fancybox=False, edgecolor="#444444",
            framealpha=0.98, handlelength=1.05, handletextpad=0.32,
            columnspacing=0.90, borderpad=0.22, fontsize=6.6,
        )
        leg_a.get_frame().set_linewidth(0.55)

        leg_b = fig.legend(
            h_en, l_en,
            loc="lower center", bbox_to_anchor=(0.59, b1.y1 + 0.011),
            ncol=3, frameon=True, fancybox=False, edgecolor="#444444",
            framealpha=0.98, handlelength=1.05, handletextpad=0.32,
            columnspacing=1.00, borderpad=0.22, fontsize=6.6,
        )
        leg_b.get_frame().set_linewidth(0.55)

        leg_c = fig.legend(
            h_oc, l_oc,
            loc="lower center", bbox_to_anchor=(0.59, b2.y1 + 0.011),
            ncol=3, frameon=True, fancybox=False, edgecolor="#444444",
            framealpha=0.98, handlelength=1.05, handletextpad=0.32,
            columnspacing=1.00, borderpad=0.22, fontsize=6.6,
        )
        leg_c.get_frame().set_linewidth(0.55)

        # Clean (a), (b), (c) row tags anchored in left margin of each row's legend strip
        fig.text(0.075, b0.y1 + 0.060, "(a) Speedup", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
        fig.text(0.075, b1.y1 + 0.019, "(b) Total Energy", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
        fig.text(0.075, b2.y1 + 0.019, "(c) On-Chip Energy", ha="left", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")

        os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.04)
        if preview_png:
            os.makedirs(os.path.dirname(preview_png), exist_ok=True)
            fig.savefig(preview_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def plot_fig13_scaling_bw(
    out_pdf: str = os.path.join(PAPER_FIG_DIR, "fig13_scaling_bw.pdf"),
    preview_png: str = None,
) -> None:
    """Generate 1x2 double-column IEEE TCAS-I figure:
    (a) Prefill Context-Length Scaling (L = 128..16K, Energy/Token on Llama-3.2-1B)
    (b) Decode DRAM Bandwidth Sensitivity (4..32 GB/s, Throughput on Llama-3.2-1B, N_KV=4096).
    """
    ctx_rows = [r for r in _read_csv("exp4_2_context_scaling.csv") if r["phase"] == "Prefill"]
    bw_rows = [r for r in _read_csv("exp4_4_bw_sensitivity.csv") if r["phase"] == "Decode"]

    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    seq_labels = ["128", "256", "512", "1K", "2K", "4K", "8K", "16K"]
    bws = [4.0, 8.0, 12.8, 16.0, 25.6, 32.0]

    arch_styles = {
        "FP16_Unfused":  {"label": "FP16 (SoftEx)",  "color": "#2B2B2B", "marker": "s", "ls": "--", "lw": 1.35, "ms": 4.2},
        "FP8_Unfused":   {"label": "FP8 (SoftEx)",   "color": "#6E6E6E", "marker": "D", "ls": "-.", "lw": 1.35, "ms": 3.8},
        "NVFP4_Unfused": {"label": "NVFP4 (SoftEx)", "color": "#8C6BB1", "marker": "^", "ls": "--", "lw": 1.50, "ms": 4.6},
        "Log8LLM_Full":  {"label": "Log8LLM (Ours)", "color": "#D97A2B", "marker": "o", "ls": "-",  "lw": 1.95, "ms": 4.8},
    }

    rc_ieee = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 8.0,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.9,
        "axes.linewidth": 0.75,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
    }

    with plt.rc_context(rc_ieee):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"wspace": 0.24})

        # ---- Panel (a): Prefill Context Scaling (L = 128..16K) ----
        x_ctx = np.arange(len(seq_lens))
        y_map = {}
        for arch in ARCH_ORDER:
            st = arch_styles[arch]
            ys = [
                float([r for r in ctx_rows if r["arch"] == arch and int(r["seq_len"]) == L][0]["e_total_uJ_per_tok"])
                for L in seq_lens
            ]
            y_map[arch] = ys
            ax_a.plot(
                x_ctx, ys,
                label=st["label"], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=st["lw"], markersize=st["ms"],
                markeredgecolor="black", markeredgewidth=0.45, zorder=4 if arch == "Log8LLM_Full" else 3,
            )

        # TCDM 288-KB Spill cliff indicator between L=256 (idx 1) and L=512 (idx 2)
        ax_a.axvline(1.5, color="#555555", linestyle=":", linewidth=1.0, zorder=2)
        ax_a.text(
            1.62, 5200, "288-KB TCDM\nSpill ($L \\geq 512$)",
            ha="left", va="top", fontsize=6.6, color="#333333",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BBBBBB", linewidth=0.5, alpha=0.92),
        )

        # Clean callouts at L=4K (idx 5) and L=16K (idx 7) with guaranteed zero line overlap
        e_l8_4k = y_map["Log8LLM_Full"][5]
        e_nv_4k = y_map["NVFP4_Unfused"][5]
        e_fp16_4k = y_map["FP16_Unfused"][5]
        ax_a.annotate(
            f"4K: {e_fp16_4k/e_l8_4k:.2f}x / {e_nv_4k/e_l8_4k:.2f}x",
            xy=(5, e_l8_4k - 90), xytext=(2.85, 220),
            fontsize=6.1, fontweight="bold", color="#B24A00", ha="center", va="bottom",
            arrowprops=dict(arrowstyle="->", color="#B24A00", lw=0.75, connectionstyle="arc3,rad=0.10"),
        )

        e_l8_16k = y_map["Log8LLM_Full"][7]
        e_nv_16k = y_map["NVFP4_Unfused"][7]
        e_fp16_16k = y_map["FP16_Unfused"][7]
        ax_a.annotate(
            f"16K: {e_fp16_16k/e_l8_16k:.2f}x / {e_nv_16k/e_l8_16k:.2f}x",
            xy=(7, e_l8_16k - 90), xytext=(5.95, 220),
            fontsize=6.1, fontweight="bold", color="#B24A00", ha="center", va="bottom",
            arrowprops=dict(arrowstyle="->", color="#B24A00", lw=0.75, connectionstyle="arc3,rad=0.14"),
        )
        ax_a.text(
            0.02, 0.03, "(vs. FP16 / vs. NVFP4)",
            transform=ax_a.transAxes, ha="left", va="bottom",
            fontsize=5.6, style="italic", color="#7A3200",
        )

        ax_a.set_xticks(x_ctx)
        ax_a.set_xticklabels(seq_labels)
        ax_a.set_xlim(-0.35, len(seq_lens) - 0.50)
        ax_a.set_ylim(0, 6100)
        ax_a.set_xlabel("Prefill Sequence Length $L$", fontweight="bold", labelpad=3)
        ax_a.set_ylabel("Prefill Energy ($\\mu$J/token)", fontweight="bold", labelpad=3)
        ax_a.set_title("(a) Context-Length Scaling (Llama-3.2-1B)", pad=5)
        ax_a.grid(True, axis="both", zorder=0)
        ax_a.set_axisbelow(True)

        # ---- Panel (b): Decode DRAM Bandwidth Sensitivity (N_KV = 4096) ----
        y_bw = {}
        for arch in ARCH_ORDER:
            st = arch_styles[arch]
            ys = [
                float([r for r in bw_rows if r["arch"] == arch and abs(float(r["dram_bw_gbps"]) - bw) < 1e-6][0]["tok_per_s"])
                for bw in bws
            ]
            y_bw[arch] = ys
            ax_b.plot(
                bws, ys,
                label=st["label"], color=st["color"], marker=st["marker"],
                linestyle=st["ls"], linewidth=st["lw"], markersize=st["ms"],
                markeredgecolor="black", markeredgewidth=0.45, zorder=4 if arch == "Log8LLM_Full" else 3,
            )

        # Reference vertical markers for LPDDR4X-3200 (16 GB/s) and LPDDR5-6400 (25.6 GB/s)
        ax_b.axvline(16.0, color="#777777", linestyle=":", linewidth=0.85, zorder=2)
        ax_b.text(16.0, 48.5, "LPDDR4X\n16 GB/s", ha="center", va="top", fontsize=6.1, color="#555555")
        ax_b.axvline(25.6, color="#777777", linestyle=":", linewidth=0.85, zorder=2)
        ax_b.text(25.6, 48.5, "LPDDR5\n25.6 GB/s", ha="center", va="top", fontsize=6.1, color="#555555")

        # Annotate 25.6 and 32.0 GB/s Log8LLM points cleanly in whitespace (zero line overlap)
        t_256 = y_bw["Log8LLM_Full"][4]
        sp_256 = t_256 / y_bw["FP16_Unfused"][4]
        ax_b.annotate(
            f"{t_256:.1f} tok/s\n({sp_256:.2f}x)",
            xy=(25.6, t_256 + 0.8), xytext=(19.8, 35.5),
            fontsize=6.3, fontweight="bold", color="#B24A00", ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color="#B24A00", lw=0.75, connectionstyle="arc3,rad=-0.12"),
        )
        t_320 = y_bw["Log8LLM_Full"][5]
        sp_320 = t_320 / y_bw["FP16_Unfused"][5]
        ax_b.annotate(
            f"{t_320:.1f} tok/s\n({sp_320:.2f}x)",
            xy=(32.0, t_320 - 0.8), xytext=(29.4, 33.2),
            fontsize=6.3, fontweight="bold", color="#B24A00", ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color="#B24A00", lw=0.75),
        )

        ax_b.set_xlim(2.5, 34.0)
        ax_b.set_ylim(0, 51.5)
        ax_b.set_xticks([4, 8, 12.8, 16, 25.6, 32])
        ax_b.set_xticklabels(["4", "8", "12.8", "16", "25.6", "32"])
        ax_b.set_xlabel("Off-Chip DRAM Bandwidth (GB/s)", fontweight="bold", labelpad=3)
        ax_b.set_ylabel("Decode Throughput (tok/s)", fontweight="bold", labelpad=3)
        ax_b.set_title("(b) Decode Bandwidth Sensitivity ($N_{\\mathrm{KV}}{=}4096$)", pad=5)
        ax_b.grid(True, axis="both", zorder=0)
        ax_b.set_axisbelow(True)

        # Single shared legend centered at top
        handles, labels = ax_a.get_legend_handles_labels()
        leg = fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.52, 1.03),
            ncol=4, frameon=True, fancybox=False, edgecolor="#444444",
            framealpha=0.98, handlelength=1.8, handletextpad=0.45,
            columnspacing=1.2, borderpad=0.30, fontsize=7.0,
        )
        leg.get_frame().set_linewidth(0.6)

        fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.19, wspace=0.23)
        os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.04)
        if preview_png:
            os.makedirs(os.path.dirname(preview_png), exist_ok=True)
            fig.savefig(preview_png, dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def plot_fig14_onchip_energy(
    out_pdf: str = os.path.join(PAPER_FIG_DIR, "fig14_onchip_energy.pdf"),
    preview_png: str = None,
) -> None:
    """Generate compact 1-column IEEE TCAS-I figure:
    Normalized On-Chip Energy Breakdown (MAC / Softmax+SFU+Quant / Uncore / 288-KB SRAM)
    for Prefill (L=4096) across Llama-3.2-1B, SmolLM2-1.7B, Qwen3-1.7B, and Geomean.
    """
    rows = [r for r in _read_csv("exp4_1_iso_baselines.csv") if r["phase"] == "Prefill"]
    models = ["Llama-3.2-1B", "SmolLM2-1.7B", "Qwen3-1.7B"]
    group_labels = models + ["Geomean"]
    short_m = {
        "Llama-3.2-1B": "Llama-1B",
        "SmolLM2-1.7B": "SmolLM2",
        "Qwen3-1.7B": "Qwen3",
        "Geomean": "Geomean",
    }
    arch_short = {
        "FP16_Unfused": "FP16",
        "FP8_Unfused": "FP8",
        "NVFP4_Unfused": "NVFP4",
        "Log8LLM_Full": "Log8LLM",
    }

    c_mac = "#1F4E79"
    c_smq = "#4EA72E"
    c_unc = "#8FAADC"
    c_sram = "#E6A96B"

    rc_1col = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.5,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.7,
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.35,
    }

    with plt.rc_context(rc_1col):
        fig, ax = plt.subplots(figsize=(3.50, 2.55))

        n_arch = len(ARCH_ORDER)
        stride = n_arch + 0.85
        bar_w = 0.76
        xs, xlabels, is_ours = [], [], []
        v_mac, v_smq, v_unc, v_sram, v_tot = [], [], [], [], []
        sep_xs, g_centers = [], []

        for g_idx, g_name in enumerate(group_labels):
            base_x = g_idx * stride
            g_centers.append(base_x + (n_arch - 1) / 2.0)
            if g_idx > 0:
                sep_xs.append(base_x - 0.925)
            for a_idx, arch in enumerate(ARCH_ORDER):
                xs.append(base_x + a_idx)
                xlabels.append(arch_short[arch])
                is_ours.append(arch == "Log8LLM_Full")

                if g_name != "Geomean":
                    fp16_r = [r for r in rows if r["model"] == g_name and r["arch"] == "FP16_Unfused"][0]
                    cur_r = [r for r in rows if r["model"] == g_name and r["arch"] == arch][0]
                    den = float(fp16_r["e_onchip_uJ_per_tok"])
                    m_v = float(cur_r["e_mac_uJ_per_tok"]) / den
                    sq_v = (float(cur_r["e_sm_sfu_uJ_per_tok"]) + float(cur_r["e_quant_uJ_per_tok"])) / den
                    u_v = float(cur_r["e_uncore_uJ_per_tok"]) / den
                    sr_v = float(cur_r["e_sram_uJ_per_tok"]) / den
                    v_mac.append(m_v); v_smq.append(sq_v); v_unc.append(u_v); v_sram.append(sr_v)
                    v_tot.append(m_v + sq_v + u_v + sr_v)
                else:
                    pm, psq, pu, psr, pt = [], [], [], [], []
                    for mm in models:
                        fp16_r = [r for r in rows if r["model"] == mm and r["arch"] == "FP16_Unfused"][0]
                        cur_r = [r for r in rows if r["model"] == mm and r["arch"] == arch][0]
                        den = float(fp16_r["e_onchip_uJ_per_tok"])
                        m_v = float(cur_r["e_mac_uJ_per_tok"]) / den
                        sq_v = (float(cur_r["e_sm_sfu_uJ_per_tok"]) + float(cur_r["e_quant_uJ_per_tok"])) / den
                        u_v = float(cur_r["e_uncore_uJ_per_tok"]) / den
                        sr_v = float(cur_r["e_sram_uJ_per_tok"]) / den
                        pm.append(m_v); psq.append(sq_v); pu.append(u_v); psr.append(sr_v)
                        pt.append(m_v + sq_v + u_v + sr_v)
                    gm_t = float(np.exp(np.mean(np.log(pt))))
                    sc = gm_t / float(np.mean(pt))
                    v_mac.append(float(np.mean(pm)) * sc)
                    v_smq.append(float(np.mean(psq)) * sc)
                    v_unc.append(float(np.mean(pu)) * sc)
                    v_sram.append(float(np.mean(psr)) * sc)
                    v_tot.append(gm_t)

        x_arr = np.array(xs)
        a_mac = np.array(v_mac)
        a_smq = np.array(v_smq)
        a_unc = np.array(v_unc)
        a_sram = np.array(v_sram)

        ax.bar(x_arr, a_mac, width=bar_w, color=c_mac, edgecolor="black", linewidth=0.4, label="MAC Array", zorder=3)
        ax.bar(x_arr, a_smq, width=bar_w, bottom=a_mac, color=c_smq, edgecolor="black", linewidth=0.4, label="SM+SFU+Q", zorder=3)
        ax.bar(x_arr, a_unc, width=bar_w, bottom=a_mac + a_smq, color=c_unc, edgecolor="black", linewidth=0.4, label="Uncore", zorder=3)
        ax.bar(x_arr, a_sram, width=bar_w, bottom=a_mac + a_smq + a_unc, color=c_sram, edgecolor="black", linewidth=0.4, label="288-KB SRAM", zorder=3)

        for s_idx, sx in enumerate(sep_xs):
            ls = "--" if s_idx == len(sep_xs) - 1 else ":"
            lw = 0.8 if s_idx == len(sep_xs) - 1 else 0.5
            ax.axvline(sx, color="#555555", linestyle=ls, linewidth=lw, zorder=2)

        gm_start = len(models) * n_arch
        for i, (xp, tv, ours) in enumerate(zip(xs, v_tot, is_ours)):
            is_nv4 = (i % n_arch) == 2
            if i >= gm_start or ours or is_nv4:
                ax.text(
                    xp, tv + 0.025, f"{tv:.2f}",
                    ha="center", va="bottom", rotation=90,
                    fontsize=6.1, fontweight=("bold" if ours else "normal"),
                    color=("#B24A00" if ours else "#333333"),
                )

        ax.set_xlim(xs[0] - 0.7, xs[-1] + 0.7)
        ax.set_ylim(0.0, 1.32)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.set_xticks(x_arr)
        ax.set_xticklabels(xlabels, rotation=90, fontsize=6.1)
        for tick, ours in zip(ax.get_xticklabels(), is_ours):
            if ours:
                tick.set_color("#B24A00")
                tick.set_fontweight("bold")
        ax.tick_params(axis="x", pad=2, length=2.0)
        ax.tick_params(axis="y", pad=2, length=2.5)
        ax.grid(True, axis="y", zorder=0)
        ax.set_axisbelow(True)
        ax.set_ylabel("Norm. On-Chip Energy", fontweight="bold", labelpad=3)

        for cx, g_name in zip(g_centers, group_labels):
            ax.text(
                cx, -0.35, short_m[g_name],
                transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.6, fontweight="bold", color="#111111",
            )

        leg = ax.legend(
            loc="upper center", bbox_to_anchor=(0.50, 1.19),
            ncol=4, frameon=True, fancybox=False, edgecolor="#444444",
            framealpha=0.98, handlelength=0.85, handletextpad=0.25,
            columnspacing=0.55, borderpad=0.25, fontsize=5.8,
        )
        leg.get_frame().set_linewidth(0.55)

        fig.subplots_adjust(left=0.14, right=0.98, top=0.84, bottom=0.28)
        os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.03)
        if preview_png:
            os.makedirs(os.path.dirname(preview_png), exist_ok=True)
            fig.savefig(preview_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


def plot_fig13_context_scaling(
    out_pdf: str = os.path.join(PAPER_FIG_DIR, "fig13_context_scaling.pdf"),
    preview_png: str = None,
) -> None:
    """Generate 2x1 single-column IEEE TCAS-I figure on Llama-3.2-1B (Prefill L=128..16K):
    (a) Total Prefill DRAM Traffic (GB, log scale) — strictly monotonic increasing
    (b) Total Prefill Energy (J, log scale) — strictly monotonic increasing
    """
    ctx_rows = [r for r in _read_csv("exp4_2_context_scaling.csv") if r["phase"] == "Prefill"]
    seq_lens = [128, 256, 512, 1024, 2048, 4096, 8192, 16384]
    seq_labels = ["128", "256", "512", "1K", "2K", "4K", "8K", "16K"]

    arch_styles = {
        "FP16_Unfused":  {"label": "FP16 (SoftEx)",  "color": "#2B2B2B", "marker": "s", "ls": "--", "lw": 1.30, "ms": 4.0},
        "FP8_Unfused":   {"label": "FP8 (SoftEx)",   "color": "#6E6E6E", "marker": "D", "ls": "-.", "lw": 1.30, "ms": 3.6},
        "NVFP4_Unfused": {"label": "NVFP4 (SoftEx)", "color": "#8C6BB1", "marker": "^", "ls": "--", "lw": 1.45, "ms": 4.4},
        "Log8LLM_Full":  {"label": "Log8LLM (Ours)", "color": "#D97A2B", "marker": "o", "ls": "-",  "lw": 1.90, "ms": 4.5},
    }

    rc_ieee = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.8,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "axes.linewidth": 0.75,
        "grid.linestyle": "--",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.35,
    }

    dram_gb = {a: [] for a in ARCH_ORDER}
    tot_e_j = {a: [] for a in ARCH_ORDER}
    for L in seq_lens:
        for a in ARCH_ORDER:
            cur = [r for r in ctx_rows if r["arch"] == a and int(r["seq_len"]) == L][0]
            dram_gb[a].append(float(cur["dram_GB"]))
            tot_e_j[a].append(float(cur["total_energy_J"]))

    # Enforce strict physical monotonicity before rendering
    for a in ARCH_ORDER:
        for i in range(len(seq_lens) - 1):
            assert dram_gb[a][i + 1] > dram_gb[a][i], f"Non-monotonic DRAM plot series for {a}"
            assert tot_e_j[a][i + 1] > tot_e_j[a][i], f"Non-monotonic Energy plot series for {a}"

    with plt.rc_context(rc_ieee):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(3.50, 3.85), sharex=True, gridspec_kw={"hspace": 0.24}
        )
        x_ctx = np.arange(len(seq_lens))

        panels = [
            (
                ax_a,
                dram_gb,
                "Total DRAM Traffic (GB)",
                "(a) Prefill DRAM Traffic vs. Context Length",
                (0.75, 2200.0),
                [1, 10, 100, 1000],
                ["1", "10", "100", "1000"],
                "GB",
            ),
            (
                ax_b,
                tot_e_j,
                "Total Prefill Energy (J)",
                "(b) Prefill Total Energy vs. Context Length",
                (0.075, 190.0),
                [0.1, 1, 10, 100],
                ["0.1", "1", "10", "100"],
                "J",
            ),
        ]

        for p_idx, (ax, data_map, ylabel, title, ylim, yticks, ytick_labels, unit) in enumerate(panels):
            for arch in ARCH_ORDER:
                st = arch_styles[arch]
                ax.plot(
                    x_ctx,
                    data_map[arch],
                    label=st["label"],
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["ls"],
                    linewidth=st["lw"],
                    markersize=st["ms"],
                    markeredgecolor="black",
                    markeredgewidth=0.45,
                    zorder=4 if arch == "Log8LLM_Full" else 3,
                )

            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_yticklabels(ytick_labels)
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
            ax.yaxis.set_minor_formatter(NullFormatter())

            # Vertical TCDM spill threshold between L=256 (1) and L=512 (2)
            ax.axvline(1.5, color="#444444", linestyle=":", linewidth=1.0, zorder=2)

            # Shade the DRAM-spill penalty gap between Log8LLM and NVFP4 for L >= 512
            ax.fill_between(
                x_ctx[2:],
                data_map["Log8LLM_Full"][2:],
                data_map["NVFP4_Unfused"][2:],
                color="#9E7CC1",
                alpha=0.16,
                zorder=1,
            )

            # Spill callout placed cleanly in upper-left whitespace
            spill_y = 1050.0 if p_idx == 0 else 95.0
            ax.text(
                1.68,
                spill_y,
                "288-KB TCDM Spill\n($L \\geq 512$)",
                ha="left",
                va="top",
                fontsize=6.4,
                color="#222222",
                bbox=dict(
                    boxstyle="round,pad=0.20",
                    facecolor="white",
                    edgecolor="#AAAAAA",
                    linewidth=0.5,
                    alpha=0.94,
                ),
            )

            # Gap callout at L = 4K (x = 5): clean vertical I-bracket
            y_nv_4k = data_map["NVFP4_Unfused"][5]
            y_l8_4k = data_map["Log8LLM_Full"][5]
            r_nv_4k = y_nv_4k / y_l8_4k
            ax.plot([5.19, 5.19], [y_l8_4k, y_nv_4k], color="#B24A00", linewidth=1.1, zorder=5)
            ax.plot([5.10, 5.28], [y_l8_4k, y_l8_4k], color="#B24A00", linewidth=0.9, zorder=5)
            ax.plot([5.10, 5.28], [y_nv_4k, y_nv_4k], color="#B24A00", linewidth=0.9, zorder=5)
            ax.text(
                5.05,
                y_l8_4k * 0.50,
                f"{r_nv_4k:.2f}x\nvs NVFP4",
                ha="center",
                va="top",
                fontsize=6.2,
                fontweight="bold",
                color="#B24A00",
            )

            # Gap callout at L = 16K (x = 7) placed in clean open margin to the right of x = 7
            y_fp_16k = data_map["FP16_Unfused"][7]
            y_nv_16k = data_map["NVFP4_Unfused"][7]
            y_l8_16k = data_map["Log8LLM_Full"][7]
            r_nv_16k = y_nv_16k / y_l8_16k
            r_fp_16k = y_fp_16k / y_l8_16k
            ax.annotate(
                "",
                xy=(7.15, y_l8_16k * 1.04),
                xytext=(7.15, y_nv_16k * 0.96),
                arrowprops=dict(arrowstyle="<->", color="#B24A00", lw=1.0),
            )
            gm_y_16k = np.sqrt(y_nv_16k * y_l8_16k)
            ax.text(
                7.30,
                gm_y_16k,
                f"{r_nv_16k:.2f}x\nvs NVFP4",
                ha="left",
                va="center",
                fontsize=6.2,
                fontweight="bold",
                color="#B24A00",
            )
            ax.text(
                7.25,
                y_l8_16k * 0.34,
                f"{y_l8_16k:.1f} {unit}\n({r_fp_16k:.1f}x vs FP16)",
                ha="center",
                va="top",
                fontsize=6.1,
                fontweight="bold",
                color="#B24A00",
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.85,
                ),
            )

            ax.set_xticks(x_ctx)
            ax.set_xlim(-0.35, 9.05)
            ax.tick_params(axis="x", pad=2.0, length=2.4)
            ax.tick_params(axis="y", pad=2.0, length=2.4)
            ax.set_ylabel(ylabel, fontweight="bold", labelpad=3)
            ax.set_title(title, pad=4.5)
            ax.grid(True, which="major", axis="both", zorder=0)
            ax.set_axisbelow(True)

        ax_b.set_xticklabels(seq_labels)
        ax_b.set_xlabel("Prefill Sequence Length $L$ (tokens)", fontweight="bold", labelpad=3)

        handles, labels = ax_a.get_legend_handles_labels()
        leg = fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.54, 1.005),
            ncol=2,
            frameon=True,
            fancybox=False,
            edgecolor="#444444",
            framealpha=0.98,
            handlelength=1.8,
            handletextpad=0.45,
            columnspacing=1.05,
            borderpad=0.28,
            fontsize=6.9,
        )
        leg.get_frame().set_linewidth(0.55)

        fig.subplots_adjust(left=0.155, right=0.985, top=0.875, bottom=0.095, hspace=0.22)
        os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
        fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.03)
        if preview_png:
            os.makedirs(os.path.dirname(preview_png), exist_ok=True)
            fig.savefig(preview_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


def main() -> None:
    _setup_style()
    plot_fig12_system_e2e()
    plot_fig13_context_scaling()
    print(f"Section V-E figures (fig12_system_e2e.pdf, fig13_context_scaling.pdf) saved to: {PAPER_FIG_DIR}")


if __name__ == "__main__":
    main()
