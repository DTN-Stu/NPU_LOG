"""Generate publication-quality IEEE TCAS-I figures (PDF + 300-DPI PNG) from Exp 4 CSVs."""

import csv
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
FIG_DIR = os.path.join(OUTPUT_DIR, "figs")

ARCH_ORDER = ["FP16_Unfused", "INT8_Unfused", "NVFP4_Unfused", "Log8LLM_Full"]
ARCH_LABELS = {
    "FP16_Unfused": "FP16\nUnfused",
    "INT8_Unfused": "INT8\nUnfused",
    "NVFP4_Unfused": "NVFP4\nUnfused",
    "Log8LLM_Full": "Log8LLM\n(Ours)",
}
ARCH_COLORS = {
    "FP16_Unfused": "#636363",
    "INT8_Unfused": "#3182bd",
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
    steps = ["Log8_Seq", "Log8_PingPong", "Log8_Fused_AutoDV", "Log8_Full_Skip"]
    labels = ["Seq\nBase", "+PingPong\n(addr[18])", "+Fused SFU\n& Auto-dv", "+e_P Skip\n(Full)"]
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
        "INT8_Unfused": "INT8",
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
        "INT8_Unfused": "INT8 Unfused",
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


def main() -> None:
    _setup_style()
    plot_fig4_1_iso_baselines()
    plot_fig4_2_context_scaling()
    plot_fig4_3_ablation_ladder()
    plot_fig4_4_bw_sensitivity()
    plot_fig4_5_normalized_multi_model()
    print(f"All 5 figures (PDF + PNG) saved to: {FIG_DIR}")


if __name__ == "__main__":
    main()
