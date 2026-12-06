#!/usr/bin/env python3
"""Generate compact single-column Fig. 8 (fig10_layout_ppa.pdf) for IEEE TCAS-I.

Designed at 1:1 IEEE single-column width (3.50 x 4.42 in) with vertical stacking:
  - Top (a): Post-route ASAP7 7nm layout (523.80 x 383.40 um) + 2-column block legend + '(a)'
  - Bottom (b): Compact 8-row Implementation Summary table + '(b) Implementation Summary'
"""

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

SCRIPT_DIR = Path(__file__).resolve().parent
LAYOUT_PNG = SCRIPT_DIR / "layout_log8llm_clean.png"
OUT_PDF = SCRIPT_DIR.parent.parent / "paper" / "figs" / "fig10_layout_ppa.pdf"
OUT_PREVIEW = Path(
    r"C:\Users\nguyen\.gemini\antigravity\brain\076293a8-d91c-47ba-94c3-c36bbd9b3d59\fig10_layout_ppa_preview.png"
)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def crop_black_margin(img_arr: np.ndarray, pad: int = 4) -> np.ndarray:
    """Trim outer pure-black margin from Innovus screenshot while keeping small pad."""
    non_black = np.any(img_arr[:, :, :3] > 12, axis=2)
    ys, xs = np.where(non_black)
    if len(xs) == 0 or len(ys) == 0:
        return img_arr
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img_arr.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img_arr.shape[1], int(xs.max()) + pad + 1)
    return img_arr[y0:y1, x0:x1]


def main() -> None:
    raw_img = np.array(Image.open(LAYOUT_PNG).convert("RGB"))
    cropped_img = crop_black_margin(raw_img, pad=4)

    # 1:1 IEEE single-column compact size (3.50 x 4.42 in)
    fig_w, fig_h = 3.50, 4.42
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    x0, x1 = 0.012, 0.988
    box_w = x1 - x0

    # -------------------------------------------------------------------------
    # Top (a): Post-Route Die Layout Black Box (~2.17 in tall)
    # -------------------------------------------------------------------------
    box_y1 = 0.992
    box_y0 = 0.502
    ax.add_patch(
        Rectangle((x0, box_y0), box_w, box_y1 - box_y0, facecolor="black", edgecolor="black", lw=0.7)
    )

    img_h, img_w = cropped_img.shape[:2]
    img_aspect = img_w / img_h

    avail_x0 = x0 + 0.068
    avail_x1 = x1 - 0.018
    avail_y0 = box_y0 + 0.014
    avail_y1 = box_y1 - 0.044

    avail_w_in = (avail_x1 - avail_x0) * fig_w
    avail_h_in = (avail_y1 - avail_y0) * fig_h

    if avail_w_in / avail_h_in > img_aspect:
        draw_h_in = avail_h_in
        draw_w_in = draw_h_in * img_aspect
    else:
        draw_w_in = avail_w_in
        draw_h_in = draw_w_in / img_aspect

    draw_w = draw_w_in / fig_w
    draw_h = draw_h_in / fig_h
    img_x0 = avail_x0 + ((avail_x1 - avail_x0) - draw_w) * 0.5
    img_x1 = img_x0 + draw_w
    img_y0 = avail_y0 + ((avail_y1 - avail_y0) - draw_h) * 0.5
    img_y1 = img_y0 + draw_h

    ax_img = fig.add_axes([img_x0, img_y0, draw_w, draw_h])
    ax_img.imshow(cropped_img, interpolation="nearest")
    ax_img.axis("off")

    # Top dimension bar: 523.80 µm
    dim_top_y = img_y1 + 0.018
    tick_h = 0.0065
    ax.plot([img_x0, img_x1], [dim_top_y, dim_top_y], color="white", lw=0.85, zorder=5)
    ax.plot([img_x0, img_x0], [dim_top_y - tick_h, dim_top_y + tick_h], color="white", lw=0.85, zorder=5)
    ax.plot([img_x1, img_x1], [dim_top_y - tick_h, dim_top_y + tick_h], color="white", lw=0.85, zorder=5)
    ax.text(
        0.5 * (img_x0 + img_x1),
        dim_top_y,
        " 523.80 µm ",
        color="white",
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(facecolor="black", edgecolor="none", pad=0.9),
        zorder=6,
    )

    # Left dimension bar: 383.40 µm
    dim_left_x = img_x0 - 0.030
    tick_w = 0.009
    ax.plot([dim_left_x, dim_left_x], [img_y0, img_y1], color="white", lw=0.85, zorder=5)
    ax.plot([dim_left_x - tick_w, dim_left_x + tick_w], [img_y0, img_y0], color="white", lw=0.85, zorder=5)
    ax.plot([dim_left_x - tick_w, dim_left_x + tick_w], [img_y1, img_y1], color="white", lw=0.85, zorder=5)
    ax.text(
        dim_left_x,
        0.5 * (img_y0 + img_y1),
        " 383.40 µm ",
        color="white",
        fontsize=7.2,
        fontweight="bold",
        ha="center",
        va="center",
        rotation=90,
        bbox=dict(facecolor="black", edgecolor="none", pad=0.9),
        zorder=6,
    )

    # -------------------------------------------------------------------------
    # 2-Column Legend below layout box (6 rows left, 5 rows right)
    # -------------------------------------------------------------------------
    leg_left = [
        ("#780B00", "288-KB Unified SRAM (32 Banks)"),
        ("#00FFFF", "Log8-FP4 MAC Array & D-Latch"),
        ("#800080", "Lazy FP16 Drain Normalizer"),
        ("#FFB6C1", "Exp-Free Softmax & l-Accum"),
        ("#008080", "In-Line SFU & Fused FIFO"),
        ("#DDA0DD", "16×16 V-Transpose Buffer"),
    ]
    leg_right = [
        ("#008000", "Sparse TCDM Crossbar"),
        ("#FFFF00", "Data Streamers (Wt/Act/Rd/Wr)"),
        ("#0000FF", "Gearbox DMA Engine"),
        ("#8B8000", "1-Pass SLQ Encoder"),
        ("#FF00FF", "Tile Sequencer FSM"),
    ]

    leg_y0 = 0.476
    leg_dy = 0.025
    swatch_w = 0.028
    swatch_h = 0.0165

    for col_x, items in [(0.016, leg_left), (0.518, leg_right)]:
        for i, (hex_col, lbl) in enumerate(items):
            cy = leg_y0 - i * leg_dy
            ax.add_patch(
                Rectangle(
                    (col_x, cy - swatch_h * 0.5),
                    swatch_w,
                    swatch_h,
                    facecolor=hex_col,
                    edgecolor="#222222",
                    lw=0.55,
                )
            )
            ax.text(
                col_x + swatch_w + 0.014,
                cy,
                lbl,
                fontsize=6.6,
                fontweight="bold",
                color="#1A1A1A",
                ha="left",
                va="center",
            )

    # Sub-label (a) centered below 2-column legend
    ax.text(
        0.50,
        0.326,
        "(a)",
        fontsize=7.8,
        fontweight="bold",
        color="#111111",
        ha="center",
        va="center",
    )

    # -------------------------------------------------------------------------
    # Bottom (b): Compact 8-Row Implementation Summary Table (~1.17 in tall)
    # -------------------------------------------------------------------------
    tbl_y1 = 0.304
    tbl_y0 = 0.040
    tbl_mid = x0 + 0.33 * (x1 - x0)

    rows = [
        ("Technology", "ASAP7 7nm FinFET (Multi-Vt)"),
        ("Layout / Active Area", "523.8 × 383.4 µm (0.201 / 0.121 mm²)"),
        ("On-Chip SRAM", "288 KB (32 × 9 KB, 6T)"),
        ("Format / Array", "Log8-FP4 / FP16, 256 MACs + In-Line SFU"),
        ("Freq. / Supply", "500 MHz (Post-Route) @ 0.7 V, 25 °C"),
        ("Peak Performance", "256 GOPS (Log8-FP4)"),
        ("Post-Route Power", "45.1 mW (100% SAIF)"),
        ("Energy / Area Eff.", "5.68 TOPS/W  |  1.27 TOPS/mm²"),
    ]

    row_h = (tbl_y1 - tbl_y0) / len(rows)
    for i, (label, val) in enumerate(rows):
        ry1 = tbl_y1 - i * row_h
        ry0 = ry1 - row_h
        rcy = 0.5 * (ry0 + ry1)

        ax.add_patch(
            Rectangle(
                (x0, ry0),
                tbl_mid - x0,
                row_h,
                facecolor="#D9D9D9",
                edgecolor="#222222",
                lw=0.65,
            )
        )
        ax.add_patch(
            Rectangle(
                (tbl_mid, ry0),
                x1 - tbl_mid,
                row_h,
                facecolor="white",
                edgecolor="#222222",
                lw=0.65,
            )
        )
        ax.text(
            0.5 * (x0 + tbl_mid),
            rcy,
            label,
            fontsize=6.85,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="center",
        )
        ax.text(
            0.5 * (tbl_mid + x1),
            rcy,
            val,
            fontsize=6.85,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="center",
        )

    # Outer table border
    ax.add_patch(
        Rectangle(
            (x0, tbl_y0),
            x1 - x0,
            tbl_y1 - tbl_y0,
            facecolor="none",
            edgecolor="#111111",
            lw=0.95,
        )
    )

    # Sub-label (b) Implementation Summary centered below table
    ax.text(
        0.50,
        0.017,
        "(b) Implementation Summary",
        fontsize=7.8,
        fontweight="bold",
        color="#111111",
        ha="center",
        va="center",
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PREVIEW.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, format="pdf", dpi=300)
    fig.savefig(OUT_PREVIEW, format="png", dpi=300)
    plt.close(fig)
    print(f"Wrote compact single-column {OUT_PDF} and {OUT_PREVIEW}")


if __name__ == "__main__":
    main()
