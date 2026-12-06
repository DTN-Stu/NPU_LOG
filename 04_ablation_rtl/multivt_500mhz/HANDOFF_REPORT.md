# Handoff & Completion Report: ASAP7 7nm Multi-Vt @ 500 MHz Synthesis & SAIF Power Suite

**Date:** 2026-12-06
**Workspace:** `d:\LVThs\NPU_PRJ\NPU_LOG\04_ablation_rtl\multivt_500mhz\`
**Target Server:** `ssh eda` (`EDAServer`, 8 CPU cores, 7.7 GB RAM, Synopsys DC `O-2018.06-SP1` at `-max_cores 4`, VCS `O-2018.09-SP2`)
**Status:** **Stages 1, 2, and 3 COMPLETED & VERIFIED (`11 / 11` designs passing `500 MHz` timing + VCS GLS SAIF power). Stage 4 SKIPPED per user instruction. `paper/main.tex` untouched.**

---

## 1. Status Summary (Stages 1–4)

| Stage | Scope | Status | Primary Results & Local Report Paths |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Iso-256-MAC Core Ablation (`C1`–`C5`, `B1 FP8`, `B2 FP16`) | **COMPLETED & VERIFIED (7 / 7)** | Reports in `reports/`, logs in `logs/`. Summary in `MULTIVT_500MHZ_RESULTS.md`. |
| **Stage 2** | `[C2]` Dynamic Quantizers (`log_quantizer` vs `nvfp4_dyn_quantizer`) | **COMPLETED & VERIFIED (2 / 2)** | Reports in `stage2_quant/reports/`, logs in `stage2_quant/logs/`. |
| **Stage 3** | `[C3]` Attention (`log8llm_c3_attn_engine` vs `softex_datapath_16lane_wrap`) | **COMPLETED & VERIFIED (2 / 2)** | Reports in `stage3_softmax/reports/`, logs in `stage3_softmax/logs/`. Includes VCS GLS Real Llama-3.2-1B SAIF power & Energy/Row. |
| **Stage 4** | Full-Chip `log8llm_top` @ 500 MHz | **SKIPPED** | Skipped per explicit user update. |

---

## 2. Key Engineering Fixes Applied Since Previous Handoff

1. **Resolved `OPT-1311` Placeholder `.alib` Bottleneck (`~15 min` wasted per compile -> `0` occurrences):**
   - Merged the 15 split ASAP7 `.lib` files into 3 unified `.db` libraries (`ASAP7_RVT_TT.db`, `ASAP7_LVT_TT.db`, `ASAP7_SLVT_TT.db`) in `eda:/home/ICer/asap7_multivt/merged/` with `default_threshold_voltage_group` attributes (`RVT`, `LVT`, `SLVT`) and non-`_x1` templates included, then built real 3.6 MB `.alib` caches (`alib-52/`).
   - Eliminated all `OPT-1311` re-analyses and enabled native `report_threshold_voltage_group` breakdown.
2. **Fixed Driving-Cell & Area Bottlenecks:**
   - Replaced weak `NAND2x1_ASAP7_75t_R` driving cell with `BUFx4_ASAP7_75t_R`, added `set_load -pin_load 5.0`, `set_max_transition 100.0`, `set_max_fanout 48`, and removed `set_max_area 0`.
   - Dropped `-no_autoungroup` in favor of selective `set_ungroup false` only on top architectural boundaries (`u_ff_acc`, `u_core`, `u_core/*u_acc`, `u_exp_free_softmax`, `u_o32_preload`, `u_l_accum`).
   - Removed the asymmetric `set_clock_gating_check -setup 50.0 -hold 50.0` (which only targeted `*latch*` `C5`) from `constraints_500mhz.sdc`, keeping `set_max_time_borrow 500.0 [all_clocks]`.
3. **Aligned `C5` RTL (`log8_int32_lazy_core.sv`) & Parser (`parse_multivt_reports.py`):**
   - Removed the redundant 256-FF `lane_cleared[16][16]` array from `C5` so `C5` uses `slot_cleared[15:0]` identically to `C4` and `01_snax_llm_fp4_subsystem/log8llm_acc_buffer.sv`, then re-ran `C5` cleanly on the merged 3-`.db` flow.
   - Fixed `parse_multivt_reports.py` (`GEN_ACC_*` hierarchy regex, single-table Vt parsing, Stage 3 SAIF column).

---

## 3. Verified Results Summary (Power = VCS GLS SAIF)

See [MULTIVT_500MHZ_RESULTS.md](file:///d:/LVThs/NPU_PRJ/NPU_LOG/04_ablation_rtl/multivt_500mhz/MULTIVT_500MHZ_RESULTS.md) for full tables and per-component breakdowns.

- **Stage 1 (`256 MACs/cycle = 0.256 TOPS @ 500 MHz`, Real Llama-3.2-1B SAIF Power):**
  - `B2 (FP16)`: `26,548.12 µm²`, `WNS +0.02 ps`, **`29.230 mW`** (`8.76 TOPS/W`)
  - `B1 (FP8 E4M3)`: `12,754.29 µm²`, `WNS 0.00 ps`, **`10.352 mW`** (`24.73 TOPS/W`)
  - `C2 (NVFP4)`: `9,793.05 µm²`, `WNS +0.06 ps`, **`8.485 mW`** (`30.17 TOPS/W`)
  - `C3 (Log8+FP32)`: `9,272.92 µm²`, `WNS +0.02 ps`, **`7.605 mW`** (`33.66 TOPS/W`)
  - `C1 (MXFP4)`: `8,955.33 µm²`, `WNS +0.06 ps`, **`6.434 mW`** (`39.79 TOPS/W`)
  - `C4 (Log8+INT32 FF)`: **`8,437.52 µm²`**, `WNS +0.01 ps`, **`6.655 mW`** (`38.47 TOPS/W`, `99.8%` RVT)
  - `C5 (Log8+INT32 Split-MSB D-Latch)`: `8,461.18 µm²` (`u_acc = 3,545.56 µm²`, `-5.6%` vs `C4`), `WNS 0.00 ps`, **`6.197 mW`** (`41.31 TOPS/W`, `u_acc = 1.429 mW`, `-31.9%` vs `C4`)
- **Stage 2 (`[C2]` Quantizers, Real Llama-3.2-1B SAIF Power):**
  - `log_quantizer`: **`223.69 µm²`**, `WNS +369.46 ps`, **`0.357 mW`** (**`3.67×`** smaller, **`2.72×`** lower SAIF power than `nvfp4_dyn_quantizer`: `821.15 µm²`, `WNS +4.11 ps`, `0.972 mW`)
- **Stage 3 (`[C3]` Attention, Real Llama-3.2-1B SAIF Power):**
  - `log8llm_c3_attn_engine`: **`3,589.51 µm²`**, `WNS +0.13 ps`, **`3.493 mW`**, `16.06 cyc/row`, **`112.2 pJ/row`** (**`2.71×`** smaller, **`1.78×`** lower SAIF power, **`11.76×`** lower energy/row than `softex_datapath_16lane_wrap`: `9,734.44 µm²`, `WNS +0.03 ps`, `6.235 mW`, `105.83 cyc/row`, `1,319.7 pJ/row`).
