# ASAP7 7nm Multi-Vt @ 500 MHz Synthesis & VCS GLS SAIF Power Results

- **Technology & Corner:** ASAP7 7nm Multi-Vt (`RVT + LVT + SLVT`, `PVT_0P7V_25C` TT 0.7 V, 25 °C)
- **Tools:** Synopsys Design Compiler `O-2018.06-SP1` (`compile_ultra`), Synopsys VCS `O-2018.09-SP2` (Gate-Level Simulation with `+nospecify +notimingchecks`)
- **Constraints:** `500 MHz` (`2000.0 ps`), `clock_uncertainty = 50.0 ps`, `BUFx4_ASAP7_75t_R` driving cell, `load = 5.0 fF`, `max_transition = 100.0 ps`, `max_fanout = 48`, unified `constraints_500mhz.sdc` (`set_max_time_borrow 500.0`, no asymmetric `set_clock_gating_check`). All **11 designs** across Stages 1–3 achieved **`WNS >= 0.00 ps`** and **`TNS = 0.00 ps`**.
- **Power Methodology (SAIF-Driven):** **All primary power numbers in this summary are measured from gate-level VCS SAIF switching activity** (NOT DC's default 0.1 toggle estimate):
  - **Stage 1:** `4,000` capture cycles after `64` warmup cycles at `500 MHz`, evaluated under both **Real Llama-3.2-1B** layer-1 bit-exact quantized weights/activations and **Uniform Random** worst-case bit activity (`256 MACs/cycle = 0.256 TOPS`).
  - **Stage 2:** `4,000` capture cycles driven by real Llama-3.2-1B FP16 activation rows (`stim_fp16_act.hex`).
  - **Stage 3:** `64` real RMS-normalized Llama-3.2-1B attention score rows (`256` keys/row = `1,024` 16-key blocks) plus `2`-beat/row `O_32b` reload stream.
- **Libraries & Hierarchy:** Stage 1 (`C1–C5, B1, B2`) used 3 merged Multi-Vt `.db` libraries (`ASAP7_RVT_TT.db`, `ASAP7_LVT_TT.db`, `ASAP7_SLVT_TT.db`) with pre-built real `.alib` caches (`0` `OPT-1311` re-analyses). `compile_ultra` preserved only the architectural accumulator/core boundaries (`u_ff_acc`, `u_core`, `u_core/*u_acc`) and Stage 3 sub-blocks (`u_exp_free_softmax`, `u_o32_preload`, `u_l_accum`).

---

## 1. Stage 1 — Iso-256-MAC Core Ablation & Baselines (500 MHz)

Throughput across all 7 configs: **`256 MACs/cycle @ 500 MHz = 0.256 TOPS` (`ACC_DEPTH_P = 16`, `16 × 512b = 1 KB` accumulator)**.

### 1.1 Overall PPA (Power = VCS GLS SAIF)

| Config | WNS (ps) | TNS (ps) | Comb Area (µm²) | Seq Area (µm²) | Total Area (µm²) | Acc Area (µm²) | DP Area (µm²) | **SAIF Real Pwr (mW)** | **SAIF Unif Pwr (mW)** | Area Eff. (TOPS/mm²) | **Pwr Eff. SAIF Real (TOPS/W)** | Composite Eff. (TOPS²/W·mm²) | Vt Mix RVT / LVT / SLVT (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2: FP16 + FP32 + FF** | `+0.02` | `0.00` | `23,648.13` | `2,899.99` | **`26,548.12`** | `3,869.74` | `22,678.39` | **`29.230`** | `31.812` | `9.64` | `8.76` | `84.5` | `77.8 / 18.5 / 3.7` |
| **B1: FP8 (E4M3) + FP32 + FF** | `0.00` | `0.00` | `9,920.95` | `2,833.35` | **`12,754.29`** | `3,869.78` | `8,884.51` | **`10.352`** | `12.948` | `20.07` | `24.73` | `496.4` | `72.8 / 21.8 / 5.5` |
| **C2: NVFP4 + FP32 + FF** | `+0.06` | `0.00` | `6,959.63` | `2,833.42` | **`9,793.05`** | `3,869.52` | `5,923.53` | **`8.485`** | `9.027` | `26.14` | `30.17` | `788.7` | `77.4 / 19.8 / 2.8` |
| **C3: Log8 + FP32 + FF** | `+0.02` | `0.00` | `6,445.64` | `2,827.28` | **`9,272.92`** | `3,874.45` | `5,398.48` | **`7.605`** | `8.340` | `27.61` | `33.66` | `929.3` | `74.2 / 22.3 / 3.5` |
| **C1: MXFP4 + FP32 + FF** | `+0.06` | `0.00` | `6,146.49` | `2,808.84` | **`8,955.33`** | `3,875.51` | `5,079.82` | **`6.434`** | `7.679` | `28.59` | `39.79` | `1,137.4` | `87.7 / 12.2 / 0.2` |
| **C4: Log8 + INT32 Lazy + FF** | `+0.01` | `0.00` | `5,707.65` | `2,729.87` | **`8,437.52`** | `3,757.02` | `4,680.50` | **`6.655`** | `6.747` | **`30.34`** | `38.47` | `1,167.1` | `99.8 / 0.2 / 0.0` |
| **C5: Log8 + INT32 Lazy + Split-MSB D-Latch** | `0.00` | `0.00` | `5,958.99` | `2,502.19` | **`8,461.18`** | **`3,545.56`** | `4,915.62` | **`6.197`** | **`6.718`** | `30.26` | **`41.31`** | **`1,249.9`** | `98.8 / 1.0 / 0.2` |

### 1.2 Real Llama-3.2-1B SAIF Power Breakdown (Stage 1)

| Config | Switch (mW) | Internal (mW) | Leakage (µW) | **Total SAIF Pwr (mW)** | Acc SAIF Pwr (mW) | DP SAIF Pwr (mW) | DP Area Eff. (TOPS/mm²) | DP Pwr Eff. (TOPS/W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B2: FP16 + FP32 + FF** | `16.679` | `12.315` | `235.00` | **`29.230`** | `2.104` (`7.2%`) | `27.126` | `11.29` | `9.44` |
| **B1: FP8 (E4M3) + FP32 + FF** | `5.421` | `4.778` | `154.00` | **`10.352`** | `1.758` (`17.0%`) | `8.594` | `28.81` | `29.79` |
| **C2: NVFP4 + FP32 + FF** | `4.373` | `4.049` | `63.00` | **`8.485`** | `1.768` (`20.8%`) | `6.717` | `43.22` | `38.11` |
| **C3: Log8 + FP32 + FF** | `3.823` | `3.711` | `70.80` | **`7.605`** | `1.753` (`23.1%`) | `5.852` | `47.42` | `43.75` |
| **C1: MXFP4 + FP32 + FF** | `3.313` | `3.098` | `22.90` | **`6.434`** | `1.427` (`22.2%`) | `5.007` | `50.40` | `51.13` |
| **C4: Log8 + INT32 Lazy + FF** | `3.248` | `3.400` | **`7.26`** | **`6.655`** | `2.098` (`31.5%`) | **`4.557`** | **`54.70`** | **`56.18`** |
| **C5: Log8 + INT32 Lazy + Split-MSB D-Latch** | **`3.169`** | **`3.018`** | `9.55` | **`6.197`** | **`1.429`** (`23.1%`) | `4.768` | `52.08` | `53.69` |

### 1.3 Key Stage 1 Findings
1. **Overall Efficiency (`C5` vs Baselines):** `C5` achieves the lowest Real SAIF power (**`6.197 mW`**), lowest Uniform SAIF power (**`6.718 mW`**), highest energy efficiency (**`41.31 TOPS/W`**), and highest composite efficiency (**`1,249.9`**):
   - **vs `B2 (FP16)`:** **3.14× smaller area** (`-68.1%`), **4.72× lower Real SAIF power** (`-78.8%`), **24.6× lower leakage**.
   - **vs `B1 (FP8)`:** **1.51× smaller area** (`-33.7%`), **1.67× lower Real SAIF power** (`-40.1%`), **16.1× lower leakage**.
   - **vs `C2 (NVFP4)`:** **13.6% smaller area**, **27.0% lower Real SAIF power** (**1.37× `TOPS/W`**), **6.6× lower leakage** (`9.55` vs `63.00 µW`).
   - **vs `C1 (MXFP4)`:** **5.5% smaller area**, **3.7% lower Real SAIF power** (`-12.5%` under Uniform random trace), **2.4× lower leakage**.
2. **`Log8` Arithmetic Advantage (`C3` vs `C2 NVFP4`):** On an identical `FP32 + FF` backend, replacing FP4 LUT+scale mul with 3-term CSD (`Log8`) reduces total area by **`-5.3%`** (`9,272.9` vs `9,793.1 µm²`), DP area by **`-8.9%`**, and Real SAIF power by **`-10.4%`** (`7.605` vs `8.485 mW`).
3. **`INT32 Lazy Accumulator` Advantage (`C4` vs `C3`):** Moving FP32 normalization out of the per-cycle RMW loop cuts area by **`-9.0%`**, Real SAIF power by **`-12.5%`**, DP SAIF power by **`-22.1%`**, and relaxes timing so RVT jumps from **`74.2%` to `99.8%`**, slashing leakage by **`9.8×`** (`70.80 -> 7.26 µW`).
4. **Split-MSB D-Latch Accumulator (`C5` vs `C4`):**
   - `C5`'s accumulator macro (`u_core/GEN_ACC_LATCH_GRP.u_acc`) reduces area by **`-5.6%`** (`3,545.56` vs `3,757.02 µm²`) and slashes accumulator SAIF power by **`-31.9%`** (`1.429` vs `2.098 mW`), bringing whole-core Real SAIF power down by **`-6.9%`** (`6.197` vs `6.655 mW`).
   - **Area Note (`C5 = 8,461.18` vs `C4 = 8,437.52 µm²`, `+0.28%` iso-area):** In ASAP7 RVT, `DHLx1` (`0.2187 µm²`) saves `25%` (`-597.2 µm²` across 8,192 bits) vs `C4`'s resetless `DFFHQNx1` (`0.2916 µm²` via `FF_ASYNC_RST=0`, vs `0.3791 µm²` for `DFFASRHQNx1` with reset). When `compile_ultra` autoungroups `C4`'s 8,192 `dff_no_rst` wrappers (unlike `04_ablation_rtl/paper_syn` which kept `-no_autoungroup` and pure `latch_array` without Split-MSB), the `-597.2 µm²` `DHLx1` cell saving in `C5` at 1 KB capacity offsets the Split-MSB overhead (`+194.1 µm²` for async-reset `wdata_q[511:0]`, `+78.4 µm²` extra 256 ICGs, `+97.1 µm²` `hi_is_sext[16][16]` FFs, plus Split-MSB decode/mux logic). Note that [log8llm_acc_buffer.sv](file:///d:/LVThs/NPU_PRJ/NPU_LOG/01_snax_llm_fp4_subsystem/log8llm_acc_buffer.sv) in full-chip context benefits at larger capacity and amortizes `wdata_q`/control over TCDM preload.

---

## 2. Stage 2 — `[C2]` Dynamic Quantizers (16-Lane, 500 MHz)

Reports in [stage2_quant/reports/](file:///d:/LVThs/NPU_PRJ/NPU_LOG/04_ablation_rtl/multivt_500mhz/stage2_quant/reports/), driven by real Llama-3.2-1B FP16 activation rows (`4,000` cycles).

| Quantizer | WNS (ps) | TNS (ps) | Leaf Cells | Comb Area (µm²) | Seq Area (µm²) | **Total Area (µm²)** | Switch (mW) | Internal (mW) | Leakage (µW) | **Real SAIF Pwr (mW)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`log_quantizer`** (SLQ 16-lane) | `+369.46` | `0.00` | `2,041` | `138.01` | `85.67` | **`223.69`** | `0.104` | `0.252` | `0.173` | **`0.357`** |
| **`nvfp4_dyn_quantizer`** (16-lane) | `+4.11` | `0.00` | `8,982` | `693.77` | `127.37` | **`821.15`** | `0.455` | `0.516` | `0.638` | **`0.972`** |
| **Log8LLM Savings (`nvfp4 -> slq`)** | — | — | **`4.40×` fewer** | **`-80.1%`** | **`-32.7%`** | **`3.67×` smaller (`-72.8%`)** | **`-77.1%`** | **`-51.2%`** | **`3.69×` lower** | **`2.72×` lower (`-63.3%`)** |

*(Note: Stage 2 was synthesized on the initial unmerged `.db` set where `report_threshold_voltage_group` did not report `undefined` Vt labels, though `area.rpt` confirms Multi-Vt RVT+LVT cells were used.)*

---

## 3. Stage 3 — `[C3]` Exp-Free Attention Engine vs PULP SoftEx (16-Lane, 500 MHz)

Reports in [stage3_softmax/reports/](file:///d:/LVThs/NPU_PRJ/NPU_LOG/04_ablation_rtl/multivt_500mhz/stage3_softmax/reports/), evaluated on `64` identical RMS-normalized Llama-3.2-1B `Q@K^T/sqrt(64)` score rows (`256` keys/row = `1,024` 16-key blocks).

| Engine | WNS (ps) | TNS (ps) | Leaf Cells | Comb Area (µm²) | Seq Area (µm²) | **Total Area (µm²)** | Switch (mW) | Internal (mW) | Leakage (µW) | **Real SAIF Pwr (mW)** | Cycles / Row | **Energy / Row (pJ)** | Vt Mix RVT / LVT / SLVT (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Log8LLM `[C3]` (`log8llm_c3_attn_engine`)** | `+0.13` | `0.00` | `33,416` | `2,200.56` | `1,388.95` | **`3,589.51`** | `0.640` | `2.850` | `3.00` | **`3.493`** | `16.06` (`1,028` cyc) | **`112.2`** | `99.80 / 0.17 / 0.04` |
| **PULP SoftEx (`softex_datapath_16lane_wrap`, BF16)** | `+0.03` | `0.00` | `99,778` | `7,145.70` | `2,588.74` | **`9,734.44`** | `1.140` | `5.086` | `8.58` | **`6.235`** | `105.83` (`6,773` cyc) | **`1,319.7`** | `99.42 / 0.56 / 0.02` |
| **Log8LLM `[C3]` Advantage** | — | — | **`2.99×` fewer** | **`-69.2%`** | **`-46.3%`** | **`2.71×` smaller (`-63.1%`)** | **`-43.9%`** | **`-44.0%`** | **`2.86×` lower** | **`1.78×` lower (`-44.0%`)** | **`6.59×` faster** | **`11.76×` lower (`-91.5%`)** | — |

### 3.1 Log8LLM `[C3]` Submodule Breakdown
- `u_exp_free_softmax` (`softmax_requantizer`): `1,180.31 µm²` (`32.9%` area), **`1.592 mW`** SAIF (`45.6%` power)
- `u_o32_preload` (`o32_preload_rescaler`): `1,897.12 µm²` (`52.9%` area), **`1.430 mW`** SAIF (`40.9%` power)
- `u_l_accum` (`l_accumulator`): `492.80 µm²` (`13.7%` area), **`0.438 mW`** SAIF (`12.5%` power)
- *Fairness note:* `log8llm_c3_attn_engine` includes full FlashAttention `O_32b` preload rescaling (`u_o32_preload` + `u_l_accum`), accounting for `66.6%` of its area and `53.5%` of its SAIF power, whereas `softex_datapath_16lane_wrap` is purely the BF16 2-pass online softmax compute datapath (without external TCDM/output rescaling) yet is still **`2.71×` larger** and consumes **`11.76×` higher energy/row**.

### 3.2 `05_system_ppa` Bottom-Up `[C3]` Netlist @ 500 MHz SAIF Verification
Extracted directly from `05_system_ppa/log8llm_bottomup/netlist_bu/u_core.v` (`c3_from_05sysppa_top`, `28,687` cells) and evaluated with VCS GLS SAIF at **500 MHz (`2 ns`)** on the identical 64 Llama-3.2-1B attention score rows (`1,028` capture cycles = `16.06 cyc/row`):

| Scope (`05_system_ppa` Netlist @ `500 MHz`) | Area (µm²) | Sw / Int / Leak (mW / mW / µW) | **Real SAIF Pwr (mW)** | **Energy / Row (pJ)** | vs SoftEx 16L (Area / Pwr / Energy) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standalone `u_exp_free_softmax`** | **`1,196.32`** | `0.410 / 1.186 / 1.90` | **`1.599`** | **`51.4`** | `8.14×` / `3.90×` / `25.68×` |
| **`u_exp_free_softmax + u_l_accum`** | **`1,678.81`** | `0.479 / 1.558 / 2.27` | **`2.040`** | **`65.5`** | **`5.80×`** / **`3.06×`** / **`20.14×`** |
| **Full 3-block `c3_from_05sysppa_top` (`+ u_o32_preload`)** | **`2,790.25`** | `0.652 / 1.916 / 3.24` | **`2.572`** | **`82.6`** | **`3.49×`** / **`2.42×`** / **`15.97×`** |

- **Vt Mix (`c3_from_05sysppa_top`):** `99.54%` RVT (`28,556`), `0.26%` LVT (`74`), `0.20%` SLVT (`57`).
- Both `u_exp_free_softmax` (`1.599` vs `1.592 mW`) and `u_l_accum` (`0.441` vs `0.438 mW`) match Stage 3 within `<0.7%`, while `05_system_ppa`'s compact `u_o32_preload` (`1,111.43 µm²`, `0.532 mW`) omits the separate `pv_p_dm` register bank added in Stage 3.

---

## 4. Stage 4 Status
- **Stage 4 (`log8llm_top` @ 500 MHz Multi-Vt):** **SKIPPED** per user direction.
