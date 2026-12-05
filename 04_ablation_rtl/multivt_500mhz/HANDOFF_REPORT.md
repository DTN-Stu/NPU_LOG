# Handoff Report: ASAP7 7nm Multi-Vt @ 500 MHz Synthesis & Power Suite

**Date:** 2026-12-05
**Workspace:** `c:\Users\nguyen\Desktop\NPU_LOG\04_ablation_rtl\multivt_500mhz\`
**Target Server:** `ssh eda` (`EDAServer`, physically **4 available CPU cores**, Synopsys DC `O-2018.06-SP1`, VCS `O-2018.09-SP2`)
**Current Remote State:** All DC/VCS processes stopped cleanly (`CLEAN_NO_PROCS`). `paper/main.tex` untouched.

---

## 1. Status Summary (Stages 1–4)

| Stage | Scope | Status | Verified Artifacts / Notes |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Iso-256-MAC Core Ablation (`C1`–`C5`, `FP8`, `FP16`) | **STOPPED** (RTL & Functional Sim **DONE**; Synth **STOPPED**) | RTL updated to use common `dot_product_16.sv` and `latch_array_grp.sv` + `lane_cleared`. VCS functional sim passed (`129/129` drains `C4==C5`, `0` errors). Synthesis stopped by user due to excessive runtime. |
| **Stage 2** | `[C2]` Dynamic Quantizers (`log_quantizer` vs `nvfp4_dyn_quantizer`) | **COMPLETED & VERIFIED** | Full DC Multi-Vt synthesis + 4000-cycle VCS gate-level Real Llama-3.2-1B SAIF power downloaded locally to `stage2_quant/reports/`. |
| **Stage 3** | `[C3]` Attention (`log8llm_c3_attn_engine` vs `softex_datapath_16lane_wrap`) | **STOPPED BEFORE COMPLETION** | `pulp-platform/softex` cloned (`03_baselines/softex/`), DC `O-2018.06` incompatibilities fixed, both elaborated & linked cleanly (`ELAB_LINK_SUCCESS`). Synthesis killed at `2h23m` by user before finishing. |
| **Stage 4** | Full-Chip `log8llm_top` @ 500 MHz | **SKIPPED** | Skipped per explicit user update. |

---

## 2. Post-Mortem: Concrete Mistakes ("NHỮNG ĐIỂM SAI / NGU ĐỐT ĐÃ MẮC PHẢI")

The next agent MUST read these mistakes before running any synthesis on `eda`, so none of this multi-hour waste repeats:

### Mistake 1 — Preserving 10,160+ 1-bit / tiny leaf hierarchies with `compile_ultra -no_autoungroup` (Stage 1)
- Updating `C1`–`C3` to `dot_product_16.sv` added `256` `fp4_mult_lut` + `1,456` `compressor_4to2` modules per 256-MAC core, alongside `8,192` `dff_no_rst` + `256` `icg_cell` wrappers in `u_ff_acc` (`>10,160` hierarchical sub-designs per core).
- Running `compile_ultra -no_autoungroup` forced DC to preserve and optimize across all `10,160+` tiny leaf boundaries across 15 Multi-Vt `.db` libraries, causing Stage 1 Batch 1 (`cfg1` + `cfg2`) to stall **83 minutes** without completing Mapping before being killed.
- A partial fix (`set_ungroup` on `{fp4_mult_lut* compressor_4to2* dff_no_rst* dff*}`) was added later in `syn_cfg_multivt.tcl`, after which `cfg1` reached `WNS = 0.00` (`8959.0 um2`) at `25:39`, before Stage 1 was halted per user direction.

### Mistake 2 — Requesting `-max_cores 8` and running 2 heavy `compile_ultra` jobs concurrently on a 4-core server
- `EDAServer` only has **4 available CPU cores** (`dc_shell` explicitly warns: `Warning: You requested 8 cores. However, the host EDAServer only has 4 available cores. The tool will ignore the request and use -max_cores 4. (UIO-230)`).
- Running pairs in parallel (`cfg1 & cfg2`, `log_quantizer & nvfp4_dyn_quantizer`, `log8llm_c3_attn_engine & softex_datapath_16lane_wrap`) starved each job to ~1.7–1.9 effective cores and created memory/library-analysis contention across 15 `.db` files.

### Mistake 3 — Weak driving cell (`NAND2x1_ASAP7_75t_R`) on wide 256b/512b buses + `set_max_area 0` in `syn_stage3_multivt.tcl`
- `stage3_softmax/syn_stage3_multivt.tcl` constrained all inputs (`score_in` = 512-bit, `rd_data_i` = 256-bit, `in_data_i` = 256-bit) using `set_driving_cell -lib_cell NAND2x1_ASAP7_75t_R -pin Y` (a tiny `1x` drive cell) alongside `set_load 0.02`, `set_input_delay 400.0`, `set_output_delay 400.0`, and `set_max_area 0`.
- Compare against the repo's working `05_system_ppa/log8llm_bottomup/scripts/syn_subblock_log8llm.tcl` (line 113), which uses `BUFx4_ASAP7_75t_R` (and sets `set_max_transition 100.0`, `set_max_fanout 48`).
- Driving massive buses with `NAND2x1` + `set_max_area 0` produced huge initial DRC cost (`RULE COST = 164,850.9` on `softex_datapath_16lane_wrap` and `12,096.9` on `log8llm_c3_attn_engine`), trapping `compile_ultra` in `WLM Backend Optimization` / `Phase 4` for hours trying to repair transition/capacitance DRCs and area simultaneously.

### Mistake 4 — `-no_autoungroup` on Stage 3 sub-blocks + failing to prevent 8–9× `OPT-1311` re-runs per compile
- ASAP7 `.db` files generated/staged on `eda` produce **48-byte placeholder `.alib` files** (`(placeholder)`), even after running `alib_analyze_libs` once into `/home/ICer/asap7_multivt`.
- Because `alib` remained placeholder, `compile_ultra` re-ran `OPT-1311` (`Proceeding with library analysis`, ~3–4 minutes single-threaded per invocation) **8–9 times** across `Pass 1 Mapping`, `Mapping Optimization`, `WLM Backend`, and `HSVT Pass`. That alone caused even the tiny Stage 2 quantizers (`223.69 um2` and `821.15 um2`) to take **35.2 min** and **43.4 min** wall time.
- In Stage 3, keeping `-no_autoungroup` across dozens of `lzc`, `fpnew_classifier`, `fpnew_rounding`, `vsq_rescaler_32b`, and `DW01_sub` sub-blocks compounded with `OPT-1311` and `RULE COST` caused `>2h23m` runtime with neither design finishing.

### Mistake 5 — Poor monitoring discipline (waiting passively too long on stalled runs)
- Failed to abort and re-architect immediately after 15–20 minutes when Stage 1 Batch 1 (83 min wasted) and Stage 3 (`>2h23m` wasted) showed multi-tens-of-minutes gaps with zero `ELAPSED` progress.

---

## 3. Verified Completed Work (Do Not Re-run)

### 3.1 Multi-Vt Libraries Staged on `eda`
All 15 Multi-Vt `.db` libraries and 15 Verilog cell models are verified present on `eda`:
- RVT `.db`: `/home/ICer/vsq_syn/syn/libs/db/asap7/{AO,OA,SIMPLE,INVBUF,SEQ}_RVT_TT.db`
- LVT/SLVT `.db`: `/home/ICer/asap7_multivt/db/{AO,OA,SIMPLE,INVBUF,SEQ}_{LVT,SLVT}_TT.db`
- Verilog (for VCS GLS): `/home/ICer/asap7_multivt/verilog/asap7_{rvt,lvt,slvt}/asap7sc7p5t_*_{RVT,LVT,SLVT}_TT_*.v`
- **Important SSH rule:** Never use `scp` on `eda` (`.bashrc` prints `lmgrd` banner to stdout). Always use `tar | ssh eda ...` (or the scratch helper `eda_xfer.py`).

### 3.2 Stage 2 Completed Results (`500 MHz`, `2000.0 ps`, ASAP7 7nm Multi-Vt `0.7 V / 25 C`)
All reports are downloaded locally in `04_ablation_rtl/multivt_500mhz/stage2_quant/reports/` and logs in `stage2_quant/logs/`:

| Design | WNS (ps) | TNS (ps) | Leaf Cells | Comb (`um²`) | Seq (`um²`) | Total Area (`um²`) | Default Pwr (mW) | Real Llama-3.2-1B SAIF Pwr (mW) | Compile Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`log_quantizer`** (`slq_encoder.sv`) | `+369.46` | `0.00` | `2,041` | `138.01` | `85.67` | **`223.69`** | `0.187` | **`0.357`** (`Sw 0.104 / Int 0.252 / Leak 1.73e+05 pW`) | `2114.74 s` (~35.2 min) |
| **`nvfp4_dyn_quantizer`** (`nvfp4_dyn_quantizer.sv`) | `+4.11` | `0.00` | `8,982` | `693.77` | `127.37` | **`821.15`** | `0.368` | **`0.972`** (`Sw 0.455 / Int 0.516 / Leak 6.38e+05 pW`) | `2601.54 s` (~43.4 min) |

- Note on Vt reporting: `report_threshold_voltage_group` prints `undefined` because ASAP7 `.db`s lack the `default_threshold_voltage_group` Liberty attribute, though `Library(s) Used` confirms Multi-Vt cells (`SIMPLE_LVT`, `OA_LVT`, `RVT`) were mapped. Exact RVT/LVT/SLVT counts can be parsed from `stage2_quant/output/*_netlist.v` on `eda` via `_ASAP7_75t_R` / `_L` / `_SL` cell suffixes.
- VCS GLS (`tb_quantizer_saif.sv`): both designs completed 4000 cycles cleanly (`stim_fp16_act.hex`).

### 3.3 Stage 1 & Stage 3 Assets Already Prepared & Verified Up to Elaboration/Sim
- **Stage 1 (`04_ablation_rtl/multivt_500mhz/`)**:
  - Updated RTL: `rtl/{MXFP4_g16_MUL,NVFP4_MUL,LOG8_MUL}.sv` (using `dot_product_16.sv`), `rtl/log8_int32_lazy_core.sv` (`latch_array_grp.sv` + per-lane `lane_cleared` fix for `C5`), `rtl/cfg_fp8_e4m3_fp32_ff.sv`, `rtl/cfg_fp16_fp32_ff.sv`.
  - Real Llama-3.2-1B & Uniform stimuli in `stim/stim_{mxfp4,nvfp4,log8,fp8,fp16}_{act,wt}.hex`.
  - VCS functional verification passed (`eda:/home/ICer/multivt_500mhz/logs/sim_verify.log`: `Drains checked (C4==C5): 129, Errors: 0`, `ALL_STAGE1_VERIFICATION_PASSED`).
- **Stage 3 (`04_ablation_rtl/multivt_500mhz/stage3_softmax/` & `03_baselines/softex/`)**:
  - `pulp-platform/softex` + exact `Bender.yml` dependencies (`cvfpu` `pulp-v0.1.3`, `common_cells` `v1.32.0`, `hwpe-stream` `3bc9694`) cloned in `03_baselines/softex/`.
  - Isolated 16-lane BF16 compute datapath wrapper: `stage3_softmax/rtl/softex_datapath_16lane_wrap.sv` (strips PULP HCI / TCDM streamers & peripheral control regs).
  - Our `[C3]` 16-lane wrapper: `stage3_softmax/rtl/log8llm_c3_attn_engine.sv` (`softmax_requantizer` + `l_accumulator` + `o32_preload_rescaler`).
  - Synopsys DC `O-2018.06` compatibility patches applied in `stage3_softmax/rtl/softex_deps/` & `softex_inc/` (`cf_math_pkg.sv`, `registers.svh`, `softex_pkg.sv`, `expu_schraudolph.sv`, `softex_fp_add_rec.sv`, `softex_pipeline.sv`). Both Stage 3 tops **elaborate & link cleanly (`ELAB_LINK_SUCCESS`)** on `eda`.
  - Last observed intermediate numbers before Stage 3 was stopped: `log8llm_c3_attn_engine` had reached `WNS = 0.00` and `AREA = 3829.1 um2` at `2:20:39` during `WLM Backend Optimization` (down from `4001.7 um2`); `softex_datapath_16lane_wrap` was still in `Mapping Optimization` after initial `10517.5 um2`. (Neither wrote final `.rpt` files because both were stopped cleanly per user order.)

---

## 4. Recommended Fixes & Action Plan for the Next Agent

1. **Ask the user first** whether they want **Stage 3 only** or **Stage 1 + Stage 3**, and confirm acceptable synthesis speed/effort settings before launching anything heavy.
2. **Fix SDC & driving strength** in `syn_stage3_multivt.tcl` (and `constraints_500mhz.sdc`):
   - Replace `NAND2x1_ASAP7_75t_R` with `BUFx4_ASAP7_75t_R` (matching `05_system_ppa/log8llm_bottomup/scripts/syn_subblock_log8llm.tcl`) so wide 256b/512b buses don't blow up `RULE COST`.
   - Remove unnecessary `set_clock_gating_check` / `set_max_time_borrow` when not using latches, or align SDC directly with `syn_subblock_log8llm.tcl`.
3. **Allow hierarchical ungrouping** (drop `-no_autoungroup`, or use `compile_ultra` + `set_ungroup false` *only* on the few top architectural blocks whose area/power you want to report separately such as `u_ff_acc`, `u_core/u_acc`, `u_exp_free_softmax`, `u_o32_preload`, `u_l_accum`). Never leave thousands of `lzc`, `fpnew_classifier`, `fpnew_rounding`, `vsq_rescaler_32b`, `compressor_4to2`, `fp4_mult_lut`, `dff_no_rst` boundaries un-ungrouped.
4. **Run ONE synthesis job at a time with `-max_cores 4`** (since `EDAServer` only has 4 physical cores).
5. **Investigate/resolve `OPT-1311` placeholder `.alib` re-analysis before multi-config runs** (or test runtime on `log8llm_c3_attn_engine` alone first with a strict 15-minute watchdog — if a single fixed module still takes >20 min, stop immediately and inspect `report_timing` / `compile` vs `compile_ultra` options rather than waiting hours).
