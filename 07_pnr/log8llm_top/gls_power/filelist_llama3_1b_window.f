// =============================================================================
// filelist_llama3_1b_window.f - Post-P&R GLS Filelist for Llama-3.2-1B Window
// =============================================================================

// ASAP7 RVT
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_AO_RVT_TT_201020.v
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_INVBUF_RVT_TT_201020.v
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_OA_RVT_TT_201020.v
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_SEQ_RVT_TT_220101.v
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_SIMPLE_RVT_TT_201020.v
../../../06_gls/lib/asap7_rvt/asap7sc7p5t_TBUF_RVT_TT_260831.v

// ASAP7 LVT
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_AO_LVT_TT_201020.v
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_INVBUF_LVT_TT_201020.v
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_OA_LVT_TT_201020.v
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_SEQ_LVT_TT_220101.v
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_SIMPLE_LVT_TT_201020.v
../../../06_gls/lib/asap7_lvt/asap7sc7p5t_TBUF_LVT_TT_260831.v

// ASAP7 SLVT
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_AO_SLVT_TT_201020.v
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_INVBUF_SLVT_TT_201020.v
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_OA_SLVT_TT_201020.v
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_SEQ_SLVT_TT_220101.v
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_SIMPLE_SLVT_TT_201020.v
../../../06_gls/lib/asap7_slvt/asap7sc7p5t_TBUF_SLVT_TT_260831.v

// SRAM Macro
../../../06_gls/lib/srambank_256x4x72_6t122.v

// Post-P&R Top-Level Gate-Level Netlist (500 MHz)
./log8llm_top_pnr.v

// Full-Shape Llama-3.2-1B Prefill M=16 Windowed GLS Testbench
./tb_log8llm_llama3_1b_prefill_window_gls.sv
