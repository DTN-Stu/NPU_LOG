#!/bin/bash
set -e
DC=/EDA/Synopsys/syn_v201806/bin/dc_shell
VCS=/EDA/Synopsys/vcsmx_v201809/bin/vcs
VLIB=/home/ICer/asap7_multivt/verilog
mkdir -p logs sim reports

ASAP7_V_FILES=(
    "$VLIB/asap7_rvt/asap7sc7p5t_AO_RVT_TT_201020.v"
    "$VLIB/asap7_rvt/asap7sc7p5t_INVBUF_RVT_TT_201020.v"
    "$VLIB/asap7_rvt/asap7sc7p5t_OA_RVT_TT_201020.v"
    "$VLIB/asap7_rvt/asap7sc7p5t_SEQ_RVT_TT_220101.v"
    "$VLIB/asap7_rvt/asap7sc7p5t_SIMPLE_RVT_TT_201020.v"
    "$VLIB/asap7_lvt/asap7sc7p5t_AO_LVT_TT_201020.v"
    "$VLIB/asap7_lvt/asap7sc7p5t_INVBUF_LVT_TT_201020.v"
    "$VLIB/asap7_lvt/asap7sc7p5t_OA_LVT_TT_201020.v"
    "$VLIB/asap7_lvt/asap7sc7p5t_SEQ_LVT_TT_220101.v"
    "$VLIB/asap7_lvt/asap7sc7p5t_SIMPLE_LVT_TT_201020.v"
    "$VLIB/asap7_slvt/asap7sc7p5t_AO_SLVT_TT_201020.v"
    "$VLIB/asap7_slvt/asap7sc7p5t_INVBUF_SLVT_TT_201020.v"
    "$VLIB/asap7_slvt/asap7sc7p5t_OA_SLVT_TT_201020.v"
    "$VLIB/asap7_slvt/asap7sc7p5t_SEQ_SLVT_TT_220101.v"
    "$VLIB/asap7_slvt/asap7sc7p5t_SIMPLE_SLVT_TT_201020.v"
)

run_stage3_saif() {
    local TOP="$1"
    local DEF="$2"
    shift 2
    local EXTRA_SV=("$@")

    echo "=== [1/2] VCS GLS + SAIF: $TOP ==="
    mkdir -p "sim_work_${TOP}_real"
    cp stim/stim_attn_q16.hex  "sim_work_${TOP}_real/stim_attn_q16.hex"
    cp stim/stim_attn_bf16.hex "sim_work_${TOP}_real/stim_attn_bf16.hex"
    cp stim/stim_o32_rd.hex    "sim_work_${TOP}_real/stim_o32_rd.hex"
    (
        cd "sim_work_${TOP}_real"
        $VCS -sverilog -full64 +v2k -timescale=1ns/10ps +nospecify +notimingchecks \
            "${ASAP7_V_FILES[@]}" \
            "${EXTRA_SV[@]}" \
            "../output/${TOP}_netlist.v" \
            "../tb_stage3_saif.sv" \
            +define+${DEF} +define+DUMP_SAIF +define+SYNTHESIS \
            -o "simv_${TOP}" > "../logs/vcs_${TOP}_real.log" 2>&1
        "./simv_${TOP}" > "../logs/sim_${TOP}_real.log" 2>&1
        mv stage3_dut.saif "../sim/${TOP}_real.saif"
    )

    echo "=== [2/2] DC SAIF Power: $TOP ==="
    $DC -f read_saif_stage3.tcl -x "set DESIGN_NAME $TOP" > "logs/pwr_${TOP}_real.log" 2>&1
    echo "=== DONE Stage 3 SAIF: $TOP ==="
}

run_stage3_saif "log8llm_c3_attn_engine"     "DUT_LOG8LLM"
run_stage3_saif "softex_datapath_16lane_wrap" "DUT_SOFTEX" \
    "../rtl/softex_deps/cf_math_pkg.sv" \
    "../rtl/softex_deps/fpnew_pkg.sv" \
    "../rtl/softex_deps/softex_pkg.sv"

echo "STAGE3_SAIF_ALL_DONE"
