#!/bin/bash
set -e

DC=/EDA/Synopsys/syn_v201806/bin/dc_shell
VCS=/EDA/Synopsys/vcsmx_v201809/bin/vcs
VLIB=/home/ICer/asap7_multivt/verilog

mkdir -p logs sim reports output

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

run_one_config() {
    set -e
    local TOP="$1"
    local DEF="$2"
    local FMT="$3"

    echo "=== [1/3] Synthesis: $TOP ==="
    if [ ! -f "output/${TOP}.ddc" ]; then
        $DC -f syn_cfg_multivt.tcl -x "set DESIGN_NAME $TOP" > "logs/syn_${TOP}.log" 2>&1
    fi

    echo "=== [2/3] GLS + SAIF (real & uniform): $TOP ==="
    mkdir -p "sim_work_${TOP}_real" "sim_work_${TOP}_uniform"

    cp "stim/stim_${FMT}_act.hex" "sim_work_${TOP}_real/stim_act.hex"
    cp "stim/stim_${FMT}_wt.hex"  "sim_work_${TOP}_real/stim_wt.hex"
    (
        cd "sim_work_${TOP}_real"
        $VCS -sverilog -full64 +v2k -timescale=1ns/10ps +nospecify +notimingchecks \
            "${ASAP7_V_FILES[@]}" \
            "../output/${TOP}_netlist.v" \
            "../tb_ablation_saif.sv" \
            +define+${DEF} +define+DUMP_SAIF +define+STIM_LLM_HEX \
            -o "simv_${TOP}_real" > "../logs/vcs_${TOP}_real.log" 2>&1
        "./simv_${TOP}_real" > "../logs/sim_${TOP}_real.log" 2>&1
        mv ablation_dut.saif "../sim/${TOP}_real.saif"
    )

    (
        cd "sim_work_${TOP}_uniform"
        $VCS -sverilog -full64 +v2k -timescale=1ns/10ps +nospecify +notimingchecks \
            "${ASAP7_V_FILES[@]}" \
            "../output/${TOP}_netlist.v" \
            "../tb_ablation_saif.sv" \
            +define+${DEF} +define+DUMP_SAIF +define+STIM_UNIFORM \
            -o "simv_${TOP}_uniform" > "../logs/vcs_${TOP}_uniform.log" 2>&1
        "./simv_${TOP}_uniform" > "../logs/sim_${TOP}_uniform.log" 2>&1
        mv ablation_dut.saif "../sim/${TOP}_uniform.saif"
    )

    echo "=== [3/3] SAIF Power Analysis: $TOP ==="
    $DC -f read_saif_multivt.tcl -x "set DESIGN_NAME $TOP; set STIM_TAG real"    > "logs/pwr_${TOP}_real.log" 2>&1
    $DC -f read_saif_multivt.tcl -x "set DESIGN_NAME $TOP; set STIM_TAG uniform" > "logs/pwr_${TOP}_uniform.log" 2>&1
    echo "=== DONE: $TOP ==="
}

if [ $# -ge 3 ]; then
    run_one_config "$1" "$2" "$3"
else
    run_one_config "cfg5_log8_int32_lazy_latch" "DUT_CFG5" "log8"
    run_one_config "cfg4_log8_int32_lazy_ff"    "DUT_CFG4" "log8"
    run_one_config "cfg6_log8_fp32_ff"          "DUT_CFG6" "log8"
    run_one_config "cfg1_mxfp4_g16_fp32_ff"     "DUT_CFG1" "mxfp4"
    run_one_config "cfg2_nvfp4_fp32_ff"         "DUT_CFG2" "nvfp4"
    run_one_config "cfg_fp8_e4m3_fp32_ff"       "DUT_FP8"  "fp8"
    run_one_config "cfg_fp16_fp32_ff"           "DUT_FP16" "fp16"
    echo "STAGE1_ALL_DONE"
fi
