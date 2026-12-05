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

run_quant() {
    local TOP="$1"
    local DEF="$2"
    $DC -f syn_quant_multivt.tcl -x "set DESIGN_NAME $TOP" > "logs/syn_${TOP}.log" 2>&1
    mkdir -p "sim_work_${TOP}"
    cp ../stim/stim_fp16_act.hex "sim_work_${TOP}/stim_fp16_act.hex"
    (
        cd "sim_work_${TOP}"
        $VCS -sverilog -full64 +v2k -timescale=1ns/10ps +nospecify +notimingchecks \
            "${ASAP7_V_FILES[@]}" \
            "../output/${TOP}_netlist.v" \
            "../tb_quantizer_saif.sv" \
            +define+${DEF} +define+DUMP_SAIF \
            -o "simv_${TOP}" > "../logs/vcs_${TOP}.log" 2>&1
        "./simv_${TOP}" > "../logs/sim_${TOP}.log" 2>&1
        mv quant_dut.saif "../sim/${TOP}_real.saif"
    )
    $DC -f read_saif_quant.tcl -x "set DESIGN_NAME $TOP" > "logs/pwr_${TOP}.log" 2>&1
}

run_quant "log_quantizer"       "DUT_SLQ"    &
run_quant "nvfp4_dyn_quantizer" "DUT_NVFP4Q" &
wait

echo "STAGE2_ALL_DONE"
