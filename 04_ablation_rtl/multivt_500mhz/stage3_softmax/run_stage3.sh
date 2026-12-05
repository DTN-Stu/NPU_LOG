#!/bin/bash
set -e
DC=/EDA/Synopsys/syn_v201806/bin/dc_shell
mkdir -p logs reports output

$DC -f syn_stage3_multivt.tcl -x "set DESIGN_NAME log8llm_c3_attn_engine" > logs/syn_log8llm_c3_attn_engine.log 2>&1 &
p1=$!
$DC -f syn_stage3_multivt.tcl -x "set DESIGN_NAME softex_datapath_16lane_wrap" > logs/syn_softex_datapath_16lane_wrap.log 2>&1 &
p2=$!
wait $p1 || exit 1
wait $p2 || exit 1

echo "STAGE3_ALL_DONE"
