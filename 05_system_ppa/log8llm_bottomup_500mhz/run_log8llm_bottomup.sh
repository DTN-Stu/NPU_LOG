#!/bin/bash
set -e
cd ~/log8llm_syn_500mhz
DC=/EDA/Synopsys/syn_v201806/bin/dc_shell
mkdir -p logs_bu reports_bu ddc_bu logs reports output

echo "=== [STAGE 1A] u_core + u_sfu (4 cores each) ==="
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_core; set TOP_MOD log8llm_core; set PARAMS "NUM_LANES_P=16,ACC_DEPTH_P=16,PKT_W=72,ACC_USE_FF=0"' > logs_bu/u_core.log 2>&1 &
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_sfu;  set TOP_MOD snax_llm_sfu_opt_pipe; set PARAMS "NUM_LANES=16,ALU_LANES=8"' > logs_bu/u_sfu.log 2>&1 &
wait

echo "=== [STAGE 1B] u_dma + u_interconnect ==="
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_dma;          set TOP_MOD log8llm_dma;           set PARAMS "ADDR_WIDTH=32,TCDM_DATA_W=72,TCDM_STRB_W=9,TCDM_PORTS=8,DRAM_DATA_W=512"' > logs_bu/u_dma.log 2>&1 &
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_interconnect; set TOP_MOD tcdm_interconnect_llm; set PARAMS "DATA_WIDTH=72,STRB_WIDTH=9,ADDR_WIDTH=32,NUM_BANKS=32,BANK_DEPTH=1024"' > logs_bu/u_interconnect.log 2>&1 &
wait

echo "=== [STAGE 1C] u_wt_streamer + u_write_out ==="
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_wt_streamer; set TOP_MOD log8llm_stream_wt_16ch;   set PARAMS "DATA_WIDTH=72,ADDR_WIDTH=32,NUM_LANES=16"' > logs_bu/u_wt_streamer.log 2>&1 &
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_write_out;   set TOP_MOD log8llm_stream_write_out; set PARAMS "DATA_WIDTH=72,ADDR_WIDTH=32,NUM_LANES=16,STRB_WIDTH=9"' > logs_bu/u_write_out.log 2>&1 &
wait

echo "=== [STAGE 1D] u_tile_fsm ==="
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_tile_fsm; set TOP_MOD log8llm_tile_fsm; set PARAMS "ADDR_WIDTH=32,NUM_LANES=16,ACC_DEPTH=16"' > logs_bu/u_tile_fsm.log 2>&1

echo "=== [STAGE 1 SUMMARY] ==="
for r in reports_bu/*_qor.rpt; do
    echo ">>> $r"
    grep -E "Critical Path Slack|Critical Path Length|Levels of Logic|Total Negative Slack|Cell Area:" "$r" || true
done

echo "=== [STAGE 2] Top-Level Incremental Integration (log8llm_top @ 500 MHz) ==="
$DC -f syn_top_log8llm_bottomup.tcl > logs/syn_top_log8llm_bottomup.log 2>&1
echo "LOG8LLM_BOTTOMUP_DONE"
