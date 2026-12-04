#!/bin/bash
set -e
cd ~/log8llm_syn
DC=/EDA/Synopsys/syn_v201806/bin/dc_shell
mkdir -p logs_bu reports_bu ddc_bu netlist_bu logs reports_netlist_bu output_netlist_bu

echo "=== [RE-SYN STAGE 1] u_dma (Area-Optimized Byte-Ring Gearbox @ 600 MHz) ==="
$DC -f syn_subblock_log8llm.tcl -x 'set BLK_TAG u_dma; set TOP_MOD log8llm_dma; set PARAMS "ADDR_WIDTH=32,TCDM_DATA_W=72,TCDM_STRB_W=9,TCDM_PORTS=8,DRAM_DATA_W=512"' > logs_bu/u_dma.log 2>&1

echo ">>> NEW u_dma QoR:"
grep -E "Critical Path Slack|Critical Path Length|Levels of Logic|Total Negative Slack|Leaf Cell Count|Cell Area:|Design Area:" reports_bu/u_dma_qor.rpt || true

echo "=== [STAGE 2] Export 7 Gate Netlists + Netlist-Based Top Synthesis (log8llm_top @ 600 MHz) ==="
$DC -f syn_top_log8llm_bottomup.tcl > logs/syn_top_log8llm_bottomup.log 2>&1

echo ">>> TOP log8llm_top QoR:"
grep -E "Critical Path Slack|Critical Path Length|Levels of Logic|Total Negative Slack|Leaf Cell Count|Cell Area:|Design Area:" reports_netlist_bu/log8llm_top_qor.rpt || true
echo "LOG8LLM_DMA_AND_TOP_DONE"
