#!/bin/bash
set -e
cd ~/log8llm_pnr
INVS=/EDA/Cadence/INNOVUS152/bin/innovus
mkdir -p logs reports out

echo "=== [PNR STAGE 1+2] Floorplan (Compact C-Shape 0.2008 mm^2) + ASAP7 Power Grid ==="
$INVS -no_gui -init run_stage1_2.tcl -log logs/stage1_2 > logs/stage1_2.out 2>&1
echo ">>> Floorplan & Power DRC check:"
cat reports/01_fplan.rpt || true
tail -n 10 reports/02_pwr_drc.rpt || true

echo "=== [PNR STAGE 3] Placement & Pre-CTS Opt (500 MHz) ==="
$INVS -no_gui -init 03_place.tcl -log logs/stage3 > logs/stage3.out 2>&1
echo ">>> Pre-CTS Timing Summary:"
cat reports/03_preCTS_timing/log8llm_top_preCTS.summary || true

echo "=== [PNR STAGE 4] CTS (CCOpt) & Post-CTS Opt (Setup + Hold) ==="
$INVS -no_gui -init 04_cts.tcl -log logs/stage4 > logs/stage4.out 2>&1
echo ">>> Post-CTS Setup & Hold Summary:"
cat reports/04_postCTS_setup/log8llm_top_postCTS.summary || true
cat reports/04_postCTS_hold/log8llm_top_postCTS_hold.summary || true

echo "=== [PNR STAGE 5] Detailed Route, Post-Route Opt, Filler, RC Extract & Signoff ==="
$INVS -no_gui -init 05_route.tcl -log logs/stage5 > logs/stage5.out 2>&1
echo ">>> Post-Route Setup & Hold Summary:"
cat reports/05_postRoute_setup/log8llm_top_postRoute.summary || true
cat reports/05_postRoute_hold/log8llm_top_postRoute_hold.summary || true
echo ">>> Regular Signal Connectivity:"
tail -n 12 reports/05_final_conn_regular.rpt || true
echo ">>> Final DRC:"
tail -n 12 reports/05_final_drc.rpt || true
echo "LOG8LLM_PNR_DONE"
