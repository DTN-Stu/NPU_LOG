# =============================================================================
# Stage 5: Detailed Routing, Post-Route Opt, DRC Clean, Filler & Signoff Exports
# =============================================================================
setMultiCpuUsage -localCpu 8
setLibraryUnit -time 1ps -cap 1ff

restoreDesign out/04_cts.enc.dat log8llm_top
set delaycal_use_default_delay_limit 1000

setMaxRouteLayer 6
# Positive setup (+20ps) & hold (+15ps) target slack margins (Innovus units: ns)
setOptMode -setupTargetSlack 0.020 \
    -holdTargetSlack 0.015 \
    -usefulSkew false \
    -allEndPoints true \
    -fixHoldAllowSetupTnsDegrade false

# ASAP7 post-CTS NanoRoute settings (protect routed real CTS clock nets)
setNanoRouteMode -drouteMinimizeLithoEffectOnLayer {t t t t t t t t t t}
setNanoRouteMode -routeWithViaInPin true \
    -routeDesignFixClockNets true \
    -routeTopRoutingLayer 6 \
    -routeBottomRoutingLayer 2

routeDesign
saveDesign out/05_routed.enc

setDelayCalMode -SIAware false
catch {setOptMode -siAware false}
optDesign -postRoute
optDesign -postRoute -hold

# Clean up any post-opt routing DRCs before filler insertion
ecoRoute -fix_drc

# ASAP7 Decap, Tap & Filler sequence
addFiller -cell {DECAPx10_ASAP7_75t_R} -prefix FILLER_DECAP_
addFiller -cell {DECAPx6_ASAP7_75t_R}  -prefix FILLER_DECAP_
addFiller -cell {DECAPx4_ASAP7_75t_R}  -prefix FILLER_DECAP_
addFiller -cell {TAPCELL_ASAP7_75t_R}  -prefix FILLER_TAP_
addFiller -cell {FILLER_ASAP7_75t_R FILLERxp5_ASAP7_75t_R} -prefix FILLER_

# Post-route RC extraction & Signoff timing/power/DRC
setExtractRCMode -engine postRoute -effortLevel medium
extractRC
rcOut -spef out/log8llm_top_500m.spef

timeDesign -postRoute -outDir reports/05_postRoute_setup
timeDesign -postRoute -hold -outDir reports/05_postRoute_hold
report_area > reports/05_final_area.rpt
report_power > reports/05_final_power.rpt

verifyConnectivity -type regular -noAntenna -error 1000 -report reports/05_final_conn_regular.rpt
verifyConnectivity -type all     -noAntenna -error 1000 -report reports/05_final_conn.rpt
verify_drc -limit 1000 -report reports/05_final_drc.rpt

defOut -floorplan -netlist -routing out/log8llm_top_500m.def.gz
saveNetlist out/log8llm_top_pnr.v
saveDesign out/05_final.enc
puts "INFO: Stage 5 (05_route.tcl) COMPLETE!"
exit
