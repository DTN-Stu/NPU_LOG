# =============================================================================
# Stage 4: Clock Tree Synthesis (CCOpt) & Post-CTS Optimization (500 MHz)
#   1. Clears inherited dont_touch_network on clk & gclk_col[*] so CCOpt builds
#      a REAL balanced multi-level buffer tree across all ~25,140 sinks + 512 ICGs.
#   2. Compact clock cell sets (<15 each, incl. RVT+LVT ICGs) -> fast clean CTS.
#   3. Realistic 500 MHz targets: target_skew=35ps, target_max_trans=45ps.
#   4. Positive target slack margins: +20ps setup (0.020ns), +15ps hold (0.015ns).
# =============================================================================
setMultiCpuUsage -localCpu 8
setLibraryUnit -time 1ps -cap 1ff

restoreDesign out/03_place.enc.dat log8llm_top

# Reload clean SDC (no dont_touch_network on clk) and explicitly clear net dont_touch
update_constraint_mode -name cm_func_500m -sdc_files [list /home/ICer/log8llm_pnr/log8llm_500mhz.sdc]
set_interactive_constraint_modes [all_constraint_modes -active]
catch {set_dont_touch [get_nets clk] false}
catch {set_dont_touch [get_nets -hierarchical *gclk_col*] false}
set_interactive_constraint_modes {}
catch {setAttribute -net clk -dont_touch false}
puts "INFO: clk dont_touch cleared; proceeding to CTS setup"

set delaycal_use_default_delay_limit 1000
setMaxRouteLayer 6

# Positive setup (+20ps) & hold (+15ps) target slack margins (Innovus units: ns)
setOptMode -setupTargetSlack 0.020 \
    -holdTargetSlack 0.015 \
    -usefulSkew false \
    -allEndPoints true \
    -fixHoldAllowSetupTnsDegrade false

# ASAP7 CTS NanoRoute settings
setNanoRouteMode -drouteMinimizeLithoEffectOnLayer {f t t t t t t t t t} \
    -routeTopRoutingLayer 5 \
    -routeBottomRoutingLayer 2 \
    -routeWithViaInPin true

# Compact clock cell sets (7 buf, 6 inv, 7 ICG incl. existing RVT ICGx4_R)
set_ccopt_property buffer_cells [list \
    BUFx2_ASAP7_75t_L BUFx4_ASAP7_75t_L BUFx6f_ASAP7_75t_L \
    BUFx8_ASAP7_75t_L BUFx12f_ASAP7_75t_L BUFx16f_ASAP7_75t_L BUFx24_ASAP7_75t_L]
set_ccopt_property inverter_cells [list \
    INVx2_ASAP7_75t_L INVx4_ASAP7_75t_L INVx6_ASAP7_75t_L \
    INVx8_ASAP7_75t_L INVx11_ASAP7_75t_L INVx13_ASAP7_75t_L]
set_ccopt_property clock_gating_cells [list \
    ICGx2_ASAP7_75t_R ICGx4_ASAP7_75t_R ICGx8DC_ASAP7_75t_R \
    ICGx2_ASAP7_75t_L ICGx4_ASAP7_75t_L ICGx6p67DC_ASAP7_75t_L ICGx8DC_ASAP7_75t_L]

# Physically realistic 500 MHz (2000 ps) clock targets (~1.75% skew, ~2.25% slew)
set_ccopt_property target_skew 35ps
set_ccopt_property target_max_trans 45ps

# Properly assign route types for top/trunk (M4-M5) and leaf (M3-M5)
create_route_type -name ccopt_route_trunk -bottom_preferred_layer 4 -top_preferred_layer 5
create_route_type -name ccopt_route_leaf  -bottom_preferred_layer 3 -top_preferred_layer 5
set_ccopt_property route_type ccopt_route_trunk -net_type top
set_ccopt_property route_type ccopt_route_trunk -net_type trunk
set_ccopt_property route_type ccopt_route_leaf  -net_type leaf

create_ccopt_clock_tree_spec
ccopt_design -cts

optDesign -postCTS
optDesign -postCTS -hold

timeDesign -postCTS -outDir reports/04_postCTS_setup
timeDesign -postCTS -hold -outDir reports/04_postCTS_hold
report_ccopt_clock_trees -file reports/04_cts_trees.rpt
report_ccopt_skew_groups -file reports/04_cts_skew.rpt

saveDesign out/04_cts.enc
puts "INFO: Stage 4 (04_cts.tcl) COMPLETE!"
exit
