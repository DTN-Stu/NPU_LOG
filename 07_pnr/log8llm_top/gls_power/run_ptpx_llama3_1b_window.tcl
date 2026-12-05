# =============================================================================
# run_ptpx_llama3_1b_window.tcl - Post-Route PrimeTime PX (pt_shell)
# Full-Shape Llama-3.2-1B Layer 0 Prefill M=16 Windowed SAIF + Fixed SRAM .db
# =============================================================================
set_host_options -max_cores 1

set power_enable_analysis true
set power_analysis_mode averaged

set DB_ASAP7 "/home/ICer/vsq_syn/syn/libs/db/asap7"
set DB_MVT   "/home/ICer/asap7_multivt/db"
set SRAM_DB  "/tmp/ptpx_run/sram_lib_fixed/srambank_256x4x72_6t122.db"

set CELL_DBS [list \
    $DB_ASAP7/AO_RVT_TT.db     $DB_ASAP7/OA_RVT_TT.db     $DB_ASAP7/SIMPLE_RVT_TT.db     $DB_ASAP7/INVBUF_RVT_TT.db     $DB_ASAP7/SEQ_RVT_TT.db \
    $DB_MVT/AO_LVT_TT.db       $DB_MVT/OA_LVT_TT.db       $DB_MVT/SIMPLE_LVT_TT.db       $DB_MVT/INVBUF_LVT_TT.db       $DB_MVT/SEQ_LVT_TT.db \
    $DB_MVT/AO_SLVT_TT.db      $DB_MVT/OA_SLVT_TT.db      $DB_MVT/SIMPLE_SLVT_TT.db      $DB_MVT/INVBUF_SLVT_TT.db      $DB_MVT/SEQ_SLVT_TT.db]

set target_library $CELL_DBS
set link_library   [concat [list "*"] $CELL_DBS [list $SRAM_DB]]

puts "=== PTPX 1/6: Reading Post-P&R Gate Netlist ==="
read_verilog /tmp/ptpx_run/log8llm_top_pnr.v
current_design log8llm_top
link_design log8llm_top

puts "=== PTPX 2/6: Loading 500 MHz SDC & Propagated Clock ==="
source /tmp/ptpx_run/log8llm_500mhz.sdc
set_propagated_clock [all_clocks]
report_units

puts "=== PTPX 3/6: Reading Post-Route SPEF Parasitics ==="
read_parasitics -format spef /tmp/ptpx_run/log8llm_top_500m.spef.gz
report_annotated_parasitics > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_parasitics.rpt

puts "=== PTPX 4/6: Reading Llama-3.2-1B Windowed SAIF ==="
read_saif -strip_path tb_log8llm_llama3_1b_prefill_window_gls/dut /tmp/ptpx_run/log8llm_top_llama3_1b_window.saif

puts "=== PTPX 5/6: Updating Power ==="
update_power
check_power > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_check_power.rpt

puts "=== PTPX 6/6: Writing Power & Activity Reports ==="
report_switching_activity > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_switching_activity.rpt
report_power -nosplit > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_power_summary.rpt
report_power -verbose -nosplit > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_power_verbose.rpt
report_power -hierarchy -levels 3 -nosplit > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_power_hier.rpt
report_power -hierarchy -levels 5 -nosplit > /tmp/ptpx_run/reports_llama3_1b_window/ptpx_power_hier_deep.rpt

puts "PTPX_LLAMA3_1B_WINDOW_COMPLETE"
exit
