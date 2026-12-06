# =============================================================================
# read_saif_05sysppa.tcl - Measure 500 MHz SAIF Power on 05_system_ppa [C3] netlist
# =============================================================================
set BASE_DIR   [file normalize [file dirname [info script]]]
set REPORT_DIR [file join $BASE_DIR reports]
set OUTPUT_DIR [file join $BASE_DIR output]
set SIM_DIR    [file join $BASE_DIR sim]
file mkdir $REPORT_DIR

set DB_MERGED "/home/ICer/asap7_multivt/merged"
set CELL_DBS [list \
    [file join $DB_MERGED ASAP7_RVT_TT.db] \
    [file join $DB_MERGED ASAP7_LVT_TT.db] \
    [file join $DB_MERGED ASAP7_SLVT_TT.db]]

set_app_var search_path    [concat [list $DB_MERGED] [get_app_var search_path]]
set_app_var target_library $CELL_DBS
set_app_var link_library   [concat [list "*"] $CELL_DBS]

read_verilog [file join $OUTPUT_DIR c3_from_05sysppa_netlist.v]
current_design c3_from_05sysppa_top
if {[link] == 0} {
    puts "ERROR: Link failed for c3_from_05sysppa_top!"
    exit 1
}

# Match Stage 3 500 MHz operating frequency & I/O environment
create_clock -name clk -period 2000.0 [get_ports clk]
set_clock_uncertainty 50.0 [get_clocks clk]
set in_ports [remove_from_collection [all_inputs] [get_ports clk]]
set_input_transition 50.0 $in_ports
set_load -pin_load 5.0 [all_outputs]
set_false_path -from [get_ports rst_n]

read_saif -input [file join $SIM_DIR c3_from_05sysppa_real.saif] -instance_name "tb_stage3_05sysppa_saif/dut"

redirect [file join $REPORT_DIR c3_from_05sysppa_area.rpt]            { report_area -hierarchy }
redirect [file join $REPORT_DIR c3_from_05sysppa_power_saif_real.rpt] { report_power -hierarchy }
redirect [file join $REPORT_DIR c3_from_05sysppa_vt.rpt]              { report_threshold_voltage_group }

puts "INFO: c3_from_05sysppa_top 500MHz SAIF power report written."
exit
