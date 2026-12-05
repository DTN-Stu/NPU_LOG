if {![info exists DESIGN_NAME]} { set DESIGN_NAME "log_quantizer" }
set PERIOD_PS 2000.0
set_host_options -max_cores 4

set BASE_DIR   [file normalize [file dirname [info script]]]
set RTL_DIR    [file join $BASE_DIR rtl]
set REPORT_DIR [file join $BASE_DIR reports]
set OUTPUT_DIR [file join $BASE_DIR output]
file mkdir $REPORT_DIR
file mkdir $OUTPUT_DIR

set WORK_LIB [file join $BASE_DIR "work_${DESIGN_NAME}"]
file delete -force $WORK_LIB
file mkdir $WORK_LIB
define_design_lib WORK -path $WORK_LIB

set DB_ASAP7 "/home/ICer/vsq_syn/syn/libs/db/asap7"
set DB_MVT   "/home/ICer/asap7_multivt/db"
set CELL_DBS [list \
    [file join $DB_ASAP7 AO_RVT_TT.db] \
    [file join $DB_ASAP7 OA_RVT_TT.db] \
    [file join $DB_ASAP7 SIMPLE_RVT_TT.db] \
    [file join $DB_ASAP7 INVBUF_RVT_TT.db] \
    [file join $DB_ASAP7 SEQ_RVT_TT.db] \
    [file join $DB_MVT   AO_LVT_TT.db] \
    [file join $DB_MVT   OA_LVT_TT.db] \
    [file join $DB_MVT   SIMPLE_LVT_TT.db] \
    [file join $DB_MVT   INVBUF_LVT_TT.db] \
    [file join $DB_MVT   SEQ_LVT_TT.db] \
    [file join $DB_MVT   AO_SLVT_TT.db] \
    [file join $DB_MVT   OA_SLVT_TT.db] \
    [file join $DB_MVT   SIMPLE_SLVT_TT.db] \
    [file join $DB_MVT   INVBUF_SLVT_TT.db] \
    [file join $DB_MVT   SEQ_SLVT_TT.db]]

set_app_var search_path        [concat [list $RTL_DIR $DB_ASAP7 $DB_MVT] [get_app_var search_path]]
set_app_var alib_library_analysis_path "/home/ICer/asap7_multivt"
set_app_var synthetic_library  [list dw_foundation.sldb]
set_app_var target_library     $CELL_DBS
set_app_var link_library       [concat [list "*"] $CELL_DBS]
set_app_var hdlin_auto_save_templates true
set_app_var verilogout_no_tri         true
set_app_var bus_naming_style          {%s[%d]}

set files [list \
    [file join $RTL_DIR slq_encoder.sv] \
    [file join $RTL_DIR nvfp4_dyn_quantizer.sv]]

analyze -format sverilog $files
elaborate $DESIGN_NAME
current_design $DESIGN_NAME
if {[link] == 0} {
    puts "ERROR: Link failed for $DESIGN_NAME!"
    exit 1
}

source [file join $BASE_DIR constraints_500mhz.sdc]
set_max_area 0

compile_ultra -no_autoungroup

redirect [file join $REPORT_DIR ${DESIGN_NAME}_area.rpt]         { report_area -hierarchy }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_power_default.rpt] { report_power -hierarchy }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_timing.rpt]       { report_timing -max_paths 10 -nets -transition_time }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_qor.rpt]          { report_qor }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_vt.rpt]           { report_threshold_voltage_group }

change_names -rules verilog -hierarchy
write -format verilog -hierarchy -output [file join $OUTPUT_DIR ${DESIGN_NAME}_netlist.v]
write -format ddc     -hierarchy -output [file join $OUTPUT_DIR ${DESIGN_NAME}.ddc]
write_sdc -nosplit                       [file join $OUTPUT_DIR ${DESIGN_NAME}.sdc]
exit
