if {![info exists DESIGN_NAME]} { set DESIGN_NAME "log8llm_c3_attn_engine" }
set PERIOD_PS 2000.0
set_host_options -max_cores 4

set BASE_DIR   [file normalize [file dirname [info script]]]
set RTL_DIR    [file join $BASE_DIR rtl]
set S3_DIR     [file join $RTL_DIR softex_deps]
set INC_DIR    [file join $RTL_DIR softex_inc]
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

set_app_var search_path        [concat [list $RTL_DIR $S3_DIR $INC_DIR $DB_ASAP7 $DB_MVT] [get_app_var search_path]]
set_app_var alib_library_analysis_path "/home/ICer/asap7_multivt"
set_app_var synthetic_library  [list dw_foundation.sldb]
set_app_var target_library     $CELL_DBS
set_app_var link_library       [concat [list "*"] $CELL_DBS]
set_app_var hdlin_auto_save_templates true
set_app_var verilogout_no_tri         true
set_app_var bus_naming_style          {%s[%d]}

if {$DESIGN_NAME eq "log8llm_c3_attn_engine"} {
    set files [list \
        [file join $RTL_DIR vsq_rescaler_32b.sv] \
        [file join $RTL_DIR softmax_requantizer.sv] \
        [file join $RTL_DIR l_accumulator.sv] \
        [file join $RTL_DIR o32_preload_rescaler.sv] \
        [file join $RTL_DIR log8llm_c3_attn_engine.sv]]
    analyze -format sverilog -vcs [list "+incdir+$RTL_DIR"] $files
} elseif {$DESIGN_NAME eq "softex_datapath_16lane_wrap"} {
    set files [list \
        [file join $S3_DIR cf_math_pkg.sv] \
        [file join $S3_DIR lzc.sv] \
        [file join $S3_DIR fifo_v3.sv] \
        [file join $S3_DIR fpnew_pkg.sv] \
        [file join $S3_DIR fpnew_classifier.sv] \
        [file join $S3_DIR fpnew_rounding.sv] \
        [file join $S3_DIR fpnew_fma.sv] \
        [file join $S3_DIR fpnew_cast_multi.sv] \
        [file join $S3_DIR hwpe_stream_package.sv] \
        [file join $S3_DIR hwpe_stream_interfaces.sv] \
        [file join $S3_DIR hwpe_stream_fifo.sv] \
        [file join $S3_DIR softex_pkg.sv] \
        [file join $S3_DIR softex_pipeline.sv] \
        [file join $S3_DIR softex_delay.sv] \
        [file join $S3_DIR softex_fp_minmax_rec.sv] \
        [file join $S3_DIR softex_fp_red_minmax.sv] \
        [file join $S3_DIR softex_fp_glob_minmax.sv] \
        [file join $S3_DIR softex_fp_add_rec.sv] \
        [file join $S3_DIR softex_fp_red_sum.sv] \
        [file join $S3_DIR softex_fp_vect_addmul.sv] \
        [file join $S3_DIR expu_schraudolph.sv] \
        [file join $S3_DIR expu_correction.sv] \
        [file join $S3_DIR expu_row.sv] \
        [file join $S3_DIR expu_top.sv] \
        [file join $S3_DIR softex_acc_ctrl.sv] \
        [file join $S3_DIR softex_acc_den_inverter.sv] \
        [file join $S3_DIR softex_acc_datapath.sv] \
        [file join $S3_DIR softex_acc_top.sv] \
        [file join $S3_DIR softex_datapath.sv] \
        [file join $RTL_DIR softex_datapath_16lane_wrap.sv]]
    analyze -format sverilog -vcs [list "+incdir+$INC_DIR" "+define+SYNTHESIS"] $files
} else {
    puts "ERROR: Unknown DESIGN_NAME=$DESIGN_NAME"
    exit 1
}

elaborate $DESIGN_NAME
current_design $DESIGN_NAME
if {[link] == 0} {
    puts "ERROR: Link failed for $DESIGN_NAME!"
    exit 1
}

# Apply unified 500 MHz constraints (both wrappers expose clk and rst_n)
create_clock -name clk -period $PERIOD_PS -waveform [list 0.0 [expr {$PERIOD_PS * 0.5}]] [get_ports clk]
set_clock_uncertainty 50.0 [get_clocks clk]

set rst_port [get_ports -quiet {rst_n reset_n}]
set in_ports [remove_from_collection [all_inputs] [add_to_collection [get_ports clk] $rst_port]]
set_input_transition 50.0 $in_ports
set_driving_cell -lib_cell BUFx4_ASAP7_75t_R -pin Y $in_ports

set_input_delay  -clock clk -max 400.0 $in_ports
set_input_delay  -clock clk -min 0.0   $in_ports
set_output_delay -clock clk -max 400.0 [all_outputs]
set_output_delay -clock clk -min 0.0   [all_outputs]
set_load -pin_load 5.0 [all_outputs]
set_max_transition 100.0 [current_design]
set_max_fanout 48 [current_design]
if {[sizeof_collection $rst_port] > 0} {
    set_false_path -from $rst_port
}

if {$DESIGN_NAME eq "log8llm_c3_attn_engine"} {
    set keep_cells [get_cells -quiet {u_exp_free_softmax u_o32_preload u_l_accum}]
} else {
    set keep_cells [get_cells -quiet {u_softex_datapath}]
}
if {[sizeof_collection $keep_cells] > 0} {
    set_ungroup $keep_cells false
}
compile_ultra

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
