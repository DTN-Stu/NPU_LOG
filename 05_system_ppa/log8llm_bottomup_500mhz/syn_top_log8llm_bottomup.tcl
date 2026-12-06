# =============================================================================
# syn_top_log8llm_bottomup.tcl - Netlist-Based Top-Level Bottom-Up Integration
# Phase 0: Exports 7 pre-compiled .ddc sub-blocks -> netlist_bu/*.v (*_gate)
# Phase 1: Reads 7 gate-level netlists + analyzes 8 remaining RTL files
#          (log8llm_top_bu.sv), verifies 32x SRAM macros, runs Stage A
#          (dont_touch netlists) + Stage B (incremental boundary opt @ 500 MHz).
# =============================================================================
set DESIGN_NAME "log8llm_top"
set PERIOD_PS   2000.0
set_host_options -max_cores 8

set BASE_DIR   [file normalize [file dirname [info script]]]
set RTL_DIR    [file join $BASE_DIR rtl]
set SRAM_DIR   [file join $BASE_DIR sram_lib]
set BU_DDC_DIR [file join $BASE_DIR ddc_bu]
set NET_DIR    [file join $BASE_DIR netlist_bu]
set REPORT_DIR [file join $BASE_DIR reports_netlist_bu]
set OUTPUT_DIR [file join $BASE_DIR output_netlist_bu]
file mkdir $NET_DIR
file mkdir $REPORT_DIR
file mkdir $OUTPUT_DIR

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
set SRAM_DB [file join $SRAM_DIR srambank_256x4x72_6t122.db]

set_app_var search_path        [concat [list $RTL_DIR $NET_DIR $DB_ASAP7 $DB_MVT $SRAM_DIR] [get_app_var search_path]]
set_app_var synthetic_library  [list dw_foundation.sldb]
set_app_var target_library     $CELL_DBS
set_app_var link_library       [concat [list "*"] $CELL_DBS [list $SRAM_DB]]
set_app_var hdlin_auto_save_templates true
set_app_var verilogout_no_tri         true
set_app_var bus_naming_style          {%s[%d]}

# =============================================================================
# Phase 0: Export all 7 .ddc sub-blocks -> gate-level Verilog netlists
# =============================================================================
set blk_gate_map [list \
    u_core         log8llm_core_gate \
    u_sfu          log8llm_sfu_gate \
    u_dma          log8llm_dma_gate \
    u_interconnect log8llm_interconnect_gate \
    u_wt_streamer  log8llm_wt_streamer_gate \
    u_write_out    log8llm_write_out_gate \
    u_tile_fsm     log8llm_tile_fsm_gate]

set bu_inst_names {}
foreach {blk gate_name} $blk_gate_map {
    lappend bu_inst_names $blk
    remove_design -all
    read_ddc [file join $BU_DDC_DIR ${blk}.ddc]

    set rf [open [file join $BU_DDC_DIR ${blk}.refname] r]
    set orig_ref [string trim [read $rf]]
    close $rf

    current_design $orig_ref
    if {[link] == 0} {
        puts "ERROR: Link failed while exporting $blk ($orig_ref)! Aborting."
        exit 1
    }

    foreach_in_collection d [get_designs -quiet *skid_buffer*] {
        set dname [get_object_name $d]
        if {$dname ne $orig_ref} {
            rename_design $d "${blk}__${dname}"
        }
    }

    rename_design $orig_ref $gate_name
    current_design $gate_name
    change_names -rules verilog -hierarchy
    write -format verilog -hierarchy -output [file join $NET_DIR ${blk}.v]
    puts "INFO: Exported netlist_bu/${blk}.v (top=$gate_name)"
}

# =============================================================================
# Phase 1: Netlist-Based Top-Level Bottom-Up Integration @ 500 MHz
# =============================================================================
remove_design -all

set WORK_LIB [file join $BASE_DIR work_netlist_bu]
file delete -force $WORK_LIB
file mkdir $WORK_LIB
define_design_lib WORK -path $WORK_LIB

# 1. Read all 7 gate-level netlists
foreach blk $bu_inst_names {
    puts "INFO: Reading gate-level netlist netlist_bu/${blk}.v"
    read_verilog [file join $NET_DIR ${blk}.v]
}

# 2. Analyze & elaborate ONLY the 8 remaining uncompiled RTL files + log8llm_top_bu.sv
set rtl_files [list \
    [file join $RTL_DIR slq_encoder.sv] \
    [file join $RTL_DIR skid_buffer.sv] \
    [file join $RTL_DIR log8llm_stream_act.sv] \
    [file join $RTL_DIR snax_stream_read_256b.sv] \
    [file join $RTL_DIR snax_transpose_buffer.sv] \
    [file join $RTL_DIR snax_transpose_ctrl.sv] \
    [file join $RTL_DIR multi_bank_tcdm_72b.sv] \
    [file join $RTL_DIR log8llm_top_bu.sv]]

analyze -format sverilog -vcs [list "+incdir+$RTL_DIR" "+define+IGC_CELL" "+define+LATCH_CELL" "+define+USE_ASAP7_SRAM"] $rtl_files
elaborate $DESIGN_NAME
current_design $DESIGN_NAME

if {[link] == 0} {
    puts "ERROR: Top-level link failed with unresolved references! Aborting."
    exit 1
}

# Verify all 7 sub-blocks are mapped cleanly
foreach inst $bu_inst_names {
    set c [get_cells $inst]
    set r [get_attribute $c ref_name]
    set unmapped_cnt [sizeof_collection [get_cells -quiet -hier -filter "full_name =~ ${inst}/* && is_hierarchical == false && is_unmapped == true"]]
    set total_cnt    [sizeof_collection [get_cells -quiet -hier -filter "full_name =~ ${inst}/* && is_hierarchical == false"]]
    puts "INFO: Verified $inst ($r): total_leaf=$total_cnt, unmapped_leaf=$unmapped_cnt"
    if {$total_cnt == 0 || $unmapped_cnt > 0} {
        puts "ERROR: Sub-block $inst ($r) is not cleanly mapped! Aborting."
        exit 1
    }
}

# Verify and protect all 32 SRAM macros
set sram_cells [get_cells -hier -filter "ref_name == srambank_256x4x72_6t122"]
puts "INFO: SRAM macro count = [sizeof_collection $sram_cells]"
set_dont_touch $sram_cells true

source [file join $BASE_DIR constraints_log8llm_500mhz.sdc]
set_max_area 0

redirect [file join $REPORT_DIR ${DESIGN_NAME}_check_design.rpt] { check_design }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_check_timing.rpt] { check_timing }

# Stage A: Map remaining Top/Streamers/SLQ/V-Transpose/TCDM RTL while keeping 7 netlists dont_touch
puts "INFO: Netlist Bottom-Up Stage A — Compiling remaining RTL @ 500 MHz..."
set bu_cells [get_cells $bu_inst_names]
set_dont_touch $bu_cells true
compile_ultra -no_autoungroup

# Stage B: Unprotect 7 sub-blocks and run incremental compile for boundary optimization
puts "INFO: Netlist Bottom-Up Stage B — Incremental boundary optimization @ 500 MHz..."
set_dont_touch $bu_cells false
compile_ultra -incremental -no_autoungroup

redirect [file join $REPORT_DIR ${DESIGN_NAME}_area.rpt]           { report_area -hierarchy }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_power_default.rpt]  { report_power -hierarchy }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_timing.rpt]         { report_timing -max_paths 50 -nets -transition_time }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_timing_reg2reg.rpt] { report_timing -from [all_registers -clock_pins] -to [all_registers -data_pins] -max_paths 50 -nets -transition_time }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_qor.rpt]            { report_qor }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_clock_gating.rpt]   { report_clock_gating -verbose }
redirect [file join $REPORT_DIR ${DESIGN_NAME}_vt.rpt]             { report_threshold_voltage_group }

change_names -rules verilog -hierarchy
write -format verilog -hierarchy -output [file join $OUTPUT_DIR ${DESIGN_NAME}.v]
write -format ddc     -hierarchy -output [file join $OUTPUT_DIR ${DESIGN_NAME}.ddc]
write_sdc -nosplit                       [file join $OUTPUT_DIR ${DESIGN_NAME}.sdc]

puts "INFO: Netlist-Based Bottom-Up Top Synthesis for $DESIGN_NAME complete."
exit
