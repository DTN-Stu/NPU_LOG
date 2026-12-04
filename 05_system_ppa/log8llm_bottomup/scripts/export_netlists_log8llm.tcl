# =============================================================================
# export_netlists_log8llm.tcl - Export 7 Sub-Block DDCs -> Gate-Level Netlists
# Produces netlist_bu/<blk>.v with deterministic top module names (*_gate)
# and prefixes any sub-block *skid_buffer* designs to prevent Top collisions.
# =============================================================================
set BASE_DIR   [file normalize [file dirname [info script]]]
set BU_DDC_DIR [file join $BASE_DIR ddc_bu]
set NET_DIR    [file join $BASE_DIR netlist_bu]
file mkdir $NET_DIR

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

set_app_var target_library    $CELL_DBS
set_app_var link_library      [concat [list "*"] $CELL_DBS]
set_app_var verilogout_no_tri true
set_app_var bus_naming_style  {%s[%d]}

set blk_gate_map [list \
    u_core         log8llm_core_gate \
    u_sfu          log8llm_sfu_gate \
    u_dma          log8llm_dma_gate \
    u_interconnect log8llm_interconnect_gate \
    u_wt_streamer  log8llm_wt_streamer_gate \
    u_write_out    log8llm_write_out_gate \
    u_tile_fsm     log8llm_tile_fsm_gate]

foreach {blk gate_name} $blk_gate_map {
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

puts "INFO: All 7 sub-block gate-level netlists exported."
exit
