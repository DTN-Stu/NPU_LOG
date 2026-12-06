# =============================================================================
# read_saif_multivt.tcl - Read gate-level SAIF into DC (ASAP7 Multi-Vt)
# Usage: dc_shell -f read_saif_multivt.tcl -x "set DESIGN_NAME cfg5_log8_int32_lazy_latch; set STIM_TAG real"
# =============================================================================
if {![info exists DESIGN_NAME]} { set DESIGN_NAME "cfg5_log8_int32_lazy_latch" }
if {![info exists STIM_TAG]}    { set STIM_TAG "real" }

set BASE_DIR   [file normalize [file dirname [info script]]]
set REPORT_DIR [file join $BASE_DIR reports]
set OUTPUT_DIR [file join $BASE_DIR output]
set SIM_DIR    [file join $BASE_DIR sim]

set DB_MERGED "/home/ICer/asap7_multivt/merged"
set DB_ASAP7  "/home/ICer/vsq_syn/syn/libs/db/asap7"
set DB_MVT    "/home/ICer/asap7_multivt/db"
set MERGED_DBS [list \
    [file join $DB_MERGED ASAP7_RVT_TT.db] \
    [file join $DB_MERGED ASAP7_LVT_TT.db] \
    [file join $DB_MERGED ASAP7_SLVT_TT.db]]
set SPLIT_DBS [list \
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

set_app_var search_path    [concat [list $DB_MERGED $DB_ASAP7 $DB_MVT] [get_app_var search_path]]
set_app_var target_library $MERGED_DBS
set_app_var link_library   [concat [list "*"] $MERGED_DBS $SPLIT_DBS]

read_ddc [file join $OUTPUT_DIR ${DESIGN_NAME}.ddc]
current_design $DESIGN_NAME
if {[link] == 0} {
    puts "ERROR: Link failed in read_saif for $DESIGN_NAME!"
    exit 1
}

read_saif -input [file join $SIM_DIR ${DESIGN_NAME}_${STIM_TAG}.saif] -instance_name "tb_ablation_saif/dut"
redirect [file join $REPORT_DIR ${DESIGN_NAME}_power_saif_${STIM_TAG}.rpt] { report_power -hierarchy }
puts "INFO: $DESIGN_NAME SAIF ($STIM_TAG) power report written."
exit
