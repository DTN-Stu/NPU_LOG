if {![info exists DESIGN_NAME]} { set DESIGN_NAME "log_quantizer" }

set BASE_DIR   [file normalize [file dirname [info script]]]
set REPORT_DIR [file join $BASE_DIR reports]
set OUTPUT_DIR [file join $BASE_DIR output]
set SIM_DIR    [file join $BASE_DIR sim]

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

set_app_var search_path    [concat [list $DB_ASAP7 $DB_MVT] [get_app_var search_path]]
set_app_var target_library $CELL_DBS
set_app_var link_library   [concat [list "*"] $CELL_DBS]

read_ddc [file join $OUTPUT_DIR ${DESIGN_NAME}.ddc]
current_design $DESIGN_NAME
link

read_saif -input [file join $SIM_DIR ${DESIGN_NAME}_real.saif] -instance_name "tb_quantizer_saif/dut"
redirect [file join $REPORT_DIR ${DESIGN_NAME}_power_saif_real.rpt] { report_power -hierarchy }
exit
