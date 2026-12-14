# =============================================================================
# build_kv260.tcl - Vivado 2025.1 Batch Build for Log8LLM on AMD Kria KV260
# Usage:
#   vivado -mode batch -nojournal -source build_kv260.tcl
#   vivado -mode batch -nojournal -source build_kv260.tcl -tclargs full 125
#   vivado -mode batch -nojournal -source build_kv260.tcl -tclargs validate_only 125
# =============================================================================
set BUILD_MODE "full"
set TARGET_MHZ 125
if {$argc >= 1 && [lindex $argv 0] ne ""} { set BUILD_MODE [lindex $argv 0] }
if {$argc >= 2 && [lindex $argv 1] ne ""} { set TARGET_MHZ [lindex $argv 1] }

set SCRIPT_DIR [file dirname [file normalize [info script]]]
set FPGA_DIR   [file normalize [file join $SCRIPT_DIR ..]]
set REPO_DIR   [file normalize [file join $FPGA_DIR ..]]
set ASIC_DIR   [file join $REPO_DIR 01_snax_llm_fp4_subsystem]
set PROJ_DIR   [file join $FPGA_DIR vivado_proj]
set RPT_DIR    [file join $FPGA_DIR reports]
set OUT_DIR    [file join $FPGA_DIR out]

file mkdir $RPT_DIR
file mkdir $OUT_DIR

# kv260_som is built into Vivado 2025.1 XilinxBoardStore; fallback to board.repoPaths only if empty
create_project -force log8llm_kv260 $PROJ_DIR -part xck26-sfvc784-2lv-c
set kv_boards [get_board_parts *kv260_som* -latest_file_version]
if {[llength $kv_boards] == 0} {
    set viv_root [file normalize [file join $::env(XILINX_VIVADO)]]
    set board_repo [file join $viv_root data xhub boards XilinxBoardStore boards Xilinx]
    if {[file exists $board_repo]} {
        set_param board.repoPaths [list $board_repo]
        set kv_boards [get_board_parts *kv260_som* -latest_file_version]
    }
}
if {[llength $kv_boards] > 0} {
    set_property board_part [lindex $kv_boards 0] [current_project]
    puts "INFO: Using board_part = [get_property board_part [current_project]]"
} else {
    puts "ERROR: kv260_som board_part not found!"
    exit 1
}

# Add RTL sources (include pe_defines.svh explicitly for Vivado BD module reference)
set rtl_files [list \
    [file join $ASIC_DIR pe_defines.svh] \
    [file join $ASIC_DIR fp4_mult_lut.sv] \
    [file join $ASIC_DIR compressor_4to2.sv] \
    [file join $ASIC_DIR dot_product_16.sv] \
    [file join $ASIC_DIR vsq_rescaler_32b.sv] \
    [file join $ASIC_DIR log8_fp4_arith_units.sv] \
    [file join $ASIC_DIR softmax_requantizer.sv] \
    [file join $ASIC_DIR l_accumulator.sv] \
    [file join $ASIC_DIR slq_encoder.sv] \
    [file join $ASIC_DIR log8_fp4_mac_array.sv] \
    [file join $ASIC_DIR latch_array_grp.sv] \
    [file join $ASIC_DIR log8llm_acc_buffer.sv] \
    [file join $ASIC_DIR o32_preload_rescaler.sv] \
    [file join $ASIC_DIR log8llm_normalizer.sv] \
    [file join $ASIC_DIR snax_sfu_fp20_units.sv] \
    [file join $ASIC_DIR snax_llm_sfu_opt_pipe.sv] \
    [file join $ASIC_DIR log8llm_core.sv] \
    [file join $ASIC_DIR skid_buffer.sv] \
    [file join $ASIC_DIR log8llm_stream_act.sv] \
    [file join $ASIC_DIR log8llm_stream_wt_16ch.sv] \
    [file join $ASIC_DIR log8llm_stream_write_out.sv] \
    [file join $ASIC_DIR snax_stream_read_256b.sv] \
    [file join $ASIC_DIR snax_transpose_buffer.sv] \
    [file join $ASIC_DIR snax_transpose_ctrl.sv] \
    [file join $ASIC_DIR log8llm_dma.sv] \
    [file join $ASIC_DIR log8llm_tile_fsm.sv] \
    [file join $ASIC_DIR fixed_priority_arb_n.sv] \
    [file join $ASIC_DIR tcdm_interconnect_llm.sv] \
    [file join $ASIC_DIR multi_bank_tcdm_72b.sv] \
    [file join $ASIC_DIR log8llm_top.sv] \
    [file join $FPGA_DIR rtl log8llm_kv260_axi_wrap.sv] \
    [file join $FPGA_DIR rtl log8llm_kv260_bd_wrap.v] \
]

add_files -norecurse $rtl_files
set_property include_dirs [list $ASIC_DIR] [get_filesets sources_1]
set_property verilog_define [list "FPGA=1"] [get_filesets sources_1]
set_property top log8llm_kv260_bd_wrap [get_filesets sources_1]
update_compile_order -fileset sources_1

# -----------------------------------------------------------------------------
# Create Block Design: Zynq UltraScale+ PS + SmartConnects + log8llm_kv260_bd_wrap
# -----------------------------------------------------------------------------
create_bd_design "kv260_log8llm_bd"

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]

set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__SRCSEL {IOPLL} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $TARGET_MHZ \
    CONFIG.PSU__FPGA_PL1_ENABLE {0} \
    CONFIG.PSU__USE__M_AXI_GP0 {0} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {1} \
    CONFIG.PSU__MAXIGP2__DATA_WIDTH {32} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
] [get_bd_cells zynq_ultra_ps_e_0]

create_bd_cell -type module -reference log8llm_kv260_bd_wrap log8llm_0
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* rst_ps8_0
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* smc_csr
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* smc_dram

set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_csr]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] [get_bd_cells smc_dram]

# Clocks & Resets
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
    [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_lpd_aclk] \
    [get_bd_pins zynq_ultra_ps_e_0/saxihp0_fpd_aclk] \
    [get_bd_pins rst_ps8_0/slowest_sync_clk] \
    [get_bd_pins smc_csr/aclk] \
    [get_bd_pins smc_dram/aclk] \
    [get_bd_pins log8llm_0/aclk]

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_ps8_0/ext_reset_in]

connect_bd_net [get_bd_pins rst_ps8_0/peripheral_aresetn] \
    [get_bd_pins smc_csr/aresetn] \
    [get_bd_pins smc_dram/aresetn] \
    [get_bd_pins log8llm_0/aresetn]

# Interrupt
connect_bd_net [get_bd_pins log8llm_0/irq_done] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

# AXI Connections
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_LPD] [get_bd_intf_pins smc_csr/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_csr/M00_AXI] [get_bd_intf_pins log8llm_0/s_axi_csr]

connect_bd_intf_net [get_bd_intf_pins log8llm_0/m_axi_dram] [get_bd_intf_pins smc_dram/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins smc_dram/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP0_FPD]

assign_bd_address
validate_bd_design
save_bd_design

# Print assigned address map
puts "=== BD Address Map ==="
foreach seg [get_bd_addr_segs] {
    puts "  $seg : offset=[get_property offset $seg] range=[get_property range $seg]"
}

# Generate HDL wrapper & set as top
set bd_file [get_files kv260_log8llm_bd.bd]
generate_target all $bd_file
set wrapper_file [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_file
set_property top kv260_log8llm_bd_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1

if {$BUILD_MODE eq "validate_only"} {
    synth_design -rtl -top log8llm_kv260_bd_wrap -part xck26-sfvc784-2lv-c
    close_design
    puts "INFO: validate_only + RTL elaboration succeeded cleanly at ${TARGET_MHZ} MHz."
    exit 0
}

# -----------------------------------------------------------------------------
# Run Synthesis
# -----------------------------------------------------------------------------
set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY rebuilt [get_runs synth_1]
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property STATUS [get_runs synth_1]] ne "synth_design Complete!"} {
    puts "ERROR: Synthesis failed! Status = [get_property STATUS [get_runs synth_1]]"
    exit 1
}

open_run synth_1
report_utilization -file [file join $RPT_DIR post_synth_util_${TARGET_MHZ}mhz.rpt]
report_utilization -hierarchical -hierarchical_depth 3 -file [file join $RPT_DIR post_synth_util_hier_${TARGET_MHZ}mhz.rpt]
close_design

if {$BUILD_MODE eq "synth_only"} {
    puts "INFO: synth_only succeeded cleanly at ${TARGET_MHZ} MHz."
    exit 0
}

# -----------------------------------------------------------------------------
# Run Implementation + Bitstream Generation
# -----------------------------------------------------------------------------
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
set impl_status [get_property STATUS [get_runs impl_1]]
puts "INFO: impl_1 status = $impl_status"
if {![string match "*write_bitstream Complete*" $impl_status]} {
    puts "ERROR: Implementation / write_bitstream failed! Status = $impl_status"
    exit 1
}

open_run impl_1
report_utilization -file [file join $RPT_DIR post_impl_util_${TARGET_MHZ}mhz.rpt]
report_utilization -hierarchical -hierarchical_depth 3 -file [file join $RPT_DIR post_impl_util_hier_${TARGET_MHZ}mhz.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 10 -file [file join $RPT_DIR post_impl_timing_${TARGET_MHZ}mhz.rpt]
report_power -file [file join $RPT_DIR post_impl_power_${TARGET_MHZ}mhz.rpt]

set wns [get_property STATS.WNS [get_runs impl_1]]
set tns [get_property STATS.TNS [get_runs impl_1]]
set whs [get_property STATS.WHS [get_runs impl_1]]
puts "INFO: TIMING @ ${TARGET_MHZ} MHz -> WNS=$wns ns, TNS=$tns ns, WHS=$whs ns"

# Export .bit and .hwh for PYNQ / KV260 deployment
set bit_src [glob -nocomplain [file join $PROJ_DIR log8llm_kv260.runs impl_1 *.bit]]
set hwh_src [glob -nocomplain [file join $PROJ_DIR log8llm_kv260.gen sources_1 bd kv260_log8llm_bd hw_handoff *.hwh]]
if {[llength $bit_src] > 0} {
    file copy -force [lindex $bit_src 0] [file join $OUT_DIR log8llm_kv260.bit]
    puts "INFO: Exported [file join $OUT_DIR log8llm_kv260.bit]"
} else {
    puts "ERROR: Bitstream file not found!"
    exit 1
}
if {[llength $hwh_src] > 0} {
    file copy -force [lindex $hwh_src 0] [file join $OUT_DIR log8llm_kv260.hwh]
    puts "INFO: Exported [file join $OUT_DIR log8llm_kv260.hwh]"
} else {
    puts "WARNING: .hwh hardware handoff file not found in expected gen path."
}
close_design
puts "INFO: Vivado KV260 build complete."
exit 0
