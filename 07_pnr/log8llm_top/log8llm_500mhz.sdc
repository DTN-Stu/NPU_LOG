# =============================================================================
# PnR SDC for log8llm_top (ASAP7 7.5T, 1ps / 1fF)
# Target: 500 MHz (2000.0 ps) — +333.3 ps wire-delay margin over 600 MHz synth
# =============================================================================
if {![info exists synopsys_program_name]} {
    set sdc_version 1.7
    set_units -time 1.0ps -capacitance 1.0fF
}
current_design log8llm_top

set CLK_PERIOD      2000.0
set CLK_HALF        [expr {$CLK_PERIOD * 0.5}]

set SETUP_UNCERT    [expr {max(50.0, $CLK_PERIOD * 0.05)}]
set HOLD_UNCERT     20.0
set CLK_TRANS       25.0

set MAX_TRAN        [expr {min(100.0, max(60.0, $CLK_PERIOD * 0.07))}]
set MAX_FANOUT      48

create_clock -name clk -period $CLK_PERIOD -waveform [list 0.0 $CLK_HALF] [get_ports clk]
set_clock_uncertainty -setup $SETUP_UNCERT [get_clocks clk]
set_clock_uncertainty -hold  $HOLD_UNCERT  [get_clocks clk]
set_clock_transition  $CLK_TRANS           [get_clocks clk]

# Do NOT set_dont_touch_network on clk or rst_n in Innovus PnR SDC:
#   - Innovus treats create_clock as ideal during pre-CTS automatically, and MUST be
#     allowed to build a real balanced clock buffer tree on clk during ccopt_design!
#   - Keeping rst_n free of dont_touch_network prevents poisoning skid_buffer write-enables.

set clk_rst_ports [get_ports {clk rst_n}]
set all_data_in   [remove_from_collection [all_inputs] $clk_rst_ports]

set in_csr [get_ports { \
    csr_req_valid_i csr_req_write_i csr_req_addr_i* csr_req_wdata_i* \
}]
set out_csr [get_ports { \
    csr_req_ready_o csr_rsp_valid_o csr_rsp_rdata_o* \
}]

set in_cpu_tcdm [get_ports { \
    cpu_tcdm_req_valid_i cpu_tcdm_req_addr_i* cpu_tcdm_req_write_i cpu_tcdm_req_wdata_i* cpu_tcdm_req_strb_i* \
}]
set out_cpu_tcdm [get_ports { \
    cpu_tcdm_req_ready_o cpu_tcdm_rsp_valid_o cpu_tcdm_rsp_rdata_o* \
}]

set in_dram [get_ports { \
    dram_req_ready_i dram_rsp_valid_i dram_rsp_rdata_i* \
}]
set out_dram [get_ports { \
    dram_req_valid_o dram_req_addr_o* dram_req_write_o dram_req_wdata_o* dram_req_strb_o* \
}]

set in_fsm [get_ports { \
    fsm_drain_req_i fsm_drain_slot_i* fsm_drain_clear_i fsm_acc_slot_i* fsm_lane_mask_i* \
}]
set out_fsm [get_ports { \
    fsm_drain_ready_o irq_done_o \
}]

set D_TCDM_IN   [expr {$CLK_PERIOD * 0.15}]
set D_TCDM_OUT  [expr {$CLK_PERIOD * 0.15}]
set D_CTRL_IN   [expr {$CLK_PERIOD * 0.20}]
set D_CTRL_OUT  [expr {$CLK_PERIOD * 0.20}]
set D_STAT_OUT  [expr {$CLK_PERIOD * 0.15}]

set_input_delay  -clock clk -max $D_CTRL_IN   $in_csr
set_input_delay  -clock clk -min 15.0         $in_csr
set_output_delay -clock clk -max $D_CTRL_OUT  $out_csr
set_output_delay -clock clk -min -10.0        $out_csr

set_input_delay  -clock clk -max $D_TCDM_IN   $in_cpu_tcdm
set_input_delay  -clock clk -min 15.0         $in_cpu_tcdm
set_output_delay -clock clk -max $D_TCDM_OUT  $out_cpu_tcdm
set_output_delay -clock clk -min -10.0        $out_cpu_tcdm

set_input_delay  -clock clk -max $D_TCDM_IN   $in_dram
set_input_delay  -clock clk -min 15.0         $in_dram
set_output_delay -clock clk -max $D_TCDM_OUT  $out_dram
set_output_delay -clock clk -min -10.0        $out_dram

set_input_delay  -clock clk -max $D_CTRL_IN   $in_fsm
set_input_delay  -clock clk -min 15.0         $in_fsm
set_output_delay -clock clk -max $D_STAT_OUT  $out_fsm
set_output_delay -clock clk -min -10.0        $out_fsm

set_driving_cell -lib_cell BUFx4_ASAP7_75t_R -pin Y $all_data_in
set_load -pin_load 5.0 [all_outputs]

set_max_transition  $MAX_TRAN   [current_design]
set_max_fanout      $MAX_FANOUT [current_design]

set_clock_gating_check -setup 25.0 -hold 10.0 [get_clocks clk]
set_max_time_borrow [expr {$CLK_PERIOD * 0.25}] [all_clocks]

set_false_path -from [get_ports rst_n]

# Safe 2-cycle multicycle only on static CSR config registers
set csr_all_q [get_cells -quiet -hierarchical csr_*_q_reg*]
set csr_pulses [add_to_collection \
    [get_cells -quiet -hierarchical csr_*start_q*] \
    [add_to_collection \
        [get_cells -quiet -hierarchical csr_*clear_q*] \
        [get_cells -quiet -hierarchical csr_rsp_*]]]
set csr_cfg_regs [remove_from_collection $csr_all_q $csr_pulses]

if {[sizeof_collection $csr_cfg_regs] > 0} {
    set_multicycle_path -setup 2 -from $csr_cfg_regs
    set_multicycle_path -hold  1 -from $csr_cfg_regs
}
puts "INFO: log8llm_500mhz SDC loaded (CLK_PERIOD=$CLK_PERIOD ps), CSR_CFG_REGS_COUNT=[sizeof_collection $csr_cfg_regs]"
