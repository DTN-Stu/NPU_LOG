# =============================================================================
# constraints_500mhz.sdc - Unified ASAP7 7nm SDC constraints (500 MHz)
# ASAP7 time_unit = 1 ps -> 500 MHz = 2000.0 ps
# =============================================================================
set PERIOD_PS 2000.0

create_clock -name clk -period $PERIOD_PS [get_ports clk]
set_clock_uncertainty 50.0 [get_clocks clk]

# Latch time-borrowing bound (applies only to latch paths, e.g., DHLx2 in cfg5; ICGx4 uses built-in .lib clock-gating checks)
set_max_time_borrow 500.0 [all_clocks]

set in_ports [remove_from_collection [all_inputs] [get_ports clk]]
set_input_transition 50.0 $in_ports
set_driving_cell -lib_cell BUFx4_ASAP7_75t_R -pin Y $in_ports

set_input_delay  -clock clk -max 400.0 $in_ports
set_input_delay  -clock clk -min 0.0   $in_ports
set_output_delay -clock clk -max 400.0 [all_outputs]
set_output_delay -clock clk -min 0.0   [all_outputs]
set_load -pin_load 5.0 [all_outputs]
set_max_transition 100.0 [current_design]
set_max_fanout 48 [current_design]

set_false_path -from [get_ports reset_n]
