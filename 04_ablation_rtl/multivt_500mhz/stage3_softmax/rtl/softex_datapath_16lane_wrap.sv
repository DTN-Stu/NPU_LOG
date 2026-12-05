`timescale 1ns/1ps

// =============================================================================
// Module: softex_datapath_16lane_wrap.sv
// Description: Isolated 16-lane BF16 SoftEx compute datapath wrapper
//   - Strips PULP HCI / TCDM streamer & peripheral bus wrappers
//   - Instantiates genuine pulp-platform/softex `softex_datapath` configured
//     for VECT_WIDTH=16 (16-lane BF16 in, FP32 online accumulator)
// =============================================================================
module softex_datapath_16lane_wrap
import hwpe_stream_package::*;
import softex_pkg::*;
(
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        clear_i,
    input  softex_pkg::datapath_ctrl_t  ctrl_i,
    output softex_pkg::datapath_flags_t flags_o,

    input  logic                        in_valid_i,
    output logic                        in_ready_o,
    input  logic [255:0]                in_data_i,
    input  logic [31:0]                 in_strb_i,

    output logic                        out_valid_o,
    input  logic                        out_ready_i,
    output logic [255:0]                out_data_o,
    output logic [31:0]                 out_strb_o
);

    hwpe_stream_intf_stream #(.DATA_WIDTH(256)) stream_i (.clk(clk));
    hwpe_stream_intf_stream #(.DATA_WIDTH(256)) stream_o (.clk(clk));

    assign stream_i.valid = in_valid_i;
    assign in_ready_o     = stream_i.ready;
    assign stream_i.data  = in_data_i;
    assign stream_i.strb  = in_strb_i;

    assign out_valid_o    = stream_o.valid;
    assign stream_o.ready = out_ready_i;
    assign out_data_o     = stream_o.data;
    assign out_strb_o     = stream_o.strb;

    softex_datapath #(
        .DATA_WIDTH   (256),
        .IN_FPFORMAT  (fpnew_pkg::FP16ALT),
        .ACC_FPFORMAT (fpnew_pkg::FP32),
        .VECT_WIDTH   (16)
    ) u_softex_datapath (
        .clk_i    (clk),
        .rst_ni   (rst_n),
        .clear_i  (clear_i),
        .ctrl_i   (ctrl_i),
        .flags_o  (flags_o),
        .stream_i (stream_i),
        .stream_o (stream_o)
    );

endmodule
