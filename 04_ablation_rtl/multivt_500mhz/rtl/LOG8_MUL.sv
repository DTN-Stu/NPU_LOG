`timescale 1ns/1ps

// =============================================================================
// Module: LOG8_MUL (Unified with common dot_product_16 tree + 3-term CSD)
// =============================================================================
module LOG8_MUL #(
    parameter int group_size    = 16,
    parameter int PRODUCT_WIDTH = 9,
    parameter int LOG2_SUB_SIZE = $clog2(group_size),
    parameter int dot_out_bits  = PRODUCT_WIDTH + LOG2_SUB_SIZE
) (
    input  logic                       clk,
    input  logic                       rst_n,

    input  logic signed [7:0]          log8_a_scale,
    input  logic [group_size-1:0][3:0] log8_a_elem,
    input  logic signed [7:0]          log8_b_scale,
    input  logic [group_size-1:0][3:0] log8_b_elem,

    output logic signed [5:0]          out_q,
    output logic signed [18:0]         out_scaled_prod
);

    logic [63:0]        a_vec, b_vec;
    logic signed [15:0] dot16;

    genvar e;
    generate
        for (e = 0; e < 16; e++) begin : pack_elem
            assign a_vec[e*4 +: 4] = log8_a_elem[e];
            assign b_vec[e*4 +: 4] = log8_b_elem[e];
        end
    endgenerate

    dot_product_16 u_dot_product_16 (
        .act_vec (a_vec),
        .wt_vec  (b_vec),
        .dot_out (dot16)
    );

    logic signed [5:0]  q_pre;
    logic        [2:0]  r_pre;
    logic signed [18:0] scaled_prod_pre;

    scale_adder u_scale_adder (
        .scale_a (log8_a_scale),
        .scale_w (log8_b_scale),
        .q       (q_pre),
        .r       (r_pre)
    );

    logscale_frac_scaler u_logscale_frac_scaler (
        .prod_in     (dot16[dot_out_bits-1:0]),
        .r           (r_pre),
        .scaled_prod (scaled_prod_pre)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_q           <= 6'sd0;
            out_scaled_prod <= 19'sd0;
        end else begin
            out_q           <= q_pre;
            out_scaled_prod <= scaled_prod_pre;
        end
    end

endmodule
