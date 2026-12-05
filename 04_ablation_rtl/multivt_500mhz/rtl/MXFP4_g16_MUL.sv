`timescale 1ns/1ps

// =============================================================================
// Module: MXFP4_g16_MUL (Unified with common dot_product_16 tree)
// =============================================================================
module MXFP4_g16_MUL #(
    parameter int group_size      = 32,
    parameter int sub_group_size  = 16,
    parameter int shared_exp_bits = 8,
    parameter int elem_bits       = 4,
    parameter int PRODUCT_WIDTH   = 9,
    parameter int FIXED_SCALE     = 2,
    parameter int NUM_SUB         = group_size / sub_group_size,
    parameter int LOG2_SUB_SIZE   = $clog2(sub_group_size),
    parameter int dot_out_bits    = PRODUCT_WIDTH + LOG2_SUB_SIZE
) (
    input  logic clk,
    input  logic rst_n,

    input  logic [NUM_SUB-1:0][shared_exp_bits-1:0]     mxfp4_a_exp,
    input  logic [group_size-1:0][elem_bits-1:0]        mxfp4_a_elem,
    input  logic [NUM_SUB-1:0][shared_exp_bits-1:0]     mxfp4_b_exp,
    input  logic [group_size-1:0][elem_bits-1:0]        mxfp4_b_elem,

    output logic [NUM_SUB-1:0][shared_exp_bits:0]       out_exp,
    output logic signed [NUM_SUB-1:0][dot_out_bits-1:0] out_sum
);

    logic [NUM_SUB-1:0][shared_exp_bits:0]       combined_exp_pre;
    logic signed [NUM_SUB-1:0][dot_out_bits-1:0] out_sum_pre;

    genvar g, e;
    generate
        for (g = 0; g < NUM_SUB; g++) begin : sub
            logic [63:0]        a_vec_g, b_vec_g;
            logic signed [15:0] dot16_g;

            for (e = 0; e < 16; e++) begin : pack_elem
                assign a_vec_g[e*4 +: 4] = mxfp4_a_elem[g*sub_group_size + e];
                assign b_vec_g[e*4 +: 4] = mxfp4_b_elem[g*sub_group_size + e];
            end

            dot_product_16 u_dot_product_16 (
                .act_vec (a_vec_g),
                .wt_vec  (b_vec_g),
                .dot_out (dot16_g)
            );

            assign out_sum_pre[g]      = dot16_g[dot_out_bits-1:0];
            assign combined_exp_pre[g] = (shared_exp_bits + 1)'(mxfp4_a_exp[g])
                                       + (shared_exp_bits + 1)'(mxfp4_b_exp[g])
                                       - (shared_exp_bits + 1)'(FIXED_SCALE);
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_exp <= '0;
            out_sum <= '0;
        end else begin
            out_exp <= combined_exp_pre;
            out_sum <= out_sum_pre;
        end
    end

endmodule
