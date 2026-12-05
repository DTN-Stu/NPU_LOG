`timescale 1ns/1ps

// =============================================================================
// Module: NVFP4_MUL (Unified with common dot_product_16 tree)
// =============================================================================
module NVFP4_MUL #(
    parameter int group_size              = 32,
    parameter int sub_group_size          = 16,
    parameter int scale_bits              = 8,
    parameter int elem_bits               = 4,
    parameter int PRODUCT_WIDTH           = 9,
    parameter int SCALE_EXP_BITS          = 4,
    parameter int SCALE_MANT_BITS         = 3,
    parameter int NUM_SUB                 = group_size / sub_group_size,
    parameter int LOG2_SUB_SIZE           = $clog2(sub_group_size),
    parameter int dot_out_bits            = PRODUCT_WIDTH + LOG2_SUB_SIZE,
    parameter int scale_exp_sum_bits      = SCALE_EXP_BITS + 1,
    parameter int scale_mant_product_bits = 2 * (SCALE_MANT_BITS + 1)
) (
    input  logic clk,
    input  logic rst_n,

    input  logic [NUM_SUB-1:0][scale_bits-1:0] nvfp4_a_scale,
    input  logic [group_size-1:0][elem_bits-1:0] nvfp4_a_elem,
    input  logic [NUM_SUB-1:0][scale_bits-1:0] nvfp4_b_scale,
    input  logic [group_size-1:0][elem_bits-1:0] nvfp4_b_elem,

    output logic [NUM_SUB-1:0][scale_exp_sum_bits-1:0]      out_scale_exp_sum,
    output logic signed [NUM_SUB-1:0][dot_out_bits-1:0]     out_sum,
    output logic [NUM_SUB-1:0][scale_mant_product_bits-1:0] out_scale_mant_product
);

    logic [NUM_SUB-1:0][SCALE_EXP_BITS-1:0]  scale_a_exp, scale_b_exp;
    logic [NUM_SUB-1:0][SCALE_MANT_BITS-1:0] scale_a_mant, scale_b_mant;
    logic [NUM_SUB-1:0][SCALE_MANT_BITS:0]   scale_a_full_mant, scale_b_full_mant;

    logic [NUM_SUB-1:0][scale_exp_sum_bits-1:0]      scale_exp_sum_pre;
    logic [NUM_SUB-1:0][scale_mant_product_bits-1:0] scale_mant_product_pre;
    logic signed [NUM_SUB-1:0][dot_out_bits-1:0]     out_sum_pre;

    always_comb begin
        for (int g = 0; g < NUM_SUB; g++) begin
            scale_a_exp[g]  = nvfp4_a_scale[g][6:3];
            scale_a_mant[g] = nvfp4_a_scale[g][2:0];
            scale_b_exp[g]  = nvfp4_b_scale[g][6:3];
            scale_b_mant[g] = nvfp4_b_scale[g][2:0];

            scale_a_full_mant[g] = {(scale_a_exp[g] != '0), scale_a_mant[g]};
            scale_b_full_mant[g] = {(scale_b_exp[g] != '0), scale_b_mant[g]};

            scale_mant_product_pre[g] = scale_a_full_mant[g] * scale_b_full_mant[g];
            scale_exp_sum_pre[g]      = scale_exp_sum_bits'(scale_a_exp[g])
                                      + scale_exp_sum_bits'(scale_b_exp[g]);
        end
    end

    genvar g, e;
    generate
        for (g = 0; g < NUM_SUB; g++) begin : sub
            logic [63:0]        a_vec_g, b_vec_g;
            logic signed [15:0] dot16_g;

            for (e = 0; e < 16; e++) begin : pack_elem
                assign a_vec_g[e*4 +: 4] = nvfp4_a_elem[g*sub_group_size + e];
                assign b_vec_g[e*4 +: 4] = nvfp4_b_elem[g*sub_group_size + e];
            end

            dot_product_16 u_dot_product_16 (
                .act_vec (a_vec_g),
                .wt_vec  (b_vec_g),
                .dot_out (dot16_g)
            );

            assign out_sum_pre[g] = dot16_g[dot_out_bits-1:0];
        end
    endgenerate

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_scale_exp_sum      <= '0;
            out_sum                <= '0;
            out_scale_mant_product <= '0;
        end else begin
            out_scale_exp_sum      <= scale_exp_sum_pre;
            out_sum                <= out_sum_pre;
            out_scale_mant_product <= scale_mant_product_pre;
        end
    end

endmodule
