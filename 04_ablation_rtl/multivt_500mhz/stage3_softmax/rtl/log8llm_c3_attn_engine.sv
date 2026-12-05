`timescale 1ns/1ps

// =============================================================================
// Module: log8llm_c3_attn_engine.sv
// Description: Clean 16-lane wrapper of Log8LLM [C3] Exp-Free Attention Engine:
//   - softmax_requantizer (16-lane QK max tree + E2M1 P_tile + resc_{q,r})
//   - l_accumulator       (16-query denominator + shared LZC + 32-entry 1/l LUT)
//   - o32_preload_rescaler(8-lane Shift-CSD O-Rescaler + 2x256b->512b packer)
// =============================================================================
module log8llm_c3_attn_engine #(
    parameter int BLOCK_SIZE  = 16,
    parameter int SCORE_FRAC  = 16,
    parameter int NUM_QUERIES = 16,
    parameter int MAX_BK_SUB  = 8,
    localparam int QW         = $clog2(NUM_QUERIES),
    localparam int SUB_AW     = $clog2(MAX_BK_SUB)
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // Score block input (from QK matmul drain)
    input  logic                                in_valid,
    input  logic signed [BLOCK_SIZE-1:0][31:0]  score_in,
    input  logic [BLOCK_SIZE-1:0]               key_mask,
    input  logic                                row_start,
    input  logic                                clear,
    input  logic                                tile_clear,
    input  logic [QW-1:0]                       query_idx,

    // Denominator drain query & 1/l output
    input  logic [QW-1:0]                       drain_query_idx,
    input  logic                                drain_req,
    output logic [15:0]                         inv_l_mant,
    output logic [4:0]                          inv_l_exp,

    // P*V patch & O32 preload interface
    input  logic [QW-1:0]                       pv_query_i,
    input  logic [SUB_AW-1:0]                   pv_k_idx_i,
    output logic signed [10:0]                  pv_p_dm_o,
    input  logic                                preload_en_i,
    input  logic [255:0]                        rd_data_i,
    input  logic                                rd_valid_i,
    output logic                                rd_ready_o,
    output logic                                preload_valid_o,
    output logic [QW-1:0]                       preload_addr_o,
    output logic [511:0]                        preload_wdata_o,

    // P_tile output (72b = {p_blk[7:0], 16x E2M1[63:0]})
    output logic                                p_tile_valid_o,
    output logic [71:0]                         p_tile_data_o,
    output logic                                p_tile_empty_o
);

    logic                        sm_out_valid;
    logic [4*BLOCK_SIZE-1:0]     sm_code_out;
    logic signed [7:0]           sm_p_blk_out;
    logic signed [31:0]          sm_l_contrib;
    logic                        sm_block_empty;
    logic                        sm_row_start_l1;
    logic                        sm_resc_valid_l1;
    logic signed [7:0]           sm_resc_q_l1;
    logic [2:0]                  sm_resc_r_l1;

    softmax_requantizer #(
        .BLOCK_SIZE  (BLOCK_SIZE),
        .SCORE_FRAC  (SCORE_FRAC),
        .NUM_QUERIES (NUM_QUERIES)
    ) u_exp_free_softmax (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (in_valid),
        .score_in      (score_in),
        .key_mask      (key_mask),
        .row_start     (row_start),
        .clear         (clear),
        .query_idx     (query_idx),
        .out_valid     (sm_out_valid),
        .code_out      (sm_code_out),
        .p_blk_out     (sm_p_blk_out),
        .csum_out      (),
        .l_contrib_out (sm_l_contrib),
        .block_empty   (sm_block_empty),
        .m_valid       (),
        .m_out         (),
        .row_start_out (sm_row_start_l1),
        .resc_valid    (sm_resc_valid_l1),
        .resc_q        (sm_resc_q_l1),
        .resc_r        (sm_resc_r_l1)
    );

    assign p_tile_valid_o = sm_out_valid;
    assign p_tile_data_o  = {sm_p_blk_out, sm_code_out};
    assign p_tile_empty_o = sm_block_empty;

    // Align lat-1 -> lat-2 for l_accumulator (matching log8llm_core.sv)
    logic               sm_blk_vld_l1_q;
    logic [QW-1:0]      sm_q_l1_q, sm_q_l2_q;
    logic               sm_row_start_l2_q;
    logic               sm_resc_valid_l2_q;
    logic signed [7:0]  sm_resc_q_l2_q;
    logic [2:0]         sm_resc_r_l2_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_blk_vld_l1_q    <= 1'b0;
            sm_q_l1_q          <= '0;
            sm_q_l2_q          <= '0;
            sm_row_start_l2_q  <= 1'b0;
            sm_resc_valid_l2_q <= 1'b0;
            sm_resc_q_l2_q     <= 8'sd0;
            sm_resc_r_l2_q     <= 3'd0;
        end else begin
            sm_blk_vld_l1_q    <= in_valid;
            sm_q_l1_q          <= query_idx;
            sm_q_l2_q          <= sm_q_l1_q;
            sm_row_start_l2_q  <= sm_row_start_l1;
            sm_resc_valid_l2_q <= sm_resc_valid_l1;
            sm_resc_q_l2_q     <= sm_resc_q_l1;
            sm_resc_r_l2_q     <= sm_resc_r_l1;
        end
    end

    o32_preload_rescaler #(
        .ACC_DEPTH_P (NUM_QUERIES),
        .MAX_BK_SUB  (MAX_BK_SUB)
    ) u_o32_preload (
        .clk             (clk),
        .rst_n           (rst_n),
        .tile_clear_i    (tile_clear || clear),
        .qk_sub_valid_i  (sm_blk_vld_l1_q),
        .qk_sub_query_i  (sm_q_l1_q),
        .resc_valid_i    (sm_resc_valid_l1),
        .resc_query_i    (sm_q_l1_q),
        .resc_q_i        (sm_resc_q_l1),
        .resc_r_i        (sm_resc_r_l1),
        .pv_query_i      (pv_query_i),
        .pv_k_idx_i      (pv_k_idx_i),
        .pv_p_dm_o       (pv_p_dm_o),
        .preload_en_i    (preload_en_i),
        .rd_data_i       (rd_data_i),
        .rd_valid_i      (rd_valid_i),
        .rd_ready_o      (rd_ready_o),
        .preload_valid_o (preload_valid_o),
        .preload_addr_o  (preload_addr_o),
        .preload_wdata_o (preload_wdata_o)
    );

    l_accumulator #(
        .SCORE_FRAC  (SCORE_FRAC),
        .NUM_QUERIES (NUM_QUERIES)
    ) u_l_accum (
        .clk             (clk),
        .rst_n           (rst_n),
        .query_idx       (sm_q_l2_q),
        .drain_query_idx (drain_query_idx),
        .drain_req       (drain_req),
        .row_start       (sm_row_start_l2_q),
        .clear           (clear),
        .l_valid         (sm_out_valid),
        .resc_valid      (sm_resc_valid_l2_q),
        .resc_q          (sm_resc_q_l2_q),
        .resc_r          (sm_resc_r_l2_q),
        .l_contrib_in    (sm_l_contrib),
        .l_total_out     (),
        .l_ready         (),
        .inv_l_mant      (inv_l_mant),
        .inv_l_exp       (inv_l_exp)
    );

endmodule
