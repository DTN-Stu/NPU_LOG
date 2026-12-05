// =============================================================================
// Module: o32_preload_rescaler.sv
// Description: On-the-Fly FlashAttention O_32b Pre-load & 8-Lane CSD Rescaler
//   Replaces 16-lane `attn_o_rescaler_bank.sv` (2x smaller, 0 multipliers):
//     1. Accumulates per-query Log8 rescale exponent {resc_q[7:0], resc_r[2:0]}
//        across all score blocks of a KV tile during QK (11-bit integer add).
//     2. During O_32b Pre-load (kv_blk > 0), streams 256b/cycle (8 x 32b Q16.16)
//        from `snax_stream_read_256b`, applies 2^(-dm/8) on-the-fly via 8x
//        `vsq_rescaler_32b` (operand-isolated), and packs 2x256b -> 512b into
//        `log8llm_acc_buffer` (16 slots = 32 cycles).
// =============================================================================
`timescale 1ns/1ps

module o32_preload_rescaler #(
    parameter int unsigned ACC_DEPTH_P = 16,
    parameter int unsigned MAX_BK_SUB  = 8,   // Supports B_K = 16, 32, 64, 128
    localparam int unsigned SLOT_AW    = $clog2(ACC_DEPTH_P),
    localparam int unsigned SUB_AW     = $clog2(MAX_BK_SUB)
)(
    input  logic                       clk,
    input  logic                       rst_n,

    // Tile Control & Rescale Sideband from `softmax_requantizer` (during QK)
    input  logic                       tile_clear_i,
    input  logic                       qk_sub_valid_i,
    input  logic [SLOT_AW-1:0]         qk_sub_query_i,
    input  logic                       resc_valid_i,
    input  logic [SLOT_AW-1:0]         resc_query_i,
    input  logic signed [7:0]          resc_q_i,
    input  logic [2:0]                 resc_r_i,

    // On-the-Fly P_blk Scale Patch for Multi-Block B_K > 16 (during P*V)
    input  logic [SLOT_AW-1:0]         pv_query_i,
    input  logic [SUB_AW-1:0]          pv_k_idx_i,
    output logic signed [10:0]         pv_p_dm_o,

    // 256b Stream Input from `snax_stream_read_256b` (during Pre-load)
    input  logic                       preload_en_i,
    input  logic [255:0]               rd_data_i,
    input  logic                       rd_valid_i,
    output logic                       rd_ready_o,

    // 512b Pre-load Output to `log8llm_acc_buffer`
    output logic                       preload_valid_o,
    output logic [SLOT_AW-1:0]         preload_addr_o,
    output logic [511:0]               preload_wdata_o
);

    // 1. Per-Query Log8 Rescale Exponent Table + Per-Sub-Block Snapshot (for B_K up to 128)
    logic [ACC_DEPTH_P-1:0] tile_resc_en_q;
    logic signed [10:0]     tile_dm_q [0:ACC_DEPTH_P-1];
    logic [SUB_AW-1:0]      qk_sub_cnt_q [0:ACC_DEPTH_P-1];
    logic signed [10:0]     snap_dm_q [0:ACC_DEPTH_P-1][0:MAX_BK_SUB-1];

    wire signed [10:0] resc_dm_in = {resc_q_i, resc_r_i};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tile_resc_en_q <= '0;
            for (int q = 0; q < ACC_DEPTH_P; q++) begin
                tile_dm_q[q]    <= 11'sd0;
                qk_sub_cnt_q[q] <= '0;
                for (int b = 0; b < MAX_BK_SUB; b++) snap_dm_q[q][b] <= 11'sd0;
            end
        end else if (tile_clear_i) begin
            tile_resc_en_q <= '0;
            for (int q = 0; q < ACC_DEPTH_P; q++) begin
                tile_dm_q[q]    <= 11'sd0;
                qk_sub_cnt_q[q] <= '0;
                for (int b = 0; b < MAX_BK_SUB; b++) snap_dm_q[q][b] <= 11'sd0;
            end
        end else begin
            if (resc_valid_i) begin
                tile_resc_en_q[resc_query_i] <= 1'b1;
                tile_dm_q[resc_query_i]      <= tile_dm_q[resc_query_i] + resc_dm_in;
            end
            if (qk_sub_valid_i) begin
                logic signed [10:0] cur_dm_after;
                cur_dm_after = tile_dm_q[qk_sub_query_i] +
                               ((resc_valid_i && (resc_query_i == qk_sub_query_i)) ? resc_dm_in : 11'sd0);
                snap_dm_q[qk_sub_query_i][qk_sub_cnt_q[qk_sub_query_i]] <= cur_dm_after;
                qk_sub_cnt_q[qk_sub_query_i] <= qk_sub_cnt_q[qk_sub_query_i] + SUB_AW'(1);
            end
        end
    end

    // Patch delta for P_b during P*V: (m_prev - m_final) - (m_prev - m_b) = m_b - m_final <= 0
    assign pv_p_dm_o = tile_dm_q[pv_query_i] - snap_dm_q[pv_query_i][pv_k_idx_i];

    // 2. 8-Lane On-the-Fly Shift-CSD Rescaler (256b = 8 x 32b Q16.16)
    logic [255:0]       lo_half_q;
    logic               half_q;
    logic [SLOT_AW-1:0] slot_q;

    wire                slot_resc_en = tile_resc_en_q[slot_q];
    wire signed [7:0]   slot_resc_q  = tile_dm_q[slot_q][10:3];
    wire [2:0]          slot_resc_r  = tile_dm_q[slot_q][2:0];

    logic [255:0] rescaled_256b;

    generate
        for (genvar l = 0; l < 8; l++) begin : GEN_8LANE_RESC
            wire signed [31:0]  lane_raw   = signed'(rd_data_i[l*32 +: 32]);
            wire signed [31:0]  lane_gated = (preload_en_i && rd_valid_i && slot_resc_en)
                                             ? lane_raw : 32'sd0;
            logic signed [31:0] lane_scaled;

            vsq_rescaler_32b u_rescaler (
                .val_in     (lane_gated),
                .resc_q     (slot_resc_q),
                .resc_r     (slot_resc_r),
                .scaled_out (lane_scaled)
            );

            assign rescaled_256b[l*32 +: 32] = slot_resc_en ? lane_scaled : lane_raw;
        end
    endgenerate

    // 3. 2x256b -> 512b Packer to `log8llm_acc_buffer`
    wire beat_fire = preload_en_i && rd_valid_i;

    assign rd_ready_o      = preload_en_i;
    assign preload_valid_o = beat_fire && half_q;
    assign preload_addr_o  = slot_q;
    assign preload_wdata_o = { rescaled_256b, lo_half_q };

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            lo_half_q <= '0;
            half_q    <= 1'b0;
            slot_q    <= '0;
        end else if (!preload_en_i) begin
            half_q    <= 1'b0;
            slot_q    <= '0;
        end else if (beat_fire) begin
            if (!half_q) begin
                lo_half_q <= rescaled_256b;
                half_q    <= 1'b1;
            end else begin
                half_q    <= 1'b0;
                slot_q    <= slot_q + SLOT_AW'(1);
            end
        end
    end

endmodule
