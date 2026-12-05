// =============================================================================
// Module: log8llm_core.sv
// Description: Refactored Log8-FP4 Compute Core for Log8LLM (IEEE TCAS-I)
//   Clean, zero-P-FIFO, TCDM-Tiled FlashAttention + GEMM Core:
//     - log8_fp4_mac_array    : 16 Lanes (256 MACs/cyc @ 600 MHz, 3-Term CSD)
//     - log8llm_acc_buffer    : 1W2R D-Latch (1 KB, Split 16b+16b MSB Gating)
//     - o32_preload_rescaler  : 8-Lane Shift-CSD O-Rescaler + 2x256b->512b packer
//     - softmax_requantizer   : Exp-Free Softmax [C3] -> 72b P_tile, dl, dm
//     - l_accumulator         : Per-query Denom. Accum. (l) + shared 1/l LUT
//     - log8llm_normalizer    : Lazy FP16 Drain Normalizer + Raw O_32b Bypass
//   Includes 1x 8-bit comparator for lossless P*V e_P Underflow Block Skipping.
// =============================================================================
`timescale 1ns/1ps
`include "pe_defines.svh"

module log8llm_core #(
    parameter int NUM_LANES_P = NUM_LANES,
    parameter int ACC_DEPTH_P = ACCUMULATOR_DEPTH,
    parameter int PKT_W       = PACKET_WIDTH,
    parameter int FRAC_BITS   = 16,
    parameter bit ACC_USE_FF  = 1'b0,
    localparam int SLOT_AW    = $clog2(ACC_DEPTH_P)
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // -------------------------------------------------------------------------
    // 1. Mode & Control (from Tile FSM / CSR)
    //    core_mode_i: 2'd0 = GEMM, 2'd1 = Attn QK, 2'd2 = Attn PV (final),
    //                 2'd3 = Attn PV (intermediate kv_blk < last -> Raw O_32b)
    // -------------------------------------------------------------------------
    input  logic [1:0]                          core_mode_i,
    input  logic                                attn_clear_i,         // Clear m[0..15] & l[0..15] (new Q_blk)
    input  logic                                attn_tile_clear_i,    // Clear per-tile dm table (new kv_blk)
    input  logic                                attn_row_start_i,     // First KV block of row (kv_blk == 0)
    input  logic [NUM_LANES_P-1:0]              attn_key_mask_i,      // Causal / padding key mask
    input  logic                                cfg_ep_skip_en_i,     // Enable P*V e_P underflow skip
    input  logic signed [7:0]                   cfg_ep_skip_th_i,     // e_P skip threshold (e.g., -8'sd48)

    // -------------------------------------------------------------------------
    // 2. Operand Streams (from Act & 16-Ch Weight Streamers)
    // -------------------------------------------------------------------------
    input  logic [PKT_W-1:0]                    act_data_i,
    input  logic                                act_valid_i,
    output logic                                act_ready_o,

    input  logic [NUM_LANES_P-1:0][PKT_W-1:0]   wt_data_i,
    input  logic [NUM_LANES_P-1:0]              wt_valid_i,
    output logic [NUM_LANES_P-1:0]              wt_ready_o,

    input  logic [NUM_LANES_P-1:0]              lane_mask_i,          // Active lane mask
    input  logic [SLOT_AW-1:0]                  acc_slot_idx_i,       // Target accumulator slot 0..15
    input  logic [2:0]                          pv_k_idx_i,           // Current P*V k-block index (B_K > 16)
    input  logic                                mac_allow_i,          // Credit-based Stage-1A pacing
    output logic                                mac_fire_o,           // Stage-1A fire pulse to Tile FSM

    // -------------------------------------------------------------------------
    // 3. On-the-Fly O_32b Pre-load Input (from Shared 256b Read, kv_blk > 0)
    // -------------------------------------------------------------------------
    input  logic                                preload_en_i,
    input  logic [255:0]                        preload_rd_data_i,
    input  logic                                preload_rd_valid_i,
    output logic                                preload_rd_ready_o,

    // -------------------------------------------------------------------------
    // 4. Port B Drain Control
    // -------------------------------------------------------------------------
    input  logic                                tile_drain_req_i,
    output logic                                tile_drain_ready_o,
    input  logic [SLOT_AW-1:0]                  tile_drain_slot_i,
    input  logic                                tile_clear_on_drain_i,

    // -------------------------------------------------------------------------
    // 5. Outputs: 256b FP16 / Raw O_32b Bus  &  72b Exp-Free Softmax P_tile
    // -------------------------------------------------------------------------
    output logic [NUM_LANES_P*16-1:0]           out_vec_data_o,       // 256b FP16 or Raw O_32b half
    output logic                                out_vec_valid_o,

    output logic [PKT_W-1:0]                    p_tile_data_o,        // 72b {p_blk[7:0], code[63:0]}
    output logic                                p_tile_valid_o,
    output logic                                p_tile_empty_o
);

    localparam logic [1:0] MODE_GEMM    = 2'd0;
    localparam logic [1:0] MODE_ATTN_QK = 2'd1;
    localparam logic [1:0] MODE_ATTN_PV = 2'd2;
    localparam logic [1:0] MODE_ATTN_O32= 2'd3;

    wire is_gemm     = (core_mode_i == MODE_GEMM);
    wire is_attn_qk  = (core_mode_i == MODE_ATTN_QK);
    wire is_attn_pv  = (core_mode_i == MODE_ATTN_PV) || (core_mode_i == MODE_ATTN_O32);
    wire is_raw_o32  = (core_mode_i == MODE_ATTN_O32);

    // =========================================================================
    // 1. OPERAND HANDSHAKE & e_P UNDERFLOW BLOCK SKIP (1x 8-bit Comparator)
    // =========================================================================
    wire all_wt_valid = &wt_valid_i;
    wire mac_fire     = act_valid_i && all_wt_valid && !preload_en_i && mac_allow_i;

    assign mac_fire_o  = mac_fire;
    assign act_ready_o = all_wt_valid && !preload_en_i && mac_allow_i;
    assign wt_ready_o  = {NUM_LANES_P{act_valid_i && !preload_en_i && mac_allow_i}};

    // On-the-fly 8-bit p_blk scale patch for multi-block FlashAttention (B_K = 32/64/128)
    logic signed [10:0] pv_p_dm;
    wire signed [11:0]  act_exp_patched_raw = $signed({{4{act_data_i[71]}}, act_data_i[71:64]}) +
                                              $signed({pv_p_dm[10], pv_p_dm});
    wire signed [7:0]   act_exp = !is_attn_pv ? signed'(act_data_i[71:64]) :
                                  (act_exp_patched_raw < -12'sd128) ? 8'sh80 :
                                  (act_exp_patched_raw >  12'sd127) ? 8'sd127 :
                                                                      act_exp_patched_raw[7:0];
    wire [PKT_W-1:0]    act_data_eff = is_attn_pv ? {act_exp, act_data_i[63:0]} : act_data_i;

    // Bonus C3: Skip P*V MAC & D-Latch write when e_P < threshold (lossless power gating)
    wire ep_underflow_skip    = is_attn_pv && cfg_ep_skip_en_i && (act_exp < cfg_ep_skip_th_i);

    wire [NUM_LANES_P-1:0] mac_lane_valid = (mac_fire && !ep_underflow_skip) ? lane_mask_i : '0;

    // =========================================================================
    // 2. LOG8-FP4 VECTOR MAC ARRAY [C2] (256 MACs/cycle, 3-Term CSD)
    // =========================================================================
    logic signed [NUM_LANES_P-1:0][31:0] old_res;
    logic [NUM_LANES_P-1:0]              lane_valid_q1;
    logic [SLOT_AW-1:0]                  acc_waddr_q1;
    logic [NUM_LANES_P*32-1:0]           acc_wdata_q1;

    log8_fp4_mac_array #(
        .NUM_LANES_P (NUM_LANES_P),
        .ACC_DEPTH_P (ACC_DEPTH_P),
        .PKT_W       (PKT_W),
        .FRAC_BITS   (FRAC_BITS)
    ) u_mac_array (
        .clk                 (clk),
        .reset_n             (rst_n),
        .lane_valid_i        (mac_lane_valid),
        .lane_acc_idx_i      (acc_slot_idx_i),
        .act_broadcast_i     (act_data_eff),
        .wt_in_i             (wt_data_i),
        .effective_old_res_i (old_res),
        .lane_valid_q1_o     (lane_valid_q1),
        .acc_waddr_o         (acc_waddr_q1),
        .acc_wdata_o         (acc_wdata_q1)
    );

    // =========================================================================
    // 3. 1W2R D-LATCH ACCUMULATOR BUFFER (1 KB, Split 16b+16b MSB Gating)
    // =========================================================================
    logic                      preload_valid;
    logic [SLOT_AW-1:0]        preload_addr;
    logic [NUM_LANES_P*32-1:0] preload_wdata;
    logic [NUM_LANES_P*32-1:0] raw_drained_word;
    logic                      raw_drained_valid;
    logic                      norm_drain_ready;

    // `u_acc_buffer` registers Port B with 1-cycle latency ahead of `u_normalizer`;
    // Tile FSM paces Raw O_32b at 1 slot / 2 cycles so `norm_drain_ready` is always 1 when each slot arrives.
    assign tile_drain_ready_o = is_attn_qk ? 1'b1 : norm_drain_ready;
    wire   drain_fire         = tile_drain_req_i;

    log8llm_acc_buffer #(
        .NUM_LANES_P (NUM_LANES_P),
        .ACC_DEPTH_P (ACC_DEPTH_P),
        .ACC_USE_FF  (ACC_USE_FF)
    ) u_acc_buffer (
        .clk                   (clk),
        .reset_n               (rst_n),
        .lane_valid_q1_i       (lane_valid_q1),
        .acc_addr_q1_i         (acc_waddr_q1),
        .acc_wdata_i           (acc_wdata_q1),
        .old_res_o             (old_res),
        .preload_valid_i       (preload_valid),
        .preload_addr_i        (preload_addr),
        .preload_wdata_i       (preload_wdata),
        .tile_drain_req_i      (drain_fire),
        .tile_drain_acc_idx_i  (tile_drain_slot_i),
        .tile_clear_on_drain_i (tile_clear_on_drain_i),
        .raw_drained_word_o    (raw_drained_word),
        .raw_drained_valid_o   (raw_drained_valid)
    );

    // Delay slot index & mode flags by 1 cycle to align with registered `raw_drained_word`
    logic [SLOT_AW-1:0] drain_slot_d1_q;
    logic               drain_is_qk_d1_q;
    logic               drain_is_gemm_d1_q;
    logic               drain_is_raw_o32_d1_q;
    logic               drain_row_start_d1_q;
    logic [NUM_LANES_P-1:0] drain_key_mask_d1_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drain_slot_d1_q       <= '0;
            drain_is_qk_d1_q      <= 1'b0;
            drain_is_gemm_d1_q    <= 1'b0;
            drain_is_raw_o32_d1_q <= 1'b0;
            drain_row_start_d1_q  <= 1'b0;
            drain_key_mask_d1_q   <= '1;
        end else if (drain_fire) begin
            drain_slot_d1_q       <= tile_drain_slot_i;
            drain_is_qk_d1_q      <= is_attn_qk;
            drain_is_gemm_d1_q    <= is_gemm;
            drain_is_raw_o32_d1_q <= is_raw_o32;
            drain_row_start_d1_q  <= attn_row_start_i;
            drain_key_mask_d1_q   <= attn_key_mask_i;
        end
    end

    // Unpack 512b raw drained word into 16x signed 32b lanes
    logic signed [NUM_LANES_P-1:0][31:0] drained_lanes;
    always_comb begin
        for (int l = 0; l < NUM_LANES_P; l++) begin
            drained_lanes[l] = signed'(raw_drained_word[l*32 +: 32]);
        end
    end

    // =========================================================================
    // 4. EXP-FREE SOFTMAX [C3] -> 72b P_tile + dl + dm
    // =========================================================================
    wire softmax_in_valid = raw_drained_valid && drain_is_qk_d1_q;

    logic                      sm_out_valid;
    logic [4*NUM_LANES_P-1:0]  sm_code_out;
    logic signed [7:0]         sm_p_blk_out;
    logic signed [31:0]        sm_l_contrib;
    logic                      sm_block_empty;
    logic                      sm_row_start_l1;
    logic                      sm_resc_valid_l1;
    logic signed [7:0]         sm_resc_q_l1;
    logic [2:0]                sm_resc_r_l1;

    softmax_requantizer #(
        .BLOCK_SIZE  (NUM_LANES_P),
        .SCORE_FRAC  (FRAC_BITS),
        .NUM_QUERIES (ACC_DEPTH_P)
    ) u_exp_free_softmax (
        .clk           (clk),
        .rst_n         (rst_n),
        .in_valid      (softmax_in_valid),
        .score_in      (drained_lanes),
        .key_mask      (drain_key_mask_d1_q),
        .row_start     (drain_row_start_d1_q),
        .clear         (attn_clear_i),
        .query_idx     (drain_slot_d1_q),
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

    // 72b P_tile output directly to Unified Write-Out -> TCDM
    assign p_tile_data_o  = { sm_p_blk_out, sm_code_out };
    assign p_tile_valid_o = sm_out_valid;
    assign p_tile_empty_o = sm_block_empty;

    // Align query_idx & rescale sideband from softmax lat-1 -> lat-2 for l_accumulator
    logic               sm_blk_vld_l1_q;
    logic [SLOT_AW-1:0] sm_q_l1_q, sm_q_l2_q;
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
            sm_blk_vld_l1_q    <= softmax_in_valid;
            sm_q_l1_q          <= drain_slot_d1_q;
            sm_q_l2_q          <= sm_q_l1_q;
            sm_row_start_l2_q  <= sm_row_start_l1;
            sm_resc_valid_l2_q <= sm_resc_valid_l1;
            sm_resc_q_l2_q     <= sm_resc_q_l1;
            sm_resc_r_l2_q     <= sm_resc_r_l1;
        end
    end

    // =========================================================================
    // 5. ON-THE-FLY PRE-LOAD & 8-LANE CSD O-RESCALER (Replaces 16-lane bank)
    // =========================================================================
    o32_preload_rescaler #(
        .ACC_DEPTH_P (ACC_DEPTH_P)
    ) u_o32_preload (
        .clk             (clk),
        .rst_n           (rst_n),
        .tile_clear_i    (attn_tile_clear_i || attn_clear_i),
        .qk_sub_valid_i  (sm_blk_vld_l1_q),
        .qk_sub_query_i  (sm_q_l1_q),
        .resc_valid_i    (sm_resc_valid_l1),
        .resc_query_i    (sm_q_l1_q),
        .resc_q_i        (sm_resc_q_l1),
        .resc_r_i        (sm_resc_r_l1),
        .pv_query_i      (acc_slot_idx_i),
        .pv_k_idx_i      (pv_k_idx_i),
        .pv_p_dm_o       (pv_p_dm),
        .preload_en_i    (preload_en_i),
        .rd_data_i       (preload_rd_data_i),
        .rd_valid_i      (preload_rd_valid_i),
        .rd_ready_o      (preload_rd_ready_o),
        .preload_valid_o (preload_valid),
        .preload_addr_o  (preload_addr),
        .preload_wdata_o (preload_wdata)
    );

    // =========================================================================
    // 6. DENOMINATOR ACCUMULATOR (l) & SHARED RECIPROCAL 1/l (1 LZC + 32-LUT)
    // =========================================================================
    logic [15:0] inv_l_mant;
    logic [4:0]  inv_l_exp;

    l_accumulator #(
        .SCORE_FRAC  (FRAC_BITS),
        .NUM_QUERIES (ACC_DEPTH_P)
    ) u_l_accum (
        .clk             (clk),
        .rst_n           (rst_n),
        .query_idx       (sm_q_l2_q),
        .drain_query_idx (tile_drain_slot_i),
        .drain_req       (drain_fire && (core_mode_i == MODE_ATTN_PV)),
        .row_start       (sm_row_start_l2_q),
        .clear           (attn_clear_i),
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

    // =========================================================================
    // 7. LAZY FP16 DRAIN NORMALIZER + RAW O_32b BYPASS
    // =========================================================================
    wire norm_drain_in = raw_drained_valid && !drain_is_qk_d1_q;

    log8llm_normalizer #(
        .NUM_LANES_P (NUM_LANES_P),
        .FRAC_BITS   (FRAC_BITS)
    ) u_normalizer (
        .clk            (clk),
        .rst_n          (rst_n),
        .drain_req      (norm_drain_in),
        .drain_ready    (norm_drain_ready),
        .bypass_inv_l   (drain_is_gemm_d1_q),
        .raw_o32_bypass (drain_is_raw_o32_d1_q),
        .accum_in       (drained_lanes),
        .inv_l_mant     (inv_l_mant),
        .inv_l_exp      (inv_l_exp),
        .vec_valid      (out_vec_valid_o),
        .vec_out        (),
        .vec_packed     (out_vec_data_o)
    );

endmodule
