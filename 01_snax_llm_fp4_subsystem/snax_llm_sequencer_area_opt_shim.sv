// =============================================================================
// Shim: keeps the original module name so snax_llm_top_clean.sv is untouched.
// The implementation lives in snax_llm_sequencer_area_opt.sv.
// =============================================================================
`timescale 1ns/1ps

module snax_llm_sequencer #(
    parameter int unsigned ADDR_WIDTH       = 32,
    parameter int unsigned NUM_LANES        = 16,
    parameter int unsigned NUM_RING_SLOTS   = 4,
    parameter int unsigned SLOT_SIZE_BYTES  = 128 * 1024,
    parameter int unsigned OUT_PIPE_CREDITS = 4,
    parameter int unsigned CAP_O_TILES      = 16
)(
    input  logic                                clk,
    input  logic                                rst_n,

    // =========================================================================
    // 1. JOB CONTROL & CONFIGURATION DESCRIPTOR
    // =========================================================================
    input  logic                                start_i,
    output logic                                busy_o,
    output logic                                done_o,

    input  logic [1:0]                          cfg_op_mode_i,
    input  logic                                cfg_is_causal_i,
    input  logic                                cfg_enable_dma_i,
    input  logic                                cfg_dma_wb_i,
    input  logic                                cfg_gemm_decode_i,
    input  logic [1:0]                          cfg_out_mode_i,
    input  logic [7:0]                          cfg_gemm_k_tiles_m1_i,
    input  logic [7:0]                          cfg_gqa_group_m1_i,
    input  logic                                cfg_act_bank_layout_i,
    input  logic                                cfg_out_bank_layout_i,

    // Attention dimensions
    input  logic [7:0]                          cfg_attn_h_i,
    input  logic [15:0]                         cfg_attn_q_tiles_i,
    input  logic [3:0]                          cfg_attn_m_q_i,
    input  logic [15:0]                         cfg_attn_dv_tiles_i,
    input  logic [15:0]                         cfg_attn_kv_tiles_i,
    input  logic [15:0]                         cfg_attn_k_blocks_i,

    // GEMM dimensions
    input  logic [15:0]                         cfg_gemm_n_tiles_i,
    input  logic [15:0]                         cfg_gemm_m_tiles_i,
    input  logic [15:0]                         cfg_gemm_k_blocks_i,

    // Base addresses & strides
    input  logic [ADDR_WIDTH-1:0]               cfg_tcdm_ring_base_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_tcdm_q_base_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_tcdm_out_base_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_dram_kv_base_i,
    input  logic [31:0]                         cfg_stride_tile_i,

    // V-Transpose / Readback descriptors
    input  logic [ADDR_WIDTH-1:0]               cfg_v_base_i,
    input  logic [31:0]                         cfg_v_num_batches_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_v_out_base_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_rd_base_i,
    input  logic [31:0]                         cfg_rd_num_vectors_i,
    input  logic [31:0]                         cfg_rd_line_stride_i,
    input  logic [ADDR_WIDTH-1:0]               cfg_rd_out_base_i,

    // Macro-Tiling & Attention Extended DMA controls
    input  logic                                cfg_gemm_macro_dma_i     = 1'b0,
    input  logic [7:0]                          cfg_gemm_m_sub_tiles_i   = 8'd0,
    input  logic [7:0]                          cfg_gemm_n_sub_tiles_i   = 8'd0,
    input  logic [ADDR_WIDTH-1:0]               cfg_dram_act_base_i      = '0,
    input  logic [ADDR_WIDTH-1:0]               cfg_dram_out_base_i      = '0,
    input  logic [31:0]                         cfg_macro_a_buf_stride_i = 32'd0,
    input  logic [31:0]                         cfg_macro_o_buf_stride_i = 32'd0,
    input  logic                                cfg_attn_kv_pin_i        = 1'b0,
    input  logic                                cfg_attn_sep_kv_i        = 1'b0,
    input  logic [ADDR_WIDTH-1:0]               cfg_dram_v_base_i        = '0,
    input  logic [13:0]                         cfg_attn_kv_past_tiles_i = 14'd0,

    // =========================================================================
    // 2. DMA MASTER INTERFACE
    // =========================================================================
    output logic                                dma_req_valid_o,
    input  logic                                dma_req_ready_i,
    output logic [1:0]                          dma_req_dir_o,
    output logic [ADDR_WIDTH-1:0]               dma_req_dram_addr_o,
    output logic [ADDR_WIDTH-1:0]               dma_req_tcdm_addr_o,
    output logic [31:0]                         dma_req_size_bytes_o,
    input  logic                                dma_done_i,

    // =========================================================================
    // 3. ACTIVATION STREAMER INTERFACE
    // =========================================================================
    output logic                                act_start_o,
    output logic [ADDR_WIDTH-1:0]               act_base_o,
    output logic [31:0]                         act_k_blocks_o,
    output logic [31:0]                         act_k_stride_o,
    output logic [31:0]                         act_tokens_o,
    output logic [31:0]                         act_token_stride_o,
    input  logic                                act_busy_i,
    input  logic                                act_valid_i,
    output logic                                act_ready_o,

    // =========================================================================
    // 4. 16-CHANNEL WEIGHT / KV STREAMER INTERFACE
    // =========================================================================
    output logic                                wt_start_o,
    output logic [ADDR_WIDTH-1:0]               wt_base_o,
    output logic [31:0]                         wt_repeat_o,
    output logic [31:0]                         wt_k_blocks_o,
    output logic [31:0]                         wt_k_stride_o,
    output logic [31:0]                         wt_num_tiles_o,
    output logic [31:0]                         wt_tile_step_o,
    input  logic                                wt_busy_i,
    input  logic [NUM_LANES-1:0]                wt_valid_i,
    output logic [NUM_LANES-1:0]                wt_ready_o,

    // =========================================================================
    // 5. WRITE-OUT STREAMER INTERFACE
    // =========================================================================
    output logic                                wo_start_o,
    output logic [1:0]                          wo_mode_o,
    output logic [ADDR_WIDTH-1:0]               wo_base_o,
    output logic [31:0]                         wo_num_vectors_o,
    output logic [31:0]                         wo_line_stride_o,
    output logic [31:0]                         wo_num_batches_o,
    output logic [31:0]                         wo_batch_stride_o,
    output logic [31:0]                         wo_dim2_cnt_o,
    output logic [31:0]                         wo_dim2_stride_o,
    output logic [31:0]                         wo_dim3_cnt_o,
    output logic [31:0]                         wo_dim3_stride_o,
    input  logic                                wo_busy_i,
    input  logic                                wo_done_i,

    // =========================================================================
    // 6. V-TRANSPOSE & TCDM FP16 READBACK STREAMER INTERFACES
    // =========================================================================
    output logic                                v_start_o,
    output logic [31:0]                         v_num_batches_o,
    input  logic                                v_busy_i,
    input  logic                                v_done_i,
    output logic                                rd_start_o,
    output logic [ADDR_WIDTH-1:0]               rd_base_o,
    output logic [31:0]                         rd_num_vectors_o,
    output logic [31:0]                         rd_line_stride_o,
    output logic [31:0]                         rd_vec_stride_o,
    output logic [31:0]                         rd_num_batches_o,
    output logic [31:0]                         rd_batch_stride_o,
    input  logic                                rd_busy_i,
    input  logic                                rd_done_i,

    // =========================================================================
    // 7. COMPUTE CORE CONTROL INTERFACE
    // =========================================================================
    output logic [1:0]                          cfg_mode_o,
    output logic                                cfg_row_start_o,
    output logic [NUM_LANES-1:0]                cfg_key_mask_o,
    output logic                                cfg_enable_slq_o,
    output logic                                tile_drain_req_o,
    output logic [3:0]                          tile_drain_idx_o,
    output logic                                tile_clear_on_drain_o,
    output logic [NUM_LANES-1:0]                lane_valid_o,
    output logic [3:0]                          lane_acc_idx_o,
    input  logic                                p_fifo_empty_i,
    input  logic                                p_fifo_almost_full_i,
    input  logic                                core_fp16_valid_i,
    input  logic                                core_out_fifo_ready_i,
    input  logic                                core_fp16_ready_i = 1'b0
);

    // =========================================================================
    // SECTION 0: PARAMETERS, STATE TYPES & SHARED GEOMETRY
    // =========================================================================
    snax_llm_sequencer_area_opt #(
        .ADDR_WIDTH      (ADDR_WIDTH),
        .NUM_LANES       (NUM_LANES),
        .NUM_RING_SLOTS  (NUM_RING_SLOTS),
        .SLOT_SIZE_BYTES (SLOT_SIZE_BYTES),
        .OUT_PIPE_CREDITS(OUT_PIPE_CREDITS),
        .CAP_O_TILES     (CAP_O_TILES)
    ) u_area_opt (
        .*
    );

`ifndef SYNTHESIS
    // TB-observable aliases retained at the original u_seq hierarchy level.
    wire [4:0] state_q = u_area_opt.state_q;
    wire [3:0] inflight_out_cnt_q = u_area_opt.inflight_out_cnt_q;
`endif

endmodule
