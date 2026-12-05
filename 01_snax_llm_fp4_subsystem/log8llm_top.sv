// =============================================================================
// Module: log8llm_top.sv
// Description: Log8LLM — End-to-End 72-bit Log8-FP4 Edge LLM Accelerator Top
//   Matches the finalized IEEE TCAS-I architecture (`refactored_asic_datapath_v2`):
//     - Gearbox DMA (512b DRAM <-> 8x72b Stride-8 TCDM, 43.2 GB/s @ 600 MHz)
//     - 288-KB Native 72-bit TCDM (32 Banks x 1,024 x 72b, 6T SRAM)
//     - 34-Port Symmetric Sparse TCDM Interconnect (Cluster-Split addr[18])
//     - 4 Refactored Data Streamers:
//         * log8llm_stream_wt_16ch   (16x72b Bank-Paired, SKID=3, Partial-Grant Safe)
//         * log8llm_stream_act       (1x72b Global 3D AGU w/ num_tiles Replay)
//         * snax_stream_read_256b    (4x72b Stride-4: O_32b Pre-load & Dual A+B SFU)
//         * log8llm_stream_write_out (4x72b Stride-4: 72b FP4/P_tile & 256b FP16/O_32b)
//     - log8llm_core (MAC [C2] + 1W2R D-Latch + Pre-load CSD Rescaler
//                     + Exp-Free Softmax [C3] + Denom Accum + Lazy Normalizer)
//     - Custom-FP20 SFU (8-lane ALU: RMSNorm / RoPE / Residual / PWL SwiGLU)
//     - 1-Pass Streaming Log-Quantizer (SLQ Encoder [C1]) + 16x16 V-Transpose
//     - Compact Memory-Mapped CSR Interface for RV32I Host Core / Tile FSM
// =============================================================================
`timescale 1ns/1ps
`include "pe_defines.svh"

module log8llm_top #(
    parameter int unsigned DATA_WIDTH    = 72,
    parameter int unsigned STRB_WIDTH    = 9,
    parameter int unsigned ADDR_WIDTH    = 32,
    parameter int unsigned NUM_BANKS     = 32,
    parameter int unsigned BANK_DEPTH    = 1024,
    parameter int unsigned NUM_LANES     = 16,
    parameter int unsigned ACC_DEPTH     = 16,
    parameter int unsigned SFU_ALU_LANES = 8,
    parameter int unsigned DRAM_DATA_W   = 512,
    parameter bit          ACC_USE_FF    = 1'b0
)(
    input  logic                           clk,
    input  logic                           rst_n,

    // -------------------------------------------------------------------------
    // 1. RV32I Host CSR Bus (Memory-Mapped Control & Status)
    // -------------------------------------------------------------------------
    input  logic                           csr_req_valid_i,
    output logic                           csr_req_ready_o,
    input  logic                           csr_req_write_i,
    input  logic [11:0]                    csr_req_addr_i,
    input  logic [31:0]                    csr_req_wdata_i,
    output logic                           csr_rsp_valid_o,
    output logic [31:0]                    csr_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 2. RV32I Host Global TCDM Port (1x72b, Full R/W: Banks 0..31)
    // -------------------------------------------------------------------------
    input  logic                           cpu_tcdm_req_valid_i,
    output logic                           cpu_tcdm_req_ready_o,
    input  logic [ADDR_WIDTH-1:0]          cpu_tcdm_req_addr_i,
    input  logic                           cpu_tcdm_req_write_i,
    input  logic [DATA_WIDTH-1:0]          cpu_tcdm_req_wdata_i,
    input  logic [STRB_WIDTH-1:0]          cpu_tcdm_req_strb_i,
    output logic                           cpu_tcdm_rsp_valid_o,
    output logic [DATA_WIDTH-1:0]          cpu_tcdm_rsp_rdata_o,

    // -------------------------------------------------------------------------
    // 3. Off-Chip LPDDR5 / DDR SDRAM Interface (512-bit valid/ready)
    // -------------------------------------------------------------------------
    output logic                           dram_req_valid_o,
    input  logic                           dram_req_ready_i,
    output logic [ADDR_WIDTH-1:0]          dram_req_addr_o,
    output logic                           dram_req_write_o,
    output logic [DRAM_DATA_W-1:0]         dram_req_wdata_o,
    output logic [DRAM_DATA_W/8-1:0]       dram_req_strb_o,
    input  logic                           dram_rsp_valid_i,
    input  logic [DRAM_DATA_W-1:0]         dram_rsp_rdata_i,

    // -------------------------------------------------------------------------
    // 4. Lightweight Tile FSM / Core Cycle-Level Control Hooks
    //    (Driven by external Tile FSM or directly via CSR triggers)
    // -------------------------------------------------------------------------
    input  logic                           fsm_drain_req_i,
    output logic                           fsm_drain_ready_o,
    input  logic [3:0]                     fsm_drain_slot_i,
    input  logic                           fsm_drain_clear_i,
    input  logic [3:0]                     fsm_acc_slot_i,
    input  logic [NUM_LANES-1:0]           fsm_lane_mask_i,
    output logic                           irq_done_o
);

    localparam int unsigned BANK_ADDR_W = $clog2(BANK_DEPTH);

    // =========================================================================
    // 1. CSR REGISTER BANK (Clean, Flat, Single-Cycle Read/Write)
    // =========================================================================
    // Start pulses (1-cycle auto-clear)
    logic        csr_dma_start_q, csr_wt_start_q, csr_act_start_q;
    logic        csr_rd_start_q,  csr_wo_start_q, csr_sfu_start_q, csr_v_start_q;
    logic        csr_attn_clear_q, csr_attn_tile_clear_q, csr_tile_start_q;

    // Tile FSM CSRs (0xC0..0xD0)
    logic [1:0]  csr_tile_op_mode_q;
    logic        csr_tile_keep_dm_q, csr_tile_row_start_q;
    logic [4:0]  csr_tile_m_toks_q, csr_tile_num_dv_q;
    logic [15:0] csr_tile_k_blks_q, csr_tile_n_tiles_q, csr_tile_last_mask_q;
    logic        csr_tile_preload_q, csr_tile_raw_o32_q;
    logic [31:0] csr_tile_dv_wt_stride_q, csr_tile_dv_rd_stride_q, csr_tile_dv_wo_stride_q;
    logic        tile_fsm_busy, tile_fsm_done;

    // DMA descriptors
    logic [1:0]  csr_dma_dir_q;
    logic [31:0] csr_dma_dram_addr_q, csr_dma_tcdm_addr_q, csr_dma_size_q;

    // Weight streamer descriptors
    logic [31:0] csr_wt_base_q, csr_wt_rep_q, csr_wt_kblks_q;
    logic [31:0] csr_wt_kstride_q, csr_wt_ntiles_q, csr_wt_tstep_q;

    // Act streamer descriptors
    logic [31:0] csr_act_base_q, csr_act_toks_q, csr_act_tstride_q;
    logic [31:0] csr_act_kblks_q, csr_act_kstride_q, csr_act_ntiles_q;

    // Shared 256b Read streamer descriptors
    logic        csr_rd_dual_en_q;
    logic [31:0] csr_rd_a_base_q, csr_rd_a_nvec_q, csr_rd_a_lstride_q;
    logic [31:0] csr_rd_a_nbatch_q, csr_rd_a_bstride_q;
    logic [31:0] csr_rd_b_base_q, csr_rd_b_lstride_q;

    // Unified Write-Out streamer descriptors
    logic [1:0]  csr_wo_mode_q;
    logic [31:0] csr_wo_base_q, csr_wo_nvec_q, csr_wo_lstride_q;
    logic [31:0] csr_wo_nbatch_q, csr_wo_bstride_q;
    logic [31:0] csr_wo_d2_cnt_q, csr_wo_d2_stride_q;
    logic [31:0] csr_wo_d3_cnt_q, csr_wo_d3_stride_q;
    logic        csr_wo_wrap_en_q;
    logic [15:0] csr_wo_wrap_words_m1_q;

    // Core, SFU, Quantizer & Routing configuration
    logic [1:0]  csr_core_mode_q;
    logic        csr_attn_row_start_q;
    logic [15:0] csr_attn_key_mask_q;
    logic        csr_ep_skip_en_q;
    logic [7:0]  csr_ep_skip_th_q;
    logic        csr_preload_en_q;
    logic        csr_sfu_en_q, csr_sfu_fused_a_q, csr_sfu_out_fp16_q;
    logic [2:0]  csr_sfu_op_q;
    logic [15:0] csr_sfu_nvecs_q;
    logic [31:0] csr_sfu_inv_n_q, csr_sfu_eps_q;
    logic [1:0]  csr_slq_src_sel_q;   // 0: Core/SFU, 1: V-Transpose, 2: TCDM Readback
    logic        csr_wo_fp4_from_p_q; // 1: P_tile from Exp-Free Softmax, 0: SLQ Encoder
    logic [31:0] csr_v_nbatches_q;

    // Status wires from subsystems
    logic        dma_ready, dma_done;
    logic        wt_busy, wt_done, act_busy, act_done;
    logic        rd_busy, rd_done, wo_busy, wo_done, wo_fifo_headroom;
    logic        sfu_busy, sfu_done, v_busy, v_done;
    logic [31:0] stat_dram_rd, stat_dram_wr, stat_tcdm_words, stat_dma_cyc;

    assign csr_req_ready_o = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            csr_rsp_valid_o       <= 1'b0;
            csr_rsp_rdata_o       <= 32'd0;
            csr_dma_start_q       <= 1'b0;
            csr_wt_start_q        <= 1'b0;
            csr_act_start_q       <= 1'b0;
            csr_rd_start_q        <= 1'b0;
            csr_wo_start_q        <= 1'b0;
            csr_sfu_start_q       <= 1'b0;
            csr_v_start_q         <= 1'b0;
            csr_attn_clear_q      <= 1'b0;
            csr_attn_tile_clear_q <= 1'b0;
            csr_tile_start_q        <= 1'b0;
            csr_tile_op_mode_q      <= 2'd0;
            csr_tile_keep_dm_q      <= 1'b0;
            csr_tile_row_start_q    <= 1'b0;
            csr_tile_m_toks_q       <= 5'd1;
            csr_tile_num_dv_q       <= 5'd1;
            csr_tile_k_blks_q       <= 16'd1;
            csr_tile_n_tiles_q      <= 16'd1;
            csr_tile_last_mask_q    <= 16'hFFFF;
            csr_tile_preload_q      <= 1'b0;
            csr_tile_raw_o32_q      <= 1'b0;
            csr_tile_dv_wt_stride_q <= 32'd0;
            csr_tile_dv_rd_stride_q <= 32'd0;
            csr_tile_dv_wo_stride_q <= 32'd0;
            csr_dma_dir_q         <= 2'd0;
            csr_dma_dram_addr_q   <= 32'd0;
            csr_dma_tcdm_addr_q   <= 32'd0;
            csr_dma_size_q        <= 32'd0;
            csr_wt_base_q         <= 32'd0;
            csr_wt_rep_q          <= 32'd1;
            csr_wt_kblks_q        <= 32'd1;
            csr_wt_kstride_q      <= 32'h100;
            csr_wt_ntiles_q       <= 32'd1;
            csr_wt_tstep_q        <= 32'h100;
            csr_act_base_q        <= 32'd0;
            csr_act_toks_q        <= 32'd1;
            csr_act_tstride_q     <= 32'h10;
            csr_act_kblks_q       <= 32'd1;
            csr_act_kstride_q     <= 32'h100;
            csr_act_ntiles_q      <= 32'd1;
            csr_rd_dual_en_q      <= 1'b0;
            csr_rd_a_base_q       <= 32'd0;
            csr_rd_a_nvec_q       <= 32'd0;
            csr_rd_a_lstride_q    <= 32'h40;
            csr_rd_a_nbatch_q     <= 32'd1;
            csr_rd_a_bstride_q    <= 32'd0;
            csr_rd_b_base_q       <= 32'd0;
            csr_rd_b_lstride_q    <= 32'h40;
            csr_wo_mode_q         <= 2'd0;
            csr_wo_base_q         <= 32'd0;
            csr_wo_nvec_q         <= 32'd0;
            csr_wo_lstride_q      <= 32'h10;
            csr_wo_nbatch_q       <= 32'd1;
            csr_wo_bstride_q      <= 32'd0;
            csr_wo_d2_cnt_q       <= 32'd1;
            csr_wo_d2_stride_q    <= 32'd0;
            csr_wo_d3_cnt_q       <= 32'd1;
            csr_wo_d3_stride_q    <= 32'd0;
            csr_wo_wrap_en_q      <= 1'b0;
            csr_wo_wrap_words_m1_q<= 16'd0;
            csr_core_mode_q       <= 2'd0;
            csr_attn_row_start_q  <= 1'b0;
            csr_attn_key_mask_q   <= 16'hFFFF;
            csr_ep_skip_en_q      <= 1'b1;
            csr_ep_skip_th_q      <= 8'hD0; // -48 in signed Log8
            csr_preload_en_q      <= 1'b0;
            csr_sfu_en_q          <= 1'b0;
            csr_sfu_fused_a_q     <= 1'b0;
            csr_sfu_out_fp16_q    <= 1'b0;
            csr_sfu_op_q          <= 3'd0;
            csr_sfu_nvecs_q       <= 16'd1;
            csr_sfu_inv_n_q       <= 32'd0;
            csr_sfu_eps_q         <= 32'd0;
            csr_slq_src_sel_q     <= 2'd0;
            csr_wo_fp4_from_p_q   <= 1'b0;
            csr_v_nbatches_q      <= 32'd1;
        end else begin
            // Auto-clear 1-cycle start/clear pulses
            csr_dma_start_q       <= 1'b0;
            csr_wt_start_q        <= 1'b0;
            csr_act_start_q       <= 1'b0;
            csr_rd_start_q        <= 1'b0;
            csr_wo_start_q        <= 1'b0;
            csr_sfu_start_q       <= 1'b0;
            csr_v_start_q         <= 1'b0;
            csr_attn_clear_q      <= 1'b0;
            csr_attn_tile_clear_q <= 1'b0;
            csr_tile_start_q      <= 1'b0;
            csr_rsp_valid_o       <= csr_req_valid_i;

            if (csr_req_valid_i && csr_req_write_i) begin
                case (csr_req_addr_i[7:0])
                    8'h00: begin // Trigger register
                        csr_dma_start_q       <= csr_req_wdata_i[0];
                        csr_wt_start_q        <= csr_req_wdata_i[1];
                        csr_act_start_q       <= csr_req_wdata_i[2];
                        csr_rd_start_q        <= csr_req_wdata_i[3];
                        csr_wo_start_q        <= csr_req_wdata_i[4];
                        csr_sfu_start_q       <= csr_req_wdata_i[5];
                        csr_v_start_q         <= csr_req_wdata_i[6];
                        csr_attn_clear_q      <= csr_req_wdata_i[7];
                        csr_attn_tile_clear_q <= csr_req_wdata_i[8];
                        csr_tile_start_q      <= csr_req_wdata_i[9];
                    end
                    8'h04: begin // Core & Datapath Mode Control
                        csr_core_mode_q     <= csr_req_wdata_i[1:0];
                        csr_attn_row_start_q<= csr_req_wdata_i[2];
                        csr_preload_en_q    <= csr_req_wdata_i[3];
                        csr_ep_skip_en_q    <= csr_req_wdata_i[4];
                        csr_wo_fp4_from_p_q <= csr_req_wdata_i[5];
                        csr_slq_src_sel_q   <= csr_req_wdata_i[7:6];
                        csr_ep_skip_th_q    <= csr_req_wdata_i[15:8];
                        csr_attn_key_mask_q <= csr_req_wdata_i[31:16];
                    end
                    // DMA CSRs (0x10..0x1C)
                    8'h10: csr_dma_dir_q        <= csr_req_wdata_i[1:0];
                    8'h14: csr_dma_dram_addr_q  <= csr_req_wdata_i;
                    8'h18: csr_dma_tcdm_addr_q  <= csr_req_wdata_i;
                    8'h1C: csr_dma_size_q       <= csr_req_wdata_i;
                    // Weight Streamer CSRs (0x20..0x34)
                    8'h20: csr_wt_base_q        <= csr_req_wdata_i;
                    8'h24: csr_wt_rep_q         <= csr_req_wdata_i;
                    8'h28: csr_wt_kblks_q       <= csr_req_wdata_i;
                    8'h2C: csr_wt_kstride_q     <= csr_req_wdata_i;
                    8'h30: csr_wt_ntiles_q      <= csr_req_wdata_i;
                    8'h34: csr_wt_tstep_q       <= csr_req_wdata_i;
                    // Act Streamer CSRs (0x40..0x54)
                    8'h40: csr_act_base_q       <= csr_req_wdata_i;
                    8'h44: csr_act_toks_q       <= csr_req_wdata_i;
                    8'h48: csr_act_tstride_q    <= csr_req_wdata_i;
                    8'h4C: csr_act_kblks_q      <= csr_req_wdata_i;
                    8'h50: csr_act_kstride_q    <= csr_req_wdata_i;
                    8'h54: csr_act_ntiles_q     <= csr_req_wdata_i;
                    // Shared 256b Read CSRs (0x60..0x7C)
                    8'h60: csr_rd_dual_en_q     <= csr_req_wdata_i[0];
                    8'h64: csr_rd_a_base_q      <= csr_req_wdata_i;
                    8'h68: csr_rd_a_nvec_q      <= csr_req_wdata_i;
                    8'h6C: csr_rd_a_lstride_q   <= csr_req_wdata_i;
                    8'h70: csr_rd_a_nbatch_q    <= csr_req_wdata_i;
                    8'h74: csr_rd_a_bstride_q   <= csr_req_wdata_i;
                    8'h78: csr_rd_b_base_q      <= csr_req_wdata_i;
                    8'h7C: csr_rd_b_lstride_q   <= csr_req_wdata_i;
                    // Unified Write-Out CSRs (0x80..0xAC)
                    8'h80: begin
                        csr_wo_mode_q          <= csr_req_wdata_i[1:0];
                        csr_wo_wrap_en_q       <= csr_req_wdata_i[2];
                        csr_wo_wrap_words_m1_q <= csr_req_wdata_i[31:16];
                    end
                    8'h84: csr_wo_base_q        <= csr_req_wdata_i;
                    8'h88: csr_wo_nvec_q        <= csr_req_wdata_i;
                    8'h8C: csr_wo_lstride_q     <= csr_req_wdata_i;
                    8'h90: csr_wo_nbatch_q      <= csr_req_wdata_i;
                    8'h94: csr_wo_bstride_q     <= csr_req_wdata_i;
                    8'h98: csr_wo_d2_cnt_q      <= csr_req_wdata_i;
                    8'h9C: csr_wo_d2_stride_q   <= csr_req_wdata_i;
                    8'hA0: csr_wo_d3_cnt_q      <= csr_req_wdata_i;
                    8'hA4: csr_wo_d3_stride_q   <= csr_req_wdata_i;
                    // SFU & V-Transpose CSRs (0xB0..0xC0)
                    8'hB0: begin
                        csr_sfu_en_q       <= csr_req_wdata_i[0];
                        csr_sfu_fused_a_q  <= csr_req_wdata_i[1];
                        csr_sfu_out_fp16_q <= csr_req_wdata_i[2];
                        csr_sfu_op_q       <= csr_req_wdata_i[5:3];
                        csr_sfu_nvecs_q    <= csr_req_wdata_i[31:16];
                    end
                    8'hB4: csr_sfu_inv_n_q      <= csr_req_wdata_i;
                    8'hB8: csr_sfu_eps_q        <= csr_req_wdata_i;
                    8'hBC: csr_v_nbatches_q     <= csr_req_wdata_i;
                    // Tile FSM CSRs (0xC0..0xD0)
                    8'hC0: begin
                        csr_tile_last_mask_q <= csr_req_wdata_i[15:0];
                        csr_tile_m_toks_q    <= csr_req_wdata_i[20:16];
                        csr_tile_op_mode_q   <= csr_req_wdata_i[22:21];
                        csr_tile_keep_dm_q   <= csr_req_wdata_i[23];
                        csr_tile_row_start_q <= csr_req_wdata_i[24];
                        csr_tile_num_dv_q    <= csr_req_wdata_i[29:25];
                        csr_tile_preload_q   <= csr_req_wdata_i[30];
                        csr_tile_raw_o32_q   <= csr_req_wdata_i[31];
                    end
                    8'hC4: begin
                        csr_tile_k_blks_q    <= csr_req_wdata_i[15:0];
                        csr_tile_n_tiles_q   <= csr_req_wdata_i[31:16];
                    end
                    8'hC8: csr_tile_dv_wt_stride_q <= csr_req_wdata_i;
                    8'hCC: csr_tile_dv_rd_stride_q <= csr_req_wdata_i;
                    8'hD0: csr_tile_dv_wo_stride_q <= csr_req_wdata_i;
                    default: ;
                endcase
            end

            if (csr_req_valid_i && !csr_req_write_i) begin
                case (csr_req_addr_i[7:0])
                    8'h08: csr_rsp_rdata_o <= { 21'd0, tile_fsm_busy, wo_fifo_headroom, v_busy, sfu_busy,
                                                wo_busy, rd_busy, act_busy, wt_busy, !dma_ready,
                                                dma_done, (tile_fsm_done | wt_done | act_done | wo_done) };
                    8'hF0: csr_rsp_rdata_o <= stat_dram_rd;
                    8'hF4: csr_rsp_rdata_o <= stat_dram_wr;
                    8'hF8: csr_rsp_rdata_o <= stat_tcdm_words;
                    8'hFC: csr_rsp_rdata_o <= stat_dma_cyc;
                    default: csr_rsp_rdata_o <= 32'd0;
                endcase
            end
        end
    end

    assign irq_done_o = dma_done | tile_fsm_done | wt_done | act_done | rd_done | wo_done | sfu_done | v_done;

    // =========================================================================
    // 1b. UNIFIED LIGHTWEIGHT TILE FSM (GEMM + K-Split + FlashAttention Auto-dv)
    // =========================================================================
    logic        tf_wt_start, tf_act_start, tf_wo_start, tf_rd_start;
    logic        tf_mac_allow, tf_preload_en, tf_o32_resc_clear;
    logic        tf_attn_row_start;
    logic [1:0]  tf_core_mode;
    logic [3:0]  tf_acc_slot, tf_drain_slot;
    logic [2:0]  tf_k_blk_idx;
    logic [15:0] tf_lane_mask, tf_attn_key_mask;
    logic [ADDR_WIDTH-1:0] tf_wt_base_addr, tf_rd_base_addr, tf_wo_base_addr;
    logic        tf_drain_req, tf_drain_clear;
    logic        core_mac_fire, core_drain_ready;
    logic        sfu_fifo_headroom;
    logic        v_row_ready;

    wire [1:0] tile_op_mode_eff = csr_tile_raw_o32_q ? 2'd3 : csr_tile_op_mode_q;

    wire drain_headroom_ok = (csr_sfu_en_q && csr_sfu_fused_a_q) ? sfu_fifo_headroom :
                             v_busy                              ? v_row_ready       :
                                                                   (wo_busy ? wo_fifo_headroom : 1'b1);

    log8llm_tile_fsm #(
        .ADDR_WIDTH (ADDR_WIDTH),
        .NUM_LANES  (NUM_LANES),
        .ACC_DEPTH  (ACC_DEPTH)
    ) u_tile_fsm (
        .clk                  (clk),
        .rst_n                (rst_n),
        .start_i              (csr_tile_start_q),
        .busy_o               (tile_fsm_busy),
        .done_irq_o           (tile_fsm_done),
        .cfg_op_mode_i        (tile_op_mode_eff),
        .cfg_keep_dm_i        (csr_tile_keep_dm_q),
        .cfg_row_start_i      (csr_tile_row_start_q),
        .cfg_m_tokens_i       (csr_tile_m_toks_q),
        .cfg_k_blocks_i       (csr_tile_k_blks_q),
        .cfg_n_tiles_i        (csr_tile_n_tiles_q),
        .cfg_last_lane_mask_i (csr_tile_last_mask_q),
        .cfg_preload_o32_i    (csr_tile_preload_q),
        .cfg_num_dv_i         (csr_tile_num_dv_q),
        .cfg_wt_base_i        (csr_wt_base_q),
        .cfg_rd_base_i        (csr_rd_a_base_q),
        .cfg_wo_base_i        (csr_wo_base_q),
        .cfg_dv_wt_stride_i   (csr_tile_dv_wt_stride_q),
        .cfg_dv_rd_stride_i   (csr_tile_dv_rd_stride_q),
        .cfg_dv_wo_stride_i   (csr_tile_dv_wo_stride_q),
        .wt_base_addr_o       (tf_wt_base_addr),
        .rd_base_addr_o       (tf_rd_base_addr),
        .wo_base_addr_o       (tf_wo_base_addr),
        .wt_start_o           (tf_wt_start),
        .act_start_o          (tf_act_start),
        .wo_start_o           (tf_wo_start),
        .rd_start_o           (tf_rd_start),
        .wt_busy_i            (wt_busy),
        .act_busy_i           (act_busy),
        .wo_busy_i            (wo_busy),
        .rd_done_i            (rd_done),
        .mac_fire_i           (core_mac_fire),
        .drain_headroom_ok_i  (drain_headroom_ok),
        .mac_allow_o          (tf_mac_allow),
        .core_mode_o          (tf_core_mode),
        .preload_en_o         (tf_preload_en),
        .o32_resc_clear_o     (tf_o32_resc_clear),
        .attn_row_start_o     (tf_attn_row_start),
        .attn_key_mask_o      (tf_attn_key_mask),
        .acc_slot_idx_o       (tf_acc_slot),
        .k_blk_idx_o          (tf_k_blk_idx),
        .lane_mask_o          (tf_lane_mask),
        .tile_drain_req_o     (tf_drain_req),
        .tile_drain_ready_i   (core_drain_ready),
        .tile_drain_slot_o    (tf_drain_slot),
        .tile_clear_on_drain_o(tf_drain_clear)
    );

    // Mux between internal Tile FSM (automatic) and external/CSR hooks (manual)
    wire       eff_wt_start       = csr_wt_start_q  | tf_wt_start;
    wire       eff_act_start      = csr_act_start_q | tf_act_start;
    wire       eff_wo_start       = csr_wo_start_q  | tf_wo_start;
    wire       eff_rd_start       = csr_rd_start_q  | tf_rd_start;
    wire [31:0]eff_wt_base        = tile_fsm_busy ? tf_wt_base_addr   : csr_wt_base_q;
    wire [31:0]eff_rd_base        = tile_fsm_busy ? tf_rd_base_addr   : csr_rd_a_base_q;
    wire [31:0]eff_wo_base        = tile_fsm_busy ? tf_wo_base_addr   : csr_wo_base_q;
    wire [1:0] eff_core_mode      = tile_fsm_busy ? tf_core_mode      : csr_core_mode_q;
    wire       eff_preload_en     = tile_fsm_busy ? tf_preload_en     : csr_preload_en_q;
    wire       eff_tile_clr       = csr_attn_tile_clear_q | tf_o32_resc_clear;
    wire       eff_attn_row_start = tile_fsm_busy ? tf_attn_row_start : csr_attn_row_start_q;
    wire [15:0]eff_attn_key_mask  = tile_fsm_busy ? tf_attn_key_mask  : csr_attn_key_mask_q;
    wire [3:0] eff_acc_slot       = tile_fsm_busy ? tf_acc_slot       : fsm_acc_slot_i;
    wire [15:0]eff_lane_mask      = tile_fsm_busy ? tf_lane_mask      : fsm_lane_mask_i;
    wire       eff_mac_allow      = tile_fsm_busy ? tf_mac_allow      : 1'b1;
    wire       eff_drain_req      = tile_fsm_busy ? tf_drain_req      : fsm_drain_req_i;
    wire [3:0] eff_drain_slot     = tile_fsm_busy ? tf_drain_slot     : fsm_drain_slot_i;
    wire       eff_drain_clr      = tile_fsm_busy ? tf_drain_clear    : fsm_drain_clear_i;
    assign     fsm_drain_ready_o  = core_drain_ready;

    // =========================================================================
    // 2. GEARBOX DMA (512b DRAM <-> 8x72b Stride-8 TCDM)
    // =========================================================================
    logic [7:0]                  dma_tcdm_req_valid, dma_tcdm_req_ready, dma_tcdm_req_write;
    logic [7:0][ADDR_WIDTH-1:0]  dma_tcdm_req_addr;
    logic [7:0][DATA_WIDTH-1:0]  dma_tcdm_req_wdata;
    logic [7:0][STRB_WIDTH-1:0]  dma_tcdm_req_strb;
    logic [7:0]                  dma_tcdm_rsp_valid;
    logic [7:0][DATA_WIDTH-1:0]  dma_tcdm_rsp_rdata;

    log8llm_dma #(
        .ADDR_WIDTH  (ADDR_WIDTH),
        .TCDM_DATA_W (DATA_WIDTH),
        .TCDM_STRB_W (STRB_WIDTH),
        .TCDM_PORTS  (8),
        .DRAM_DATA_W (DRAM_DATA_W)
    ) u_dma (
        .clk                  (clk),
        .rst_n                (rst_n),
        .desc_valid_i         (csr_dma_start_q),
        .desc_ready_o         (dma_ready),
        .desc_dir_i           (csr_dma_dir_q),
        .desc_dram_addr_i     (csr_dma_dram_addr_q),
        .desc_tcdm_addr_i     (csr_dma_tcdm_addr_q),
        .desc_size_bytes_i    (csr_dma_size_q),
        .desc_done_o          (dma_done),
        .tcdm_req_valid_o     (dma_tcdm_req_valid),
        .tcdm_req_ready_i     (dma_tcdm_req_ready),
        .tcdm_req_addr_o      (dma_tcdm_req_addr),
        .tcdm_req_write_o     (dma_tcdm_req_write),
        .tcdm_req_wdata_o     (dma_tcdm_req_wdata),
        .tcdm_req_strb_o      (dma_tcdm_req_strb),
        .tcdm_rsp_valid_i     (dma_tcdm_rsp_valid),
        .tcdm_rsp_rdata_i     (dma_tcdm_rsp_rdata),
        .dram_req_valid_o     (dram_req_valid_o),
        .dram_req_ready_i     (dram_req_ready_i),
        .dram_req_addr_o      (dram_req_addr_o),
        .dram_req_write_o     (dram_req_write_o),
        .dram_req_wdata_o     (dram_req_wdata_o),
        .dram_req_strb_o      (dram_req_strb_o),
        .dram_rsp_valid_i     (dram_rsp_valid_i),
        .dram_rsp_rdata_i     (dram_rsp_rdata_i),
        .stat_dram_rd_beats_o (stat_dram_rd),
        .stat_dram_wr_beats_o (stat_dram_wr),
        .stat_tcdm_words_o    (stat_tcdm_words),
        .stat_busy_cycles_o   (stat_dma_cyc)
    );

    // =========================================================================
    // 3. 34-PORT SYMMETRIC SPARSE TCDM INTERCONNECT & 288-KB 6T SRAM
    // =========================================================================
    logic                           act_m_req_valid, act_m_req_ready, act_m_rsp_valid;
    logic [ADDR_WIDTH-1:0]          act_m_req_addr;
    logic [DATA_WIDTH-1:0]          act_m_rsp_rdata;

    logic [15:0]                    wt_m_req_valid, wt_m_req_ready, wt_m_rsp_valid;
    logic [15:0][ADDR_WIDTH-1:0]    wt_m_req_addr;
    logic [15:0][DATA_WIDTH-1:0]    wt_m_rsp_rdata;

    logic [3:0]                     rd_m_req_valid, rd_m_req_ready, rd_m_rsp_valid;
    logic [3:0][ADDR_WIDTH-1:0]     rd_m_req_addr;
    logic [3:0][DATA_WIDTH-1:0]     rd_m_rsp_rdata;

    logic [3:0]                     wo_m_req_valid, wo_m_req_ready;
    logic [3:0][ADDR_WIDTH-1:0]     wo_m_req_addr;
    logic [3:0][DATA_WIDTH-1:0]     wo_m_req_wdata;
    logic [3:0][STRB_WIDTH-1:0]     wo_m_req_strb;

    logic [NUM_BANKS-1:0]                   b_req, b_write, b_rvalid;
    logic [NUM_BANKS-1:0][BANK_ADDR_W-1:0]  b_addr;
    logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]   b_wdata, b_rdata;
    logic [NUM_BANKS-1:0][STRB_WIDTH-1:0]   b_strb;

    tcdm_interconnect_llm #(
        .DATA_WIDTH (DATA_WIDTH),
        .STRB_WIDTH (STRB_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .NUM_BANKS  (NUM_BANKS),
        .BANK_DEPTH (BANK_DEPTH)
    ) u_interconnect (
        .clk             (clk),
        .rst_n           (rst_n),
        .act_req_valid_i (act_m_req_valid),
        .act_req_ready_o (act_m_req_ready),
        .act_req_addr_i  (act_m_req_addr),
        .act_rsp_valid_o (act_m_rsp_valid),
        .act_rsp_rdata_o (act_m_rsp_rdata),
        .wt_req_valid_i  (wt_m_req_valid),
        .wt_req_ready_o  (wt_m_req_ready),
        .wt_req_addr_i   (wt_m_req_addr),
        .wt_rsp_valid_o  (wt_m_rsp_valid),
        .wt_rsp_rdata_o  (wt_m_rsp_rdata),
        .rd_req_valid_i  (rd_m_req_valid),
        .rd_req_ready_o  (rd_m_req_ready),
        .rd_req_addr_i   (rd_m_req_addr),
        .rd_rsp_valid_o  (rd_m_rsp_valid),
        .rd_rsp_rdata_o  (rd_m_rsp_rdata),
        .wo_req_valid_i  (wo_m_req_valid),
        .wo_req_ready_o  (wo_m_req_ready),
        .wo_req_addr_i   (wo_m_req_addr),
        .wo_req_wdata_i  (wo_m_req_wdata),
        .wo_req_strb_i   (wo_m_req_strb),
        .cpu_req_valid_i (cpu_tcdm_req_valid_i),
        .cpu_req_ready_o (cpu_tcdm_req_ready_o),
        .cpu_req_addr_i  (cpu_tcdm_req_addr_i),
        .cpu_req_write_i (cpu_tcdm_req_write_i),
        .cpu_req_wdata_i (cpu_tcdm_req_wdata_i),
        .cpu_req_strb_i  (cpu_tcdm_req_strb_i),
        .cpu_rsp_valid_o (cpu_tcdm_rsp_valid_o),
        .cpu_rsp_rdata_o (cpu_tcdm_rsp_rdata_o),
        .dma_req_valid_i (dma_tcdm_req_valid),
        .dma_req_ready_o (dma_tcdm_req_ready),
        .dma_req_addr_i  (dma_tcdm_req_addr),
        .dma_req_write_i (dma_tcdm_req_write),
        .dma_req_wdata_i (dma_tcdm_req_wdata),
        .dma_req_strb_i  (dma_tcdm_req_strb),
        .dma_rsp_valid_o (dma_tcdm_rsp_valid),
        .dma_rsp_rdata_o (dma_tcdm_rsp_rdata),
        .b_req_o         (b_req),
        .b_write_o       (b_write),
        .b_addr_o        (b_addr),
        .b_wdata_o       (b_wdata),
        .b_strb_o        (b_strb),
        .b_rdata_i       (b_rdata),
        .b_rvalid_i      (b_rvalid)
    );

    multi_bank_tcdm_72b #(
        .NUM_BANKS  (NUM_BANKS),
        .DATA_WIDTH (DATA_WIDTH),
        .STRB_WIDTH (STRB_WIDTH),
        .BANK_DEPTH (BANK_DEPTH)
    ) u_tcdm (
        .clk           (clk),
        .rst_n         (rst_n),
        .bank_req_i    (b_req),
        .bank_write_i  (b_write),
        .bank_addr_i   (b_addr),
        .bank_wdata_i  (b_wdata),
        .bank_strb_i   (b_strb),
        .bank_rdata_o  (b_rdata),
        .bank_rvalid_o (b_rvalid)
    );

    // =========================================================================
    // 4. FOUR REFACTORED DATA STREAMERS
    // =========================================================================
    logic [DATA_WIDTH-1:0]             act_stream_data;
    logic                              act_stream_valid, act_stream_ready;
    logic [NUM_LANES-1:0][DATA_WIDTH-1:0] wt_stream_data;
    logic [NUM_LANES-1:0]              wt_stream_valid, wt_stream_ready;
    logic [255:0]                      rd_a_data, rd_b_data;
    logic                              rd_a_valid, rd_a_ready, rd_b_valid, rd_b_ready;

    log8llm_stream_wt_16ch #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .NUM_LANES  (NUM_LANES)
    ) u_wt_streamer (
        .clk                 (clk),
        .rst_n               (rst_n),
        .csr_start_i         (eff_wt_start),
        .busy_o              (wt_busy),
        .done_irq_o          (wt_done),
        .cfg_base_addr_i     (eff_wt_base),
        .cfg_repeat_tokens_i (csr_wt_rep_q),
        .cfg_k_blocks_i      (csr_wt_kblks_q),
        .cfg_k_stride_i      (csr_wt_kstride_q),
        .cfg_num_tiles_i     (csr_wt_ntiles_q),
        .cfg_tile_step_i     (csr_wt_tstep_q),
        .m_tcdm_req_valid_o  (wt_m_req_valid),
        .m_tcdm_req_addr_o   (wt_m_req_addr),
        .m_tcdm_req_ready_i  (wt_m_req_ready),
        .m_tcdm_rsp_rdata_i  (wt_m_rsp_rdata),
        .m_tcdm_rsp_valid_i  (wt_m_rsp_valid),
        .wt_stream_data_o    (wt_stream_data),
        .wt_stream_valid_o   (wt_stream_valid),
        .wt_stream_ready_i   (wt_stream_ready)
    );

    log8llm_stream_act #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_act_streamer (
        .clk                (clk),
        .rst_n              (rst_n),
        .csr_start_i        (eff_act_start),
        .busy_o             (act_busy),
        .done_irq_o         (act_done),
        .cfg_base_addr_i    (csr_act_base_q),
        .cfg_tokens_i       (csr_act_toks_q),
        .cfg_token_stride_i (csr_act_tstride_q),
        .cfg_k_blocks_i     (csr_act_kblks_q),
        .cfg_k_stride_i     (csr_act_kstride_q),
        .cfg_num_tiles_i    (csr_act_ntiles_q),
        .m_tcdm_req_valid_o (act_m_req_valid),
        .m_tcdm_req_addr_o  (act_m_req_addr),
        .m_tcdm_req_ready_i (act_m_req_ready),
        .m_tcdm_rsp_rdata_i (act_m_rsp_rdata),
        .m_tcdm_rsp_valid_i (act_m_rsp_valid),
        .act_stream_data_o  (act_stream_data),
        .act_stream_valid_o (act_stream_valid),
        .act_stream_ready_i (act_stream_ready)
    );

    snax_stream_read_256b #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_read_256b (
        .clk                  (clk),
        .rst_n                (rst_n),
        .csr_start_i          (eff_rd_start),
        .busy_o               (rd_busy),
        .done_irq_o           (rd_done),
        .cfg_dual_en_i        (csr_rd_dual_en_q),
        .cfg_a_base_addr_i    (eff_rd_base),
        .cfg_a_num_vectors_i  (csr_rd_a_nvec_q),
        .cfg_a_line_stride_i  (csr_rd_a_lstride_q),
        .cfg_a_num_batches_i  (csr_rd_a_nbatch_q),
        .cfg_a_batch_stride_i (csr_rd_a_bstride_q),
        .cfg_b_base_addr_i    (csr_rd_b_base_q),
        .cfg_b_line_stride_i  (csr_rd_b_lstride_q),
        .m_tcdm_req_valid_o   (rd_m_req_valid),
        .m_tcdm_req_addr_o    (rd_m_req_addr),
        .m_tcdm_req_ready_i   (rd_m_req_ready),
        .m_tcdm_rsp_rdata_i   (rd_m_rsp_rdata),
        .m_tcdm_rsp_valid_i   (rd_m_rsp_valid),
        .stream_a_data_o      (rd_a_data),
        .stream_a_valid_o     (rd_a_valid),
        .stream_a_ready_i     (rd_a_ready),
        .stream_b_data_o      (rd_b_data),
        .stream_b_valid_o     (rd_b_valid),
        .stream_b_ready_i     (rd_b_ready)
    );

    // =========================================================================
    // 5. LOG8LLM COMPUTE CORE (MAC + D-Latch + CSD O-Rescaler + Softmax + Norm)
    // =========================================================================
    logic [255:0]          core_vec_data;
    logic                  core_vec_valid;
    logic [DATA_WIDTH-1:0] core_p_tile_data;
    logic                  core_p_tile_valid;
    logic                  preload_rd_ready;

    log8llm_core #(
        .NUM_LANES_P (NUM_LANES),
        .ACC_DEPTH_P (ACC_DEPTH),
        .PKT_W       (DATA_WIDTH),
        .ACC_USE_FF  (ACC_USE_FF)
    ) u_core (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .core_mode_i           (eff_core_mode),
        .attn_clear_i          (csr_attn_clear_q),
        .attn_tile_clear_i     (eff_tile_clr),
        .attn_row_start_i      (eff_attn_row_start),
        .attn_key_mask_i       (eff_attn_key_mask),
        .cfg_ep_skip_en_i      (csr_ep_skip_en_q),
        .cfg_ep_skip_th_i      (signed'(csr_ep_skip_th_q)),
        .act_data_i            (act_stream_data),
        .act_valid_i           (act_stream_valid),
        .act_ready_o           (act_stream_ready),
        .wt_data_i             (wt_stream_data),
        .wt_valid_i            (wt_stream_valid),
        .wt_ready_o            (wt_stream_ready),
        .lane_mask_i           (eff_lane_mask),
        .acc_slot_idx_i        (eff_acc_slot),
        .pv_k_idx_i            (tile_fsm_busy ? tf_k_blk_idx : 3'd0),
        .mac_allow_i           (eff_mac_allow),
        .mac_fire_o            (core_mac_fire),
        .preload_en_i          (eff_preload_en),
        .preload_rd_data_i     (rd_a_data),
        .preload_rd_valid_i    (rd_a_valid && eff_preload_en),
        .preload_rd_ready_o    (preload_rd_ready),
        .tile_drain_req_i      (eff_drain_req),
        .tile_drain_ready_o    (core_drain_ready),
        .tile_drain_slot_i     (eff_drain_slot),
        .tile_clear_on_drain_i (eff_drain_clr),
        .out_vec_data_o        (core_vec_data),
        .out_vec_valid_o       (core_vec_valid),
        .p_tile_data_o         (core_p_tile_data),
        .p_tile_valid_o        (core_p_tile_valid),
        .p_tile_empty_o        ()
    );

    // =========================================================================
    // 6. CUSTOM-FP20 SFU (8-Lane ALU + 8-Entry Fused Input Skid FIFO)
    // =========================================================================
    logic [255:0] sfu_out_data;
    logic         sfu_out_valid, sfu_out_ready;
    logic         sfu_in_a_ready, sfu_in_b_ready;

    logic [255:0] fused_fifo_data;
    logic         fused_fifo_valid, fused_fifo_ready;
    logic [4:0]   fused_fifo_level;

    skid_buffer #(
        .DATA_WIDTH (256),
        .DEPTH      (16)
    ) u_sfu_fused_fifo (
        .clk      (clk),
        .rst_n    (rst_n),
        .push     (csr_sfu_en_q && csr_sfu_fused_a_q && core_vec_valid && fused_fifo_ready),
        .data_in  (core_vec_data),
        .pop      (csr_sfu_en_q && csr_sfu_fused_a_q && fused_fifo_valid && sfu_in_a_ready),
        .data_out (fused_fifo_data),
        .ready    (fused_fifo_ready),
        .valid    (fused_fifo_valid),
        .level    (fused_fifo_level)
    );
    // 5-cycle pipeline latency from mac_fire -> core_vec_valid: 8 free slots guarantees 0 overflow!
    assign sfu_fifo_headroom = (fused_fifo_level <= 5'd8);

    // Operand A: Fused from Core via 8-entry FIFO (csr_sfu_fused_a_q=1) or TCDM Read Stream A
    wire [255:0] sfu_in_a_data  = csr_sfu_fused_a_q ? fused_fifo_data  : rd_a_data;
    wire         sfu_in_a_valid = csr_sfu_en_q && (csr_sfu_fused_a_q ? fused_fifo_valid : rd_a_valid);
    // Operand B: TCDM Read Stream B (dual mode) or Stream A (fused 1-op mode)
    wire [255:0] sfu_in_b_data  = csr_rd_dual_en_q  ? rd_b_data      : rd_a_data;
    wire         sfu_in_b_valid = csr_sfu_en_q && (csr_rd_dual_en_q  ? rd_b_valid     : rd_a_valid);

    snax_llm_sfu_opt_pipe #(
        .NUM_LANES (NUM_LANES),
        .ALU_LANES (SFU_ALU_LANES)
    ) u_sfu (
        .clk              (clk),
        .rst_n            (rst_n),
        .start_i          (csr_sfu_start_q),
        .cfg_op_i         (csr_sfu_op_q),
        .cfg_num_vecs_i   (csr_sfu_nvecs_q),
        .cfg_inv_n_fp32_i (csr_sfu_inv_n_q),
        .cfg_eps_fp32_i   (csr_sfu_eps_q),
        .busy_o           (sfu_busy),
        .done_o           (sfu_done),
        .in_a_fp16_i      (sfu_in_a_data),
        .in_a_valid_i     (sfu_in_a_valid),
        .in_a_ready_o     (sfu_in_a_ready),
        .in_b_fp16_i      (sfu_in_b_data),
        .in_b_valid_i     (sfu_in_b_valid),
        .in_b_ready_o     (sfu_in_b_ready),
        .out_fp16_o       (sfu_out_data),
        .out_valid_o      (sfu_out_valid),
        .out_ready_i      (sfu_out_ready)
    );

    // =========================================================================
    // 7. 16x16 V-TRANSPOSE BUFFER & 1-PASS LOG-QUANTIZER (SLQ ENCODER [C1])
    // =========================================================================
    logic       v_wr_en, v_col_valid;
    logic [3:0] v_wr_row, v_rd_col;
    logic [NUM_LANES-1:0][15:0] v_wr_lanes, v_col_lanes;
    logic [255:0]               v_col_packed;

    wire [255:0] active_vec_bus_data  = (csr_sfu_en_q) ? sfu_out_data  : core_vec_data;
    wire         active_vec_bus_valid = (csr_sfu_en_q) ? sfu_out_valid : core_vec_valid;

    always_comb begin
        for (int l = 0; l < NUM_LANES; l++) begin
            v_wr_lanes[l]            = active_vec_bus_data[l*16 +: 16];
            v_col_packed[l*16 +: 16] = v_col_lanes[l];
        end
    end

    logic                  slq_in_ready;
    logic [DATA_WIDTH-1:0] slq_pkt_data;
    logic                  slq_pkt_valid;

    snax_transpose_ctrl #(
        .TOKENS (NUM_LANES)
    ) u_v_trans_ctrl (
        .clk           (clk),
        .rst_n         (rst_n),
        .start_i       (csr_v_start_q),
        .num_batches_i (csr_v_nbatches_q),
        .busy_o        (v_busy),
        .done_o        (v_done),
        .row_valid_i   (v_busy && active_vec_bus_valid),
        .row_ready_o   (v_row_ready),
        .wr_en_o       (v_wr_en),
        .wr_row_o      (v_wr_row),
        .col_valid_o   (v_col_valid),
        .col_accept_i  (slq_in_ready),
        .pipe_idle_i   (slq_in_ready),
        .rd_col_o      (v_rd_col)
    );

    snax_transpose_buffer #(
        .TOKENS     (NUM_LANES),
        .CHANNELS   (NUM_LANES),
        .DATA_WIDTH (16)
    ) u_v_transpose (
        .clk     (clk),
        .rst_n   (rst_n),
        .wr_en   (v_wr_en),
        .wr_row  (v_wr_row),
        .wr_data (v_wr_lanes),
        .rd_col  (v_rd_col),
        .rd_data (v_col_lanes)
    );

    // 3-to-1 SLQ Encoder Input Mux: 0=Core/SFU, 1=V-Transpose, 2=TCDM Readback
    logic [255:0] slq_in_packed;
    logic         slq_in_valid;
    logic [NUM_LANES-1:0][15:0] slq_in_lanes;

    always_comb begin
        case (csr_slq_src_sel_q)
            2'd1: begin
                slq_in_packed = v_col_packed;
                slq_in_valid  = v_col_valid;
            end
            2'd2: begin
                slq_in_packed = rd_a_data;
                slq_in_valid  = rd_a_valid && !csr_preload_en_q && !csr_sfu_en_q;
            end
            default: begin
                slq_in_packed = active_vec_bus_data;
                slq_in_valid  = active_vec_bus_valid && !v_busy && (csr_wo_mode_q != 2'd1);
            end
        endcase
        for (int l = 0; l < NUM_LANES; l++) begin
            slq_in_lanes[l] = slq_in_packed[l*16 +: 16];
        end
    end

    logic wo_fp16_ready, wo_fp4_ready;

    log_quantizer #(
        .BLOCK_SIZE   (NUM_LANES),
        .PACKET_WIDTH (DATA_WIDTH)
    ) u_slq_encoder (
        .clk        (clk),
        .reset_n    (rst_n),
        .fp16_in    (slq_in_lanes),
        .in_valid   (slq_in_valid),
        .in_ready   (slq_in_ready),
        .packed_vec (slq_pkt_data),
        .out_valid  (slq_pkt_valid),
        .out_ready  (wo_fp4_ready && !csr_wo_fp4_from_p_q)
    );

    // Consumer Ready Routing for Shared 256b Read & SFU
    assign rd_a_ready = eff_preload_en                        ? preload_rd_ready :
                        (csr_sfu_en_q && !csr_sfu_fused_a_q)  ? sfu_in_a_ready   :
                        (csr_sfu_en_q && !csr_rd_dual_en_q)   ? sfu_in_b_ready   :
                        (csr_slq_src_sel_q == 2'd2)           ? slq_in_ready     : 1'b1;

    assign rd_b_ready = (csr_sfu_en_q && csr_rd_dual_en_q)    ? sfu_in_b_ready   : 1'b1;

    assign sfu_out_ready = csr_sfu_out_fp16_q ? wo_fp16_ready :
                           v_busy             ? v_row_ready   : slq_in_ready;

    // =========================================================================
    // 8. UNIFIED 4x72b WRITE-OUT STREAMER (FP4 / P_tile & 256b FP16 / Raw O_32b)
    // =========================================================================
    wire [DATA_WIDTH-1:0] wo_fp4_in_data  = csr_wo_fp4_from_p_q ? core_p_tile_data  : slq_pkt_data;
    wire                  wo_fp4_in_valid = csr_wo_fp4_from_p_q ? core_p_tile_valid : slq_pkt_valid;

    log8llm_stream_write_out #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH),
        .NUM_LANES  (NUM_LANES),
        .STRB_WIDTH (STRB_WIDTH)
    ) u_write_out (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .csr_start_i           (eff_wo_start),
        .busy_o                (wo_busy),
        .done_irq_o            (wo_done),
        .cfg_mode_i            (csr_wo_mode_q),
        .cfg_base_addr_i       (eff_wo_base),
        .cfg_num_vectors_i     (csr_wo_nvec_q),
        .cfg_line_stride_i     (csr_wo_lstride_q),
        .cfg_num_batches_i     (csr_wo_nbatch_q),
        .cfg_batch_stride_i    (csr_wo_bstride_q),
        .cfg_dim2_cnt_i        (csr_wo_d2_cnt_q),
        .cfg_dim2_stride_i     (csr_wo_d2_stride_q),
        .cfg_dim3_cnt_i        (csr_wo_d3_cnt_q),
        .cfg_dim3_stride_i     (csr_wo_d3_stride_q),
        .cfg_wrap_en_i         (csr_wo_wrap_en_q),
        .cfg_wrap_words_m1_i   (csr_wo_wrap_words_m1_q),
        .core_out_fp16_data_i  (active_vec_bus_data),
        .core_out_fp16_valid_i (active_vec_bus_valid && (csr_wo_mode_q == 2'd1) && !v_busy),
        .core_out_fp16_ready_o (wo_fp16_ready),
        .core_out_fp4_data_i   (wo_fp4_in_data),
        .core_out_fp4_valid_i  (wo_fp4_in_valid),
        .core_out_fp4_ready_o  (wo_fp4_ready),
        .fifo_has_headroom_o   (wo_fifo_headroom),
        .m_tcdm_req_valid_o    (wo_m_req_valid),
        .m_tcdm_req_addr_o     (wo_m_req_addr),
        .m_tcdm_req_wdata_o    (wo_m_req_wdata),
        .m_tcdm_req_strb_o     (wo_m_req_strb),
        .m_tcdm_req_ready_i    (wo_m_req_ready)
    );

endmodule
