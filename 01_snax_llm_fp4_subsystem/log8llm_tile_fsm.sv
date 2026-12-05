// =============================================================================
// Module: log8llm_tile_fsm.sv
// Description: Unified Lightweight Hardware Tile FSM for Log8LLM
//   Supports:
//     1. GEMM (Prefill M=16 / Decode M=1)     : 0-bubble 2-stage Rolling Drain
//     2. K-Split GEMM (K > 16,384)            : Unscaled O_32b Pre-load & Save
//     3. FlashAttention QK^T + Softmax [C3]   : Auto-clear dm, 2-cyc aligned
//                                               row_start & key_mask, P_tile out
//     4. FlashAttention P*V (Auto-dv Loop)    : Runs all dv=0..num_dv-1 slices
//                                               (Pre-load + CSD Rescale -> PV ->
//                                               Raw O_32b Save or Final 1/l FP16/FP4)
//                                               with ZERO CPU intervention!
// =============================================================================
`timescale 1ns/1ps

module log8llm_tile_fsm #(
    parameter int unsigned ADDR_WIDTH = 32,
    parameter int unsigned NUM_LANES  = 16,
    parameter int unsigned ACC_DEPTH  = 16,
    localparam int unsigned SLOT_AW   = $clog2(ACC_DEPTH)
)(
    input  logic                    clk,
    input  logic                    rst_n,

    // CSR Control & Tile Descriptors (from RV32I Host)
    input  logic                    start_i,
    output logic                    busy_o,
    output logic                    done_irq_o,

    input  logic [1:0]              cfg_op_mode_i,        // 00:GEMM, 01:ATTN_QK, 10:ATTN_PV, 11:RAW_O32
    input  logic                    cfg_keep_dm_i,        // 1: preserve tile_dm_q across preload/dv (FlashAttn)
    input  logic                    cfg_row_start_i,      // 1: kv_blk==0 (start of Q row for Softmax)
    input  logic [4:0]              cfg_m_tokens_i,
    input  logic [15:0]             cfg_k_blocks_i,
    input  logic [15:0]             cfg_n_tiles_i,
    input  logic [NUM_LANES-1:0]    cfg_last_lane_mask_i,
    input  logic                    cfg_preload_o32_i,

    // Auto-dv Loop Descriptors (FlashAttention head_dim slices: dv = 0..num_dv-1)
    input  logic [4:0]              cfg_num_dv_i,         // 0 or 1 = single slice; 4 for d_h=64; 8 for d_h=128
    input  logic [ADDR_WIDTH-1:0]   cfg_wt_base_i,
    input  logic [ADDR_WIDTH-1:0]   cfg_rd_base_i,
    input  logic [ADDR_WIDTH-1:0]   cfg_wo_base_i,
    input  logic [ADDR_WIDTH-1:0]   cfg_dv_wt_stride_i,
    input  logic [ADDR_WIDTH-1:0]   cfg_dv_rd_stride_i,
    input  logic [ADDR_WIDTH-1:0]   cfg_dv_wo_stride_i,

    // Active Streamer Base Addresses (auto-stepped across dv slices)
    output logic [ADDR_WIDTH-1:0]   wt_base_addr_o,
    output logic [ADDR_WIDTH-1:0]   rd_base_addr_o,
    output logic [ADDR_WIDTH-1:0]   wo_base_addr_o,

    // Streamer Launch & Status Hooks
    output logic                    wt_start_o,
    output logic                    act_start_o,
    output logic                    wo_start_o,
    output logic                    rd_start_o,
    input  logic                    wt_busy_i,
    input  logic                    act_busy_i,
    input  logic                    wo_busy_i,
    input  logic                    rd_done_i,

    // Compute Core & Drain Control Hooks
    input  logic                    mac_fire_i,
    input  logic                    drain_headroom_ok_i,
    output logic                    mac_allow_o,
    output logic [1:0]              core_mode_o,
    output logic                    preload_en_o,
    output logic                    o32_resc_clear_o,
    output logic                    attn_row_start_o,
    output logic [NUM_LANES-1:0]    attn_key_mask_o,
    output logic [SLOT_AW-1:0]      acc_slot_idx_o,
    output logic [2:0]              k_blk_idx_o,
    output logic [NUM_LANES-1:0]    lane_mask_o,

    output logic                    tile_drain_req_o,
    input  logic                    tile_drain_ready_i,
    output logic [SLOT_AW-1:0]      tile_drain_slot_o,
    output logic                    tile_clear_on_drain_o
);

    localparam logic [1:0] OP_GEMM    = 2'd0;
    localparam logic [1:0] OP_ATTN_QK = 2'd1;
    localparam logic [1:0] OP_ATTN_PV = 2'd2;
    localparam logic [1:0] OP_RAW_O32 = 2'd3;

    typedef enum logic [2:0] {
        ST_IDLE,
        ST_PRELOAD,
        ST_LAUNCH,
        ST_RUN,
        ST_O32_DRAIN,
        ST_WAIT_DONE
    } state_t;

    state_t state_q;
    logic   start_q;
    wire    start_pulse = start_i && !start_q;

    // Latched job configuration
    logic [1:0]           op_mode_q;
    logic                 preload_q;
    logic                 row_start_q;
    logic [4:0]           m_tokens_q;
    logic [15:0]          k_blocks_q, n_tiles_q;
    logic [NUM_LANES-1:0] last_lane_mask_q;
    logic [4:0]           num_dv_q, dv_cnt_q;
    logic                 rd_start_q;

    // Auto-dv running base addresses (0 multipliers, simple adders)
    logic [ADDR_WIDTH-1:0] dv_wt_addr_q, dv_rd_addr_q, dv_wo_addr_q;
    logic [ADDR_WIDTH-1:0] dv_wt_stride_q, dv_rd_stride_q, dv_wo_stride_q;

    // 3D inner loop counters
    logic [4:0]           tok_cnt_q;
    logic [15:0]          k_cnt_q, nt_cnt_q;

    // 2-stage Rolling Drain shift register (+ row_start & nt_last sideband)
    logic                 dr_vld_s1a_q, dr_vld_s1b_q;
    logic [SLOT_AW-1:0]   dr_slot_s1a_q, dr_slot_s1b_q;
    logic                 dr_rstart_s1a_q, dr_rstart_s1b_q;
    logic                 dr_ntlast_s1a_q, dr_ntlast_s1b_q;

    // Raw O_32b flush & 2-cycle/slot paced drain counters
    logic [1:0]           o32_flush_q;
    logic [4:0]           o32_slot_q;
    logic                 o32_phase_q;

    wire [4:0]  m_eff  = (cfg_m_tokens_i == 5'd0)  ? 5'd1  : cfg_m_tokens_i;
    wire [15:0] k_eff  = (cfg_k_blocks_i == 16'd0) ? 16'd1 : cfg_k_blocks_i;
    wire [15:0] n_eff  = (cfg_n_tiles_i  == 16'd0) ? 16'd1 : cfg_n_tiles_i;
    wire [4:0]  dv_eff = (cfg_num_dv_i   == 5'd0)  ? 5'd1  : cfg_num_dv_i;

    wire is_raw_o32 = (op_mode_q == OP_RAW_O32);
    wire tok_last   = (tok_cnt_q == m_tokens_q - 5'd1);
    wire k_last     = (k_cnt_q   == k_blocks_q - 16'd1);
    wire nt_last    = (nt_cnt_q  == n_tiles_q  - 16'd1);
    wire dv_last    = (dv_cnt_q  == num_dv_q   - 5'd1);

    assign busy_o           = (state_q != ST_IDLE);
    assign preload_en_o     = (state_q == ST_PRELOAD);
    assign core_mode_o      = op_mode_q;

    // Clear tile_dm_q ONLY at start of QK (fresh kv_blk) or K-Split GEMM preload (keep_dm=0).
    // Preserved throughout all dv=0..num_dv-1 slices of FlashAttn PV (keep_dm=1)!
    assign o32_resc_clear_o = (state_q == ST_IDLE) && start_pulse &&
                              ((cfg_op_mode_i == OP_ATTN_QK) ||
                               (cfg_preload_o32_i && !cfg_keep_dm_i));

    assign wt_base_addr_o   = dv_wt_addr_q;
    assign rd_base_addr_o   = dv_rd_addr_q;
    assign wo_base_addr_o   = dv_wo_addr_q;

    assign rd_start_o       = rd_start_q;
    assign wt_start_o       = (state_q == ST_LAUNCH);
    assign act_start_o      = (state_q == ST_LAUNCH);
    assign wo_start_o       = (state_q == ST_LAUNCH);

    assign acc_slot_idx_o   = tok_cnt_q[SLOT_AW-1:0];
    assign k_blk_idx_o      = k_cnt_q[2:0];
    assign lane_mask_o      = nt_last ? last_lane_mask_q : {NUM_LANES{1'b1}};
    assign mac_allow_o      = (state_q == ST_RUN) && !(k_last && !is_raw_o32 && !drain_headroom_ok_i);

    wire trigger_drain_s0   = (state_q == ST_RUN) && mac_fire_i && k_last && !is_raw_o32;

    // Port B Drain Mux: 2-stage Rolling Drain (GEMM / QK / PV_FINAL) vs 2-cyc/slot O32 Drain
    wire o32_draining            = (state_q == ST_O32_DRAIN) && (o32_flush_q == 2'd2);
    assign tile_drain_req_o      = o32_draining ? !o32_phase_q            : dr_vld_s1b_q;
    assign tile_drain_slot_o     = o32_draining ? o32_slot_q[SLOT_AW-1:0] : dr_slot_s1b_q;
    assign tile_clear_on_drain_o = o32_draining ? !o32_phase_q            : dr_vld_s1b_q;

    // 2-cycle aligned Softmax sideband (exact match to tile_drain_req_o)
    assign attn_row_start_o = dr_rstart_s1b_q;
    assign attn_key_mask_o  = dr_ntlast_s1b_q ? last_lane_mask_q : {NUM_LANES{1'b1}};

    wire all_done = !dr_vld_s1a_q && !dr_vld_s1b_q && !wt_busy_i && !act_busy_i && !wo_busy_i;
    assign done_irq_o = (state_q == ST_WAIT_DONE) && all_done && dv_last;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q          <= ST_IDLE;
            start_q          <= 1'b0;
            op_mode_q        <= OP_GEMM;
            preload_q        <= 1'b0;
            row_start_q      <= 1'b0;
            m_tokens_q       <= 5'd1;
            k_blocks_q       <= 16'd1;
            n_tiles_q        <= 16'd1;
            last_lane_mask_q <= {NUM_LANES{1'b1}};
            num_dv_q         <= 5'd1;
            dv_cnt_q         <= 5'd0;
            rd_start_q       <= 1'b0;
            dv_wt_addr_q     <= '0;
            dv_rd_addr_q     <= '0;
            dv_wo_addr_q     <= '0;
            dv_wt_stride_q   <= '0;
            dv_rd_stride_q   <= '0;
            dv_wo_stride_q   <= '0;
            tok_cnt_q        <= 5'd0;
            k_cnt_q          <= 16'd0;
            nt_cnt_q         <= 16'd0;
            dr_vld_s1a_q     <= 1'b0;
            dr_vld_s1b_q     <= 1'b0;
            dr_slot_s1a_q    <= '0;
            dr_slot_s1b_q    <= '0;
            dr_rstart_s1a_q  <= 1'b0;
            dr_rstart_s1b_q  <= 1'b0;
            dr_ntlast_s1a_q  <= 1'b0;
            dr_ntlast_s1b_q  <= 1'b0;
            o32_flush_q      <= 2'd0;
            o32_slot_q       <= 5'd0;
            o32_phase_q      <= 1'b0;
        end else begin
            start_q    <= start_i;
            rd_start_q <= 1'b0;

            dr_vld_s1a_q    <= trigger_drain_s0;
            dr_slot_s1a_q   <= tok_cnt_q[SLOT_AW-1:0];
            dr_rstart_s1a_q <= trigger_drain_s0 && row_start_q && (nt_cnt_q == 16'd0);
            dr_ntlast_s1a_q <= nt_last;

            dr_vld_s1b_q    <= dr_vld_s1a_q;
            dr_slot_s1b_q   <= dr_slot_s1a_q;
            dr_rstart_s1b_q <= dr_rstart_s1a_q;
            dr_ntlast_s1b_q <= dr_ntlast_s1a_q;

            case (state_q)
                ST_IDLE: begin
                    if (start_pulse) begin
                        op_mode_q        <= cfg_op_mode_i;
                        preload_q        <= cfg_preload_o32_i;
                        row_start_q      <= cfg_row_start_i;
                        m_tokens_q       <= m_eff;
                        k_blocks_q       <= k_eff;
                        n_tiles_q        <= n_eff;
                        last_lane_mask_q <= (cfg_last_lane_mask_i == '0) ? {NUM_LANES{1'b1}}
                                                                         : cfg_last_lane_mask_i;
                        num_dv_q         <= dv_eff;
                        dv_cnt_q         <= 5'd0;
                        dv_wt_addr_q     <= cfg_wt_base_i;
                        dv_rd_addr_q     <= cfg_rd_base_i;
                        dv_wo_addr_q     <= cfg_wo_base_i;
                        dv_wt_stride_q   <= cfg_dv_wt_stride_i;
                        dv_rd_stride_q   <= cfg_dv_rd_stride_i;
                        dv_wo_stride_q   <= cfg_dv_wo_stride_i;
                        tok_cnt_q        <= 5'd0;
                        k_cnt_q          <= 16'd0;
                        nt_cnt_q         <= 16'd0;
                        o32_flush_q      <= 2'd0;
                        o32_slot_q       <= 5'd0;
                        o32_phase_q      <= 1'b0;
                        if (cfg_preload_o32_i) begin
                            rd_start_q <= 1'b1;
                            state_q    <= ST_PRELOAD;
                        end else begin
                            state_q    <= ST_LAUNCH;
                        end
                    end
                end

                ST_PRELOAD: begin
                    if (!rd_start_q && rd_done_i) begin
                        state_q <= ST_LAUNCH;
                    end
                end

                ST_LAUNCH: begin
                    state_q <= ST_RUN;
                end

                ST_RUN: begin
                    if (mac_fire_i) begin
                        if (!tok_last) begin
                            tok_cnt_q <= tok_cnt_q + 5'd1;
                        end else begin
                            tok_cnt_q <= 5'd0;
                            if (!k_last) begin
                                k_cnt_q <= k_cnt_q + 16'd1;
                            end else begin
                                k_cnt_q <= 16'd0;
                                if (!nt_last) begin
                                    nt_cnt_q <= nt_cnt_q + 16'd1;
                                end else begin
                                    nt_cnt_q    <= 16'd0;
                                    o32_flush_q <= 2'd0;
                                    o32_slot_q  <= 5'd0;
                                    o32_phase_q <= 1'b0;
                                    state_q     <= is_raw_o32 ? ST_O32_DRAIN : ST_WAIT_DONE;
                                end
                            end
                        end
                    end
                end

                ST_O32_DRAIN: begin
                    if (o32_flush_q < 2'd2) begin
                        o32_flush_q <= o32_flush_q + 2'd1;
                        o32_phase_q <= 1'b0;
                    end else if (!o32_phase_q) begin
                        o32_phase_q <= 1'b1;
                    end else begin
                        o32_phase_q <= 1'b0;
                        if (o32_slot_q == m_tokens_q - 5'd1) begin
                            state_q <= ST_WAIT_DONE;
                        end else begin
                            o32_slot_q <= o32_slot_q + 5'd1;
                        end
                    end
                end

                ST_WAIT_DONE: begin
                    if (all_done) begin
                        if (!dv_last) begin
                            // Auto-advance to next head_dim slice (dv+1) with ZERO CPU overhead!
                            dv_cnt_q     <= dv_cnt_q + 5'd1;
                            dv_wt_addr_q <= dv_wt_addr_q + dv_wt_stride_q;
                            dv_rd_addr_q <= dv_rd_addr_q + dv_rd_stride_q;
                            dv_wo_addr_q <= dv_wo_addr_q + dv_wo_stride_q;
                            tok_cnt_q    <= 5'd0;
                            k_cnt_q      <= 16'd0;
                            nt_cnt_q     <= 16'd0;
                            o32_flush_q  <= 2'd0;
                            o32_slot_q   <= 5'd0;
                            o32_phase_q  <= 1'b0;
                            if (preload_q) begin
                                rd_start_q <= 1'b1;
                                state_q    <= ST_PRELOAD;
                            end else begin
                                state_q    <= ST_LAUNCH;
                            end
                        end else begin
                            state_q <= ST_IDLE;
                        end
                    end
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end

endmodule
