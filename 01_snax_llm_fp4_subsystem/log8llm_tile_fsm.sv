// =============================================================================
// Module: log8llm_tile_fsm.sv
// Description: Lightweight Hardware Tile FSM for Log8LLM (GEMM + K-Split)
//   - Automates inner-tile cycle-level control for:
//       1. Decode  (M_tile = 1,  N_sub/16 tiles) : 0-bubble 2-stage Rolling Drain
//       2. Prefill (M_tile = 16, N_sub/16 tiles) : 0-bubble 2-stage Rolling Drain
//       3. K-Split (K > 16,384)                  : Automatic O_32b Pre-load & Raw O_32b Drain
//   - Credit-based headroom pacing (`mac_allow_o`) on `k_last` prevents
//     downstream overflow (Fused 8-lane SFU / V-Transpose) with 1 single FSM.
// =============================================================================
`timescale 1ns/1ps

module log8llm_tile_fsm #(
    parameter int unsigned NUM_LANES = 16,
    parameter int unsigned ACC_DEPTH = 16,
    localparam int unsigned SLOT_AW  = $clog2(ACC_DEPTH)
)(
    input  logic                    clk,
    input  logic                    rst_n,

    // CSR Control & Tile Descriptors (from RV32I Host)
    input  logic                    start_i,
    output logic                    busy_o,
    output logic                    done_irq_o,

    input  logic [4:0]              cfg_m_tokens_i,
    input  logic [15:0]             cfg_k_blocks_i,
    input  logic [15:0]             cfg_n_tiles_i,
    input  logic [NUM_LANES-1:0]    cfg_last_lane_mask_i,
    input  logic                    cfg_preload_o32_i,
    input  logic                    cfg_raw_o32_out_i,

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
    output logic [SLOT_AW-1:0]      acc_slot_idx_o,
    output logic [NUM_LANES-1:0]    lane_mask_o,

    output logic                    tile_drain_req_o,
    input  logic                    tile_drain_ready_i,
    output logic [SLOT_AW-1:0]      tile_drain_slot_o,
    output logic                    tile_clear_on_drain_o
);

    localparam logic [1:0] CORE_MODE_GEMM    = 2'd0;
    localparam logic [1:0] CORE_MODE_RAW_O32 = 2'd3;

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

    logic [4:0]           m_tokens_q;
    logic [15:0]          k_blocks_q, n_tiles_q;
    logic [NUM_LANES-1:0] last_lane_mask_q;
    logic                 raw_o32_q;

    logic [4:0]           tok_cnt_q;
    logic [15:0]          k_cnt_q, nt_cnt_q;

    // 2-stage Rolling Drain shift register (10 FFs)
    logic                 dr_vld_s1a_q, dr_vld_s1b_q;
    logic [SLOT_AW-1:0]   dr_slot_s1a_q, dr_slot_s1b_q;

    // K-Split Raw O_32b flush & 2-cycle/slot paced drain counters
    logic [1:0]           o32_flush_q;
    logic [4:0]           o32_slot_q;
    logic                 o32_phase_q; // 0: issue drain_req, 1: hold 1 cyc for 2x256b split

    wire [4:0]  m_eff = (cfg_m_tokens_i == 5'd0)  ? 5'd1  : cfg_m_tokens_i;
    wire [15:0] k_eff = (cfg_k_blocks_i == 16'd0) ? 16'd1 : cfg_k_blocks_i;
    wire [15:0] n_eff = (cfg_n_tiles_i  == 16'd0) ? 16'd1 : cfg_n_tiles_i;

    wire tok_last = (tok_cnt_q == m_tokens_q - 5'd1);
    wire k_last   = (k_cnt_q   == k_blocks_q - 16'd1);
    wire nt_last  = (nt_cnt_q  == n_tiles_q  - 16'd1);

    assign busy_o           = (state_q != ST_IDLE);
    assign preload_en_o     = (state_q == ST_PRELOAD);
    assign o32_resc_clear_o = (state_q == ST_IDLE) && start_pulse && cfg_preload_o32_i;
    assign core_mode_o      = raw_o32_q ? CORE_MODE_RAW_O32 : CORE_MODE_GEMM;

    assign rd_start_o       = (state_q == ST_IDLE) && start_pulse && cfg_preload_o32_i;
    assign wt_start_o       = (state_q == ST_LAUNCH);
    assign act_start_o      = (state_q == ST_LAUNCH);
    assign wo_start_o       = (state_q == ST_LAUNCH);

    assign acc_slot_idx_o   = tok_cnt_q[SLOT_AW-1:0];
    assign lane_mask_o      = nt_last ? last_lane_mask_q : {NUM_LANES{1'b1}};
    assign mac_allow_o      = (state_q == ST_RUN) && !(k_last && !raw_o32_q && !drain_headroom_ok_i);

    wire trigger_drain_s0   = (state_q == ST_RUN) && mac_fire_i && k_last && !raw_o32_q;

    // Port B Drain Mux: 2-stage Rolling Drain (normal) vs 2-cyc/slot Paced O32 Drain (K-Split)
    wire o32_draining       = (state_q == ST_O32_DRAIN) && (o32_flush_q == 2'd2);
    assign tile_drain_req_o      = o32_draining ? !o32_phase_q             : dr_vld_s1b_q;
    assign tile_drain_slot_o     = o32_draining ? o32_slot_q[SLOT_AW-1:0]  : dr_slot_s1b_q;
    assign tile_clear_on_drain_o = o32_draining ? !o32_phase_q             : dr_vld_s1b_q;

    wire all_done = !dr_vld_s1a_q && !dr_vld_s1b_q && !wt_busy_i && !act_busy_i && !wo_busy_i;
    assign done_irq_o = (state_q == ST_WAIT_DONE) && all_done;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state_q          <= ST_IDLE;
            start_q          <= 1'b0;
            m_tokens_q       <= 5'd1;
            k_blocks_q       <= 16'd1;
            n_tiles_q        <= 16'd1;
            last_lane_mask_q <= {NUM_LANES{1'b1}};
            raw_o32_q        <= 1'b0;
            tok_cnt_q        <= 5'd0;
            k_cnt_q          <= 16'd0;
            nt_cnt_q         <= 16'd0;
            dr_vld_s1a_q     <= 1'b0;
            dr_vld_s1b_q     <= 1'b0;
            dr_slot_s1a_q    <= '0;
            dr_slot_s1b_q    <= '0;
            o32_flush_q      <= 2'd0;
            o32_slot_q       <= 5'd0;
            o32_phase_q      <= 1'b0;
        end else begin
            start_q <= start_i;

            dr_vld_s1a_q  <= trigger_drain_s0;
            dr_slot_s1a_q <= tok_cnt_q[SLOT_AW-1:0];
            dr_vld_s1b_q  <= dr_vld_s1a_q;
            dr_slot_s1b_q <= dr_slot_s1a_q;

            case (state_q)
                ST_IDLE: begin
                    if (start_pulse) begin
                        m_tokens_q       <= m_eff;
                        k_blocks_q       <= k_eff;
                        n_tiles_q        <= n_eff;
                        last_lane_mask_q <= (cfg_last_lane_mask_i == '0) ? {NUM_LANES{1'b1}}
                                                                         : cfg_last_lane_mask_i;
                        raw_o32_q        <= cfg_raw_o32_out_i;
                        tok_cnt_q        <= 5'd0;
                        k_cnt_q          <= 16'd0;
                        nt_cnt_q         <= 16'd0;
                        o32_flush_q      <= 2'd0;
                        o32_slot_q       <= 5'd0;
                        state_q          <= cfg_preload_o32_i ? ST_PRELOAD : ST_LAUNCH;
                    end
                end

                ST_PRELOAD: begin
                    if (rd_done_i) begin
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
                                    state_q     <= raw_o32_q ? ST_O32_DRAIN : ST_WAIT_DONE;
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
                        // Cycle 0 of slot: drain_req fired into acc_buffer -> wait 1 cyc for 2x256b split
                        o32_phase_q <= 1'b1;
                    end else begin
                        // Cycle 1 of slot: advance to next slot (or finish)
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
                        state_q <= ST_IDLE;
                    end
                end

                default: state_q <= ST_IDLE;
            endcase
        end
    end

endmodule
