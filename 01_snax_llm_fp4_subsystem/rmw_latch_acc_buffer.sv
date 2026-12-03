// =============================================================================
// Module: rmw_latch_acc_buffer.sv
// Description: 1W2R D-Latch Accumulator Buffer with:
//   - Split 16b+16b MSB Sign-Extension Gating (bit-exact, -43.8% latch toggles)
//   - Per-lane write enable (supports border masking & e_P underflow skip)
//   - Virtual Clear Mask + Port A/B Read Gating (no redundant read on 1st cycle)
//   - 512b Pre-load Mux for TCDM-Tiled FlashAttention (O_32b reload, kv_blk > 0)
//   - Non-blocking Port B Rolling Drain with per-lane same-slot bypass
// =============================================================================
`timescale 1ns/1ps
`include "pe_defines.svh"

module rmw_latch_acc_buffer #(
    parameter int NUM_LANES_P = NUM_LANES,
    parameter int ACC_DEPTH_P = ACCUMULATOR_DEPTH,
    parameter bit ACC_USE_FF  = 1'b0,
    localparam int SLOT_AW    = $clog2(ACC_DEPTH_P),
    localparam int TOTAL_W    = NUM_LANES_P * 32,
    localparam int NUM_ICG_P  = NUM_LANES_P * 2   // 2 x 16b groups per 32b lane
)(
    input  logic                                clk,
    input  logic                                reset_n,

    // Port A: Stage-2 RMW from log8_fp4_mac_array
    input  logic [NUM_LANES_P-1:0]              lane_valid_q1_i,
    input  logic [SLOT_AW-1:0]                  acc_addr_q1_i,
    input  logic [TOTAL_W-1:0]                  acc_wdata_i,
    output logic signed [NUM_LANES_P-1:0][31:0] old_res_o,

    // Pre-load Mux: 512b O_32b reload from Shared 256b Read (kv_blk > 0)
    input  logic                                preload_valid_i,
    input  logic [SLOT_AW-1:0]                  preload_addr_i,
    input  logic [TOTAL_W-1:0]                  preload_wdata_i,

    // Port B: Non-blocking Rolling Drain
    input  logic                                tile_drain_req_i,
    input  logic [SLOT_AW-1:0]                  tile_drain_acc_idx_i,
    input  logic                                tile_clear_on_drain_i,
    output logic [TOTAL_W-1:0]                  raw_drained_word_o,
    output logic                                raw_drained_valid_o
);

    wire any_lane_valid_q1 = |lane_valid_q1_i;

    // -------------------------------------------------------------------------
    // 1. Write Mux (Pre-load vs MAC Stage-2) & Split 16b+16b Sign-Ext Detector
    // -------------------------------------------------------------------------
    logic [SLOT_AW-1:0]     wr_addr;
    logic [TOTAL_W-1:0]     wr_data;
    logic [NUM_LANES_P-1:0] wr_lane_en;
    logic [NUM_LANES_P-1:0] wr_is_sext;
    logic [NUM_ICG_P-1:0]   wen_grp;

    assign wr_addr    = preload_valid_i ? preload_addr_i      : acc_addr_q1_i;
    assign wr_data    = preload_valid_i ? preload_wdata_i     : acc_wdata_i;
    assign wr_lane_en = preload_valid_i ? {NUM_LANES_P{1'b1}} : lane_valid_q1_i;

    genvar i;
    generate
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_SPLIT_GATE
            wire [15:0] w_lo = wr_data[i*32      +: 16];
            wire [15:0] w_hi = wr_data[i*32 + 16 +: 16];

            // True when upper 16 bits are pure sign-extension of bit[15] (|val| < 0.5 in Q16.16)
            assign wr_is_sext[i] = (w_hi == {16{w_lo[15]}});

            // Group 2*i   = Lower 16b [15:0]  -> enabled whenever lane writes
            // Group 2*i+1 = Upper 16b [31:16] -> GATED OFF when wr_is_sext[i] == 1
            assign wen_grp[2*i]     = wr_lane_en[i];
            assign wen_grp[2*i + 1] = wr_lane_en[i] & ~wr_is_sext[i];
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 2. 1W2R Clock-Gated D-Latch Array (ICG_GROUP = 16)
    // -------------------------------------------------------------------------
    logic [TOTAL_W-1:0]                     rdata1, rdata2;
    logic [ACC_DEPTH_P-1:0]                 slot_cleared;
    logic [ACC_DEPTH_P-1:0][NUM_LANES_P-1:0] hi_is_sext; // 16x16 = 256 FFs (32 B)

    // Port A read gating: skip reading array when slot is virtually cleared
    wire port_a_ren1 = any_lane_valid_q1 & ~slot_cleared[acc_addr_q1_i];
    // Port B read gating: skip reading array when draining a cleared slot
    wire port_b_ren2 = tile_drain_req_i  & ~slot_cleared[tile_drain_acc_idx_i];

    latch_array #(
        .DEPTH     (ACC_DEPTH_P),
        .DW        (TOTAL_W),
        .ICG_GROUP (16),
        .USE_FF    (ACC_USE_FF)
    ) u_latch_array (
        .clk     (clk),
        .reset_n (reset_n),
        .waddr   (wr_addr),
        .wdata   (wr_data),
        .wen_grp (wen_grp),
        .ren1    (port_a_ren1),
        .ren2    (port_b_ren2),
        .raddr1  (acc_addr_q1_i),
        .raddr2  (tile_drain_acc_idx_i),
        .rdata1  (rdata1),
        .rdata2  (rdata2)
    );

    // -------------------------------------------------------------------------
    // 3. Port A Read Reconstruction (Virtual Clear + Bit-Exact Sign-Extension)
    // -------------------------------------------------------------------------
    generate
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_OLD_RES
            wire [15:0] r1_lo = rdata1[i*32      +: 16];
            wire [15:0] r1_hi = hi_is_sext[acc_addr_q1_i][i]
                              ? {16{r1_lo[15]}}
                              : rdata1[i*32 + 16 +: 16];

            assign old_res_o[i] = slot_cleared[acc_addr_q1_i]
                                ? 32'sd0
                                : signed'({r1_hi, r1_lo});
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 4. Virtual Clear Mask & `hi_is_sext` Flag Update
    // -------------------------------------------------------------------------
    always_ff @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            slot_cleared <= '1;
            hi_is_sext   <= '1;
        end else begin
            if (preload_valid_i) begin
                slot_cleared[preload_addr_i] <= 1'b0;
                hi_is_sext[preload_addr_i]   <= wr_is_sext;
            end else if (any_lane_valid_q1) begin
                slot_cleared[acc_addr_q1_i] <= 1'b0;
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    if (lane_valid_q1_i[l]) begin
                        hi_is_sext[acc_addr_q1_i][l] <= wr_is_sext[l];
                    end
                end
            end

            if (tile_drain_req_i && tile_clear_on_drain_i) begin
                slot_cleared[tile_drain_acc_idx_i] <= 1'b1;
                hi_is_sext[tile_drain_acc_idx_i]   <= '1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 5. Port B Rolling Drain (Per-Lane Same-Slot Bypass + Sign-Ext Rebuild)
    // -------------------------------------------------------------------------
    logic [TOTAL_W-1:0] drain_word_comb;
    always_comb begin
        logic [15:0] r2_lo, r2_hi;
        for (int l = 0; l < NUM_LANES_P; l++) begin
            r2_lo = rdata2[l*32 +: 16];
            r2_hi = hi_is_sext[tile_drain_acc_idx_i][l]
                  ? {16{r2_lo[15]}}
                  : rdata2[l*32 + 16 +: 16];

            if (preload_valid_i && (tile_drain_acc_idx_i == preload_addr_i)) begin
                drain_word_comb[l*32 +: 32] = preload_wdata_i[l*32 +: 32];
            end else if (lane_valid_q1_i[l] && (tile_drain_acc_idx_i == acc_addr_q1_i)) begin
                drain_word_comb[l*32 +: 32] = acc_wdata_i[l*32 +: 32];
            end else if (slot_cleared[tile_drain_acc_idx_i]) begin
                drain_word_comb[l*32 +: 32] = 32'd0;
            end else begin
                drain_word_comb[l*32 +: 32] = {r2_hi, r2_lo};
            end
        end
    end

    always_ff @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            raw_drained_valid_o <= 1'b0;
            raw_drained_word_o  <= '0;
        end else begin
            raw_drained_valid_o <= tile_drain_req_i;
            if (tile_drain_req_i) begin
                raw_drained_word_o <= drain_word_comb;
            end
        end
    end

endmodule
