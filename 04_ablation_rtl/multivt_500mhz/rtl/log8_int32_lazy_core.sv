`timescale 1ns/1ps

// =============================================================================
// Module: log8_int32_lazy_core
// Description: Log8-FP4 (dot_product_16 + 3-term CSD) + INT32 Lazy Accumulator:
//   - ACC_USE_FF = 1 (C4): Flip-Flop accumulator (latch_array USE_FF=1)
//   - ACC_USE_FF = 0 (C5): Split-MSB 16-bit ICG D-Latch (latch_array_grp USE_FF=0)
// =============================================================================
module log8_int32_lazy_core #(
    parameter int NUM_LANES_P = 16,
    parameter int ACC_DEPTH_P = 16,
    parameter int PKT_W       = 72,
    parameter int FRAC_BITS   = 16,
    parameter bit ACC_USE_FF  = 1'b0
)(
    input  logic                                clk,
    input  logic                                reset_n,

    input  logic [NUM_LANES_P-1:0]              lane_valid_in,
    input  logic [$clog2(ACC_DEPTH_P)-1:0]      lane_acc_idx,
    input  logic [PKT_W-1:0]                    act_broadcast,
    input  logic [NUM_LANES_P-1:0][PKT_W-1:0]   wt_in,

    input  logic                                tile_drain_req,
    input  logic [$clog2(ACC_DEPTH_P)-1:0]      tile_drain_acc_idx,
    input  logic                                tile_clear_on_drain,

    output logic [NUM_LANES_P-1:0][15:0]        out_fp16_vec,
    output logic                                out_valid
);

    localparam int SLOT_AW   = $clog2(ACC_DEPTH_P);
    localparam int TOTAL_W   = NUM_LANES_P * 32;
    localparam int NUM_ICG_P = NUM_LANES_P * 2;

    // Delay control signals 1 cycle to align with LOG8_MUL's output register
    logic [NUM_LANES_P-1:0] lane_valid_q1;
    logic [SLOT_AW-1:0]     lane_acc_idx_q1;

    always_ff @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            lane_valid_q1   <= '0;
            lane_acc_idx_q1 <= '0;
        end else begin
            lane_valid_q1   <= lane_valid_in;
            lane_acc_idx_q1 <= lane_acc_idx;
        end
    end

    wire any_lane_valid_q1 = |lane_valid_q1;

    // -------------------------------------------------------------------------
    // Stage 1 (LOG8_MUL) + Stage 2 (Shifter + INT32 Sat Add)
    // -------------------------------------------------------------------------
    logic [TOTAL_W-1:0]                      wdata, rdata1, rdata2;
    logic [ACC_DEPTH_P-1:0]                  slot_cleared;
    logic [ACC_DEPTH_P-1:0][NUM_LANES_P-1:0] lane_cleared;
    logic [ACC_DEPTH_P-1:0][NUM_LANES_P-1:0] hi_is_sext;
    logic [NUM_LANES_P-1:0]                  wr_is_sext;
    logic [NUM_ICG_P-1:0]                    wen_grp;

    genvar i;
    generate
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_LANE
            logic signed [5:0]  mul_out_q;
            logic signed [18:0] mul_out_scaled_prod;
            logic signed [31:0] aligned_prod_32;
            logic signed [31:0] acc_old;
            logic signed [31:0] acc_new;

            logic [15:0][3:0] act_elems, wt_elems;
            for (genvar e = 0; e < 16; e++) begin : GEN_UNPACK
                assign act_elems[e] = act_broadcast[e*4 +: 4];
                assign wt_elems[e]  = wt_in[i][e*4 +: 4];
            end

            LOG8_MUL #(
                .group_size (16)
            ) u_log8_mul (
                .clk             (clk),
                .rst_n           (reset_n),
                .log8_a_scale    (signed'(act_broadcast[71:64])),
                .log8_a_elem     (act_elems),
                .log8_b_scale    (signed'(wt_in[i][71:64])),
                .log8_b_elem     (wt_elems),
                .out_q           (mul_out_q),
                .out_scaled_prod (mul_out_scaled_prod)
            );

            bidirectional_shifter #(
                .FRAC_BITS (FRAC_BITS)
            ) u_bidirectional_shifter (
                .scaled_prod     (mul_out_scaled_prod),
                .q               (mul_out_q),
                .aligned_prod_32 (aligned_prod_32)
            );

            if (ACC_USE_FF) begin : GEN_OLD_FF
                assign acc_old = slot_cleared[lane_acc_idx_q1]
                                 ? 32'sd0
                                 : signed'(rdata1[i*32 +: 32]);
            end else begin : GEN_OLD_LATCH_GRP
                wire [15:0] r1_lo = rdata1[i*32 +: 16];
                wire [15:0] r1_hi = hi_is_sext[lane_acc_idx_q1][i]
                                    ? {16{r1_lo[15]}}
                                    : rdata1[i*32 + 16 +: 16];
                assign acc_old = lane_cleared[lane_acc_idx_q1][i]
                                 ? 32'sd0
                                 : signed'({r1_hi, r1_lo});
            end

            accum_adder u_accum_adder (
                .a   (acc_old),
                .b   (aligned_prod_32),
                .sum (acc_new)
            );

            assign wdata[i*32 +: 32] = lane_valid_q1[i] ? unsigned'(acc_new) : unsigned'(acc_old);

            wire [15:0] w_lo = wdata[i*32      +: 16];
            wire [15:0] w_hi = wdata[i*32 + 16 +: 16];
            assign wr_is_sext[i]    = (w_hi == {16{w_lo[15]}});
            assign wen_grp[2*i]     = lane_valid_q1[i];
            assign wen_grp[2*i + 1] = lane_valid_q1[i] & ~wr_is_sext[i];
        end
    endgenerate

    generate
        if (ACC_USE_FF) begin : GEN_ACC_FF
            latch_array #(
                .DEPTH        (ACC_DEPTH_P),
                .DW           (TOTAL_W),
                .USE_FF       (1'b1),
                .FF_ASYNC_RST (1'b0)
            ) u_acc (
                .clk     (clk),
                .reset_n (reset_n),
                .waddr   (lane_acc_idx_q1),
                .wdata   (wdata),
                .wen     (any_lane_valid_q1),
                .ren1    (any_lane_valid_q1),
                .ren2    (tile_drain_req),
                .raddr1  (lane_acc_idx_q1),
                .raddr2  (tile_drain_acc_idx),
                .rdata1  (rdata1),
                .rdata2  (rdata2)
            );
        end else begin : GEN_ACC_LATCH_GRP
            wire port_a_ren1 = |(lane_valid_q1 & ~lane_cleared[lane_acc_idx_q1]);
            wire port_b_ren2 = tile_drain_req & ~(&lane_cleared[tile_drain_acc_idx]);

            latch_array_grp #(
                .DEPTH     (ACC_DEPTH_P),
                .DW        (TOTAL_W),
                .ICG_GROUP (16),
                .USE_FF    (1'b0)
            ) u_acc (
                .clk     (clk),
                .reset_n (reset_n),
                .waddr   (lane_acc_idx_q1),
                .wdata   (wdata),
                .wen_grp (wen_grp),
                .ren1    (port_a_ren1),
                .ren2    (port_b_ren2),
                .raddr1  (lane_acc_idx_q1),
                .raddr2  (tile_drain_acc_idx),
                .rdata1  (rdata1),
                .rdata2  (rdata2)
            );
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Operand-Isolated Lazy FP16 Drain Normalizer (Port B)
    // -------------------------------------------------------------------------
    logic [TOTAL_W-1:0]           drain_word_comb;
    logic [NUM_LANES_P-1:0][15:0] drain_fp16_comb;

    always_comb begin
        for (int l = 0; l < NUM_LANES_P; l++) begin
            if (lane_valid_q1[l] && (tile_drain_acc_idx == lane_acc_idx_q1)) begin
                drain_word_comb[l*32 +: 32] = wdata[l*32 +: 32];
            end else if (ACC_USE_FF ? slot_cleared[tile_drain_acc_idx] : lane_cleared[tile_drain_acc_idx][l]) begin
                drain_word_comb[l*32 +: 32] = 32'd0;
            end else if (ACC_USE_FF) begin
                drain_word_comb[l*32 +: 32] = rdata2[l*32 +: 32];
            end else begin
                logic [15:0] r2_lo, r2_hi;
                r2_lo = rdata2[l*32 +: 16];
                r2_hi = hi_is_sext[tile_drain_acc_idx][l]
                        ? {16{r2_lo[15]}}
                        : rdata2[l*32 + 16 +: 16];
                drain_word_comb[l*32 +: 32] = {r2_hi, r2_lo};
            end
        end
    end

    generate
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_DRAIN_NORM
            wire signed [31:0] norm_in_isolated = tile_drain_req
                                                ? signed'(drain_word_comb[i*32 +: 32])
                                                : 32'sd0;
            logscale_lazy_drain_norm #(
                .FRAC_BITS (FRAC_BITS)
            ) u_drain_norm (
                .norm_in  (norm_in_isolated),
                .fp16_out (drain_fp16_comb[i])
            );
        end
    endgenerate

    always_ff @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            slot_cleared <= {ACC_DEPTH_P{1'b1}};
            lane_cleared <= '1;
            hi_is_sext   <= '1;
            out_fp16_vec <= '0;
            out_valid    <= 1'b0;
        end else begin
            if (any_lane_valid_q1) begin
                slot_cleared[lane_acc_idx_q1] <= 1'b0;
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    if (lane_valid_q1[l]) begin
                        lane_cleared[lane_acc_idx_q1][l] <= 1'b0;
                        hi_is_sext[lane_acc_idx_q1][l]   <= wr_is_sext[l];
                    end
                end
            end
            if (tile_drain_req && tile_clear_on_drain) begin
                slot_cleared[tile_drain_acc_idx] <= 1'b1;
                lane_cleared[tile_drain_acc_idx] <= '1;
                hi_is_sext[tile_drain_acc_idx]   <= '1;
            end

            out_valid <= tile_drain_req;
            if (tile_drain_req) begin
                out_fp16_vec <= drain_fp16_comb;
            end
        end
    end

endmodule
