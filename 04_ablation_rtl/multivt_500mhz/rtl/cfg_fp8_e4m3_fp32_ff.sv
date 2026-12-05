`timescale 1ns/1ps

// =============================================================================
// Config FP8: Iso-256-MAC FP8 (E4M3) + FP32 Accumulator + FF
//   - 16 Lanes x 16 Elements = 256 MACs/cycle
//   - Stage 1: 16x E4M3 4bx4b mult + parallel max-exp + align-to-max + 16-in sum -> Reg
//   - Stage 2: In-loop FP32 Norm/Add (fp32_norm_add_2in) + 16-slot FF Acc
// =============================================================================
module fp8_e4m3_mul16 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic [15:0][7:0]   a_vec,
    input  logic [15:0][7:0]   b_vec,
    output logic [4:0]         out_max_exp,
    output logic signed [20:0] out_dot_sum
);

    logic [15:0]       p_zero, p_sign;
    logic [15:0][4:0]  p_exp;
    logic [15:0][7:0]  p_mant;

    always_comb begin
        for (int e = 0; e < 16; e++) begin
            logic [7:0] a, b;
            logic       az, bz;
            logic [3:0] ae, be, afm, bfm;
            a = a_vec[e];
            b = b_vec[e];
            az = (a[6:0] == 7'd0);
            bz = (b[6:0] == 7'd0);
            p_zero[e] = az | bz;
            p_sign[e] = a[7] ^ b[7];
            ae = (a[6:3] == 4'd0) ? 4'd1 : a[6:3];
            be = (b[6:3] == 4'd0) ? 4'd1 : b[6:3];
            p_exp[e]  = p_zero[e] ? 5'd0 : ({1'b0, ae} + {1'b0, be});
            afm = {(a[6:3] != 4'd0), a[2:0]};
            bfm = {(b[6:3] != 4'd0), b[2:0]};
            p_mant[e] = p_zero[e] ? 8'd0 : (afm * bfm);
        end
    end

    // 4-level max-exponent reduction tree
    logic [7:0][4:0] max_l1;
    logic [3:0][4:0] max_l2;
    logic [1:0][4:0] max_l3;
    logic [4:0]      max_exp_pre;

    always_comb begin
        for (int k = 0; k < 8; k++) max_l1[k] = (p_exp[2*k]  > p_exp[2*k+1])  ? p_exp[2*k]  : p_exp[2*k+1];
        for (int k = 0; k < 4; k++) max_l2[k] = (max_l1[2*k] > max_l1[2*k+1]) ? max_l1[2*k] : max_l1[2*k+1];
        for (int k = 0; k < 2; k++) max_l3[k] = (max_l2[2*k] > max_l2[2*k+1]) ? max_l2[2*k] : max_l2[2*k+1];
        max_exp_pre = (max_l3[0] > max_l3[1]) ? max_l3[0] : max_l3[1];
    end

    // Align 16 products to max_exp (Q14, 17-bit signed)
    logic signed [15:0][16:0] aligned_s;
    always_comb begin
        for (int e = 0; e < 16; e++) begin
            logic [4:0]  sh;
            logic [15:0] al_u;
            sh = max_exp_pre - p_exp[e];
            if (p_zero[e] || (sh >= 5'd16)) al_u = 16'd0;
            else                            al_u = {p_mant[e], 8'd0} >> sh[3:0];
            aligned_s[e] = p_sign[e] ? -$signed({1'b0, al_u}) : $signed({1'b0, al_u});
        end
    end

    // 4-level balanced signed adder tree -> 21-bit signed dot_sum
    logic signed [7:0][17:0] sum_l1;
    logic signed [3:0][18:0] sum_l2;
    logic signed [1:0][19:0] sum_l3;
    logic signed [20:0]      dot_sum_pre;

    always_comb begin
        for (int k = 0; k < 8; k++) sum_l1[k] = 18'(aligned_s[2*k]) + 18'(aligned_s[2*k+1]);
        for (int k = 0; k < 4; k++) sum_l2[k] = 19'(sum_l1[2*k])    + 19'(sum_l1[2*k+1]);
        for (int k = 0; k < 2; k++) sum_l3[k] = 20'(sum_l2[2*k])    + 20'(sum_l2[2*k+1]);
        dot_sum_pre = 21'(sum_l3[0]) + 21'(sum_l3[1]);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_max_exp <= 5'd0;
            out_dot_sum <= 21'sd0;
        end else begin
            out_max_exp <= max_exp_pre;
            out_dot_sum <= dot_sum_pre;
        end
    end

endmodule


module cfg_fp8_e4m3_fp32_ff #(
    parameter int NUM_LANES_P = 16,
    parameter int ACC_DEPTH_P = 16,
    parameter int PKT_W       = 128
)(
    input  logic                                clk,
    input  logic                                reset_n,

    input  logic [NUM_LANES_P-1:0]              lane_valid_in,
    input  logic [$clog2(ACC_DEPTH_P)-1:0]      lane_acc_idx,
    input  logic [PKT_W-1:0]                    act_broadcast, // 16 x E4M3
    input  logic [NUM_LANES_P-1:0][PKT_W-1:0]   wt_in,

    input  logic                                tile_drain_req,
    input  logic [$clog2(ACC_DEPTH_P)-1:0]      tile_drain_acc_idx,
    input  logic                                tile_clear_on_drain,

    output logic [NUM_LANES_P-1:0][31:0]        out_fp32_vec,
    output logic                                out_valid
);

    localparam int SLOT_AW = $clog2(ACC_DEPTH_P);
    localparam int TOTAL_W = NUM_LANES_P * 32;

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

    logic [TOTAL_W-1:0]     wdata, rdata1, rdata2;
    logic [ACC_DEPTH_P-1:0] slot_cleared;

    logic [15:0][7:0] act_elems;
    genvar e, i;
    generate
        for (e = 0; e < 16; e++) begin : GEN_ACT_UNPACK
            assign act_elems[e] = act_broadcast[e*8 +: 8];
        end
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_LANE
            logic [15:0][7:0]   wt_elems;
            logic [4:0]         mul_max_exp;
            logic signed [20:0] mul_dot_sum;

            for (e = 0; e < 16; e++) begin : GEN_WT_UNPACK
                assign wt_elems[e] = wt_in[i][e*8 +: 8];
            end

            fp8_e4m3_mul16 u_fp8_mul16 (
                .clk         (clk),
                .rst_n       (reset_n),
                .a_vec       (act_elems),
                .b_vec       (wt_elems),
                .out_max_exp (mul_max_exp),
                .out_dot_sum (mul_dot_sum)
            );

            wire        p_sign = mul_dot_sum[20];
            wire [20:0] p_mag  = p_sign ? 21'(-mul_dot_sum) : 21'(mul_dot_sum);
            wire [31:0] acc_old = slot_cleared[lane_acc_idx_q1] ? 32'd0 : rdata1[i*32 +: 32];
            logic [31:0] acc_new;

            // val = p_mag * 2^(-14) * 2^(max_exp - 14); FP32 exp = 127 + max_exp - 28 + lead_idx
            fp32_norm_add_2in #(
                .MAG_W           (21),
                .EXP_IN_W        (9),
                .EXP_BIAS_OFFSET (99)
            ) u_fp32_acc (
                .prod_sign_i    (p_sign),
                .prod_mag_i     (p_mag),
                .prod_exp_i     ({4'd0, mul_max_exp}),
                .acc_old_fp32_i (acc_old),
                .acc_new_fp32_o (acc_new)
            );

            assign wdata[i*32 +: 32] = lane_valid_q1[i] ? acc_new : acc_old;
        end
    endgenerate

    latch_array #(
        .DEPTH        (ACC_DEPTH_P),
        .DW           (TOTAL_W),
        .USE_FF       (1'b1),
        .FF_ASYNC_RST (1'b0)
    ) u_ff_acc (
        .clk     (clk),
        .reset_n (reset_n),
        .waddr   (lane_acc_idx_q1),
        .wdata   (wdata),
        .wen     (|lane_valid_q1),
        .ren1    (|lane_valid_q1),
        .ren2    (tile_drain_req),
        .raddr1  (lane_acc_idx_q1),
        .raddr2  (tile_drain_acc_idx),
        .rdata1  (rdata1),
        .rdata2  (rdata2)
    );

    always_ff @(posedge clk or negedge reset_n) begin
        if (!reset_n) begin
            slot_cleared <= {ACC_DEPTH_P{1'b1}};
            out_fp32_vec <= '0;
            out_valid    <= 1'b0;
        end else begin
            if (|lane_valid_q1) slot_cleared[lane_acc_idx_q1] <= 1'b0;
            if (tile_drain_req && tile_clear_on_drain) slot_cleared[tile_drain_acc_idx] <= 1'b1;

            out_valid <= tile_drain_req;
            if (tile_drain_req) begin
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    out_fp32_vec[l] <= slot_cleared[tile_drain_acc_idx] ? 32'd0 : rdata2[l*32 +: 32];
                end
            end
        end
    end

endmodule
