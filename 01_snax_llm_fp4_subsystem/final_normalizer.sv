`timescale 1ns/1ps

// =============================================================================
// Module: final_normalizer.sv (Refactored)
// Description: Lazy FP16 Drain Normalizer + Raw O_32b Bypass (512b -> 2x256b)
//   3 Modes (controlled by {raw_o32_bypass, bypass_inv_l}):
//     1. Attention Final Drain (raw=0, bypass=0): 16x Scale (1/l) -> Q16.16->FP16 (256b/cyc)
//     2. Standard GEMM Drain   (raw=0, bypass=1): Skip 1/l        -> Q16.16->FP16 (256b/cyc)
//     3. FlashAttn O_32b Save  (raw=1, bypass=x): Bypass 1/l & FP16, split 512b into
//        2 back-to-back 256b beats (Lanes 0..7 then Lanes 8..15) for TCDM writeback
//        (16 slots = 32 cycles, zero bubbles, +2 FFs overhead).
// =============================================================================
module final_normalizer #(
    parameter int NUM_LANES_P = 16,
    parameter int FRAC_BITS   = 16
)(
    input  logic                                clk,
    input  logic                                rst_n,

    input  logic                                drain_req,
    output logic                                drain_ready,    // 1 every cyc in FP16; 1 every 2 cyc in raw_o32
    input  logic                                bypass_inv_l,   // 1: GEMM (skip 1/l); 0: Attention final (mul 1/l)
    input  logic                                raw_o32_bypass, // 1: FlashAttn kv_blk<last (512b -> 2x256b raw)
    input  logic signed [NUM_LANES_P-1:0][31:0] accum_in,
    input  logic [15:0]                         inv_l_mant,     // Reciprocal mantissa (Q15)
    input  logic [4:0]                          inv_l_exp,      // Exponent from LZC

    output logic                                vec_valid,
    output logic [NUM_LANES_P-1:0][15:0]        vec_out,
    output logic [NUM_LANES_P*16-1:0]           vec_packed      // 256b FP16 OR 8x32b Raw O_32b half
);

    logic signed [NUM_LANES_P-1:0][31:0] norm_input;
    logic [NUM_LANES_P-1:0][15:0]        fp16_lanes;

    // Stage 1 Pipeline Registers (512b data + mode/valid)
    logic signed [NUM_LANES_P-1:0][31:0] s1_norm_data_q;
    logic                                s1_valid_q;
    logic                                s1_raw_o32_q;

    // Stage 2 Raw O_32b second-half pending flag
    logic                                raw_hi_pending_q;

    // Accept new 512b slot whenever Stage 1 is NOT holding an unsplit raw O_32b beat
    assign drain_ready = !(s1_valid_q && s1_raw_o32_q);
    wire   drain_fire  = drain_req && drain_ready;

    // Operand isolation: Stage 1 32x16 multipliers active ONLY on Attention final drain
    wire mult_active = drain_fire && !bypass_inv_l && !raw_o32_bypass;

    genvar i;
    generate
        for (i = 0; i < NUM_LANES_P; i++) begin : GEN_LANE_NORM
            // Stage 1 Multiplier: 32-bit signed * 16-bit unsigned (operand-isolated)
            wire signed [31:0] accum_gated    = mult_active ? accum_in[i] : 32'sd0;
            wire        [15:0] inv_mant_gated = mult_active ? inv_l_mant  : 16'd0;
            logic signed [47:0] raw_mult;
            logic signed [63:0] raw_mult_64;
            logic signed [63:0] scaled_wide;
            logic signed [31:0] scaled_div_l;

            always_comb begin
                raw_mult    = $signed(accum_gated) * $signed({1'b0, inv_mant_gated});
                raw_mult_64 = $signed(raw_mult);

                if (inv_l_exp <= 5'd29)
                    scaled_wide = raw_mult_64 >>> (5'd29 - inv_l_exp);
                else
                    scaled_wide = raw_mult_64 <<< (inv_l_exp - 5'd29);

                if (scaled_wide > 64'sd2147483647)
                    scaled_div_l = 32'sh7FFF_FFFF;
                else if (scaled_wide < -64'sd2147483648)
                    scaled_div_l = 32'sh8000_0000;
                else
                    scaled_div_l = scaled_wide[31:0];
            end

            assign norm_input[i] = (bypass_inv_l || raw_o32_bypass) ? accum_in[i] : scaled_div_l;

            // Stage 2: IEEE 754 FP16 Conversion (operand-isolated during raw_o32_bypass)
            wire signed [31:0] fp16_conv_in = (s1_valid_q && !s1_raw_o32_q) ? s1_norm_data_q[i] : 32'sd0;

            logscale_lazy_drain_norm #(
                .FRAC_BITS (FRAC_BITS)
            ) u_drain_norm (
                .norm_in  (fp16_conv_in),
                .fp16_out (fp16_lanes[i])
            );

            assign vec_packed[i*16 +: 16] = vec_out[i];
        end
    endgenerate

    // Pack Stage-1 512b raw accumulator into two 256b halves (matches o32_preload_rescaler)
    logic [255:0] raw_lo_256b, raw_hi_256b;
    always_comb begin
        for (int l = 0; l < 8; l++) begin
            raw_lo_256b[l*32 +: 32] = s1_norm_data_q[l];
            raw_hi_256b[l*32 +: 32] = s1_norm_data_q[l + 8];
        end
    end

    // Stage 1 Pipeline Register Update
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid_q     <= 1'b0;
            s1_raw_o32_q   <= 1'b0;
            s1_norm_data_q <= '0;
        end else begin
            s1_valid_q <= drain_fire;
            if (drain_fire) begin
                s1_raw_o32_q   <= raw_o32_bypass;
                s1_norm_data_q <= norm_input;
            end
        end
    end

    // Stage 2 Output Registers (FP16 256b OR 2-beat Raw O_32b 256b)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vec_valid        <= 1'b0;
            raw_hi_pending_q <= 1'b0;
            vec_out          <= '0;
        end else begin
            if (raw_hi_pending_q) begin
                // Beat 1 of Raw O_32b: emit Lanes 8..15 (while Stage 1 accepts next slot!)
                vec_valid        <= 1'b1;
                raw_hi_pending_q <= 1'b0;
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    vec_out[l] <= raw_hi_256b[l*16 +: 16];
                end
            end else if (s1_valid_q && s1_raw_o32_q) begin
                // Beat 0 of Raw O_32b: emit Lanes 0..7 and schedule Beat 1 next cycle
                vec_valid        <= 1'b1;
                raw_hi_pending_q <= 1'b1;
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    vec_out[l] <= raw_lo_256b[l*16 +: 16];
                end
            end else if (s1_valid_q) begin
                // Normal FP16 mode (GEMM or Attention final drain)
                vec_valid <= 1'b1;
                for (int l = 0; l < NUM_LANES_P; l++) begin
                    vec_out[l] <= fp16_lanes[l];
                end
            end else begin
                vec_valid <= 1'b0;
            end
        end
    end

endmodule
