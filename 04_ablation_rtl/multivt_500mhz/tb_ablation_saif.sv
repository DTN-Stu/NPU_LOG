// =============================================================================
// Module: tb_ablation_saif.sv
// Description: 500 MHz (2ns clock) SAIF power & activity testbench for Stage 1:
//   Select DUT:
//     +define+DUT_CFG1  : cfg1_mxfp4_g16_fp32_ff     (C1, PKT_W=72)
//     +define+DUT_CFG2  : cfg2_nvfp4_fp32_ff         (C2, PKT_W=72)
//     +define+DUT_CFG6  : cfg6_log8_fp32_ff          (C3, PKT_W=72)
//     +define+DUT_CFG4  : cfg4_log8_int32_lazy_ff    (C4, PKT_W=72)
//     +define+DUT_CFG5  : cfg5_log8_int32_lazy_latch (C5, PKT_W=72)
//     +define+DUT_FP8   : cfg_fp8_e4m3_fp32_ff       (FP8, PKT_W=128)
//     +define+DUT_FP16  : cfg_fp16_fp32_ff           (FP16, PKT_W=256)
//   Select Stimulus Mode:
//     +define+STIM_LLM_HEX : stim_act.hex, stim_wt.hex via $readmemh
//     +define+STIM_UNIFORM : Uniform-random bits
// =============================================================================
`timescale 1ns/10ps

module tb_ablation_saif;
    localparam int NUM_LANES = 16;
    localparam int ACC_DEPTH = 16;
`ifdef DUT_FP8
    localparam int PKT_W     = 128;
`elsif DUT_FP16
    localparam int PKT_W     = 256;
`else
    localparam int PKT_W     = 72;
`endif
    localparam int WARMUP    = 64;
    localparam int CAPTURE   = 4000;
    localparam int TRACE_LEN = 4096;

    logic clk = 1'b0;
    logic reset_n;

    logic [NUM_LANES-1:0]              lane_valid_in;
    logic [$clog2(ACC_DEPTH)-1:0]      lane_acc_idx;
    logic [PKT_W-1:0]                    act_broadcast;
    logic [NUM_LANES-1:0][PKT_W-1:0]   wt_in;
    logic                                tile_drain_req;
    logic [$clog2(ACC_DEPTH)-1:0]      tile_drain_acc_idx;
    logic                                tile_clear_on_drain;

`ifdef DUT_CFG1
    logic [NUM_LANES-1:0][31:0] out_vec;
    logic                       out_valid;
    cfg1_mxfp4_g16_fp32_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp32_vec        (out_vec),
        .out_valid           (out_valid)
    );
`elsif DUT_CFG2
    logic [NUM_LANES-1:0][31:0] out_vec;
    logic                       out_valid;
    cfg2_nvfp4_fp32_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp32_vec        (out_vec),
        .out_valid           (out_valid)
    );
`elsif DUT_CFG4
    logic [NUM_LANES-1:0][15:0] out_vec;
    logic                       out_valid;
    cfg4_log8_int32_lazy_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp16_vec        (out_vec),
        .out_valid           (out_valid)
    );
`elsif DUT_CFG5
    logic [NUM_LANES-1:0][15:0] out_vec;
    logic                       out_valid;
    cfg5_log8_int32_lazy_latch dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp16_vec        (out_vec),
        .out_valid           (out_valid)
    );
`elsif DUT_FP8
    logic [NUM_LANES-1:0][31:0] out_vec;
    logic                       out_valid;
    cfg_fp8_e4m3_fp32_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp32_vec        (out_vec),
        .out_valid           (out_valid)
    );
`elsif DUT_FP16
    logic [NUM_LANES-1:0][31:0] out_vec;
    logic                       out_valid;
    cfg_fp16_fp32_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp32_vec        (out_vec),
        .out_valid           (out_valid)
    );
`else
    // DUT_CFG6 (C3: Log8 + dot_product_16 + 3-term CSD + FP32 + FF)
    logic [NUM_LANES-1:0][31:0] out_vec;
    logic                       out_valid;
    cfg6_log8_fp32_ff dut (
        .clk                 (clk),
        .reset_n             (reset_n),
        .lane_valid_in       (lane_valid_in),
        .lane_acc_idx        (lane_acc_idx),
        .act_broadcast       (act_broadcast),
        .wt_in               (wt_in),
        .tile_drain_req      (tile_drain_req),
        .tile_drain_acc_idx  (tile_drain_acc_idx),
        .tile_clear_on_drain (tile_clear_on_drain),
        .out_fp32_vec        (out_vec),
        .out_valid           (out_valid)
    );
`endif

    logic [PKT_W-1:0] act_trace_mem [TRACE_LEN];
    logic [PKT_W-1:0] wt_trace_mem  [TRACE_LEN * NUM_LANES];

    // 2 ns clock -> 500 MHz
    always #1 clk = ~clk;

    function automatic logic [PKT_W-1:0] rand_uniform_pkt();
        logic [PKT_W-1:0] v;
        for (int w = 0; w < (PKT_W + 31) / 32; w++) begin
            logic [31:0] r;
            r = $urandom;
            for (int b = 0; b < 32; b++) begin
                if (w*32 + b < PKT_W) v[w*32 + b] = r[b];
            end
        end
        return v;
    endfunction

    task automatic drive_stimulus(input int cyc);
        int idx;
        idx = cyc % TRACE_LEN;
        lane_valid_in = 16'hFFFF;
        lane_acc_idx  = cyc[3:0];

`ifdef STIM_LLM_HEX
        act_broadcast = act_trace_mem[idx];
        for (int l = 0; l < NUM_LANES; l++) begin
            wt_in[l] = wt_trace_mem[idx * NUM_LANES + l];
        end
`else
        act_broadcast = rand_uniform_pkt();
        for (int l = 0; l < NUM_LANES; l++) begin
            wt_in[l] = rand_uniform_pkt();
        end
`endif

        tile_drain_req      = (cyc % 16 == 15);
        tile_drain_acc_idx  = (cyc >> 4) & 4'hF;
        tile_clear_on_drain = 1'b1;
    endtask

    initial begin
`ifdef STIM_LLM_HEX
        $readmemh("stim_act.hex", act_trace_mem);
        $readmemh("stim_wt.hex",  wt_trace_mem);
`endif
        reset_n             = 1'b0;
        lane_valid_in       = '0;
        lane_acc_idx        = '0;
        act_broadcast       = '0;
        wt_in               = '0;
        tile_drain_req      = 1'b0;
        tile_drain_acc_idx  = '0;
        tile_clear_on_drain = 1'b0;

        repeat (4) @(posedge clk);
        reset_n = 1'b1;

        for (int c = 0; c < WARMUP; c++) begin
            @(negedge clk);
            drive_stimulus(c);
        end

`ifdef DUMP_SAIF
        $set_toggle_region(tb_ablation_saif.dut);
        $toggle_start;
`endif
        for (int c = 0; c < CAPTURE; c++) begin
            @(negedge clk);
            drive_stimulus(c);
        end
`ifdef DUMP_SAIF
        $toggle_stop;
        $toggle_report("ablation_dut.saif", 1.0e-9, "tb_ablation_saif.dut");
`endif
        $display("[tb_ablation_saif] Completed %0d capture cycles cleanly.", CAPTURE);
        $finish;
    end

endmodule
