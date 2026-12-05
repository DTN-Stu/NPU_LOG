`timescale 1ns/10ps

module tb_quantizer_saif;
    localparam int BLOCK_SIZE   = 16;
    localparam int PACKET_WIDTH = 72;
    localparam int WARMUP       = 64;
    localparam int CAPTURE      = 4000;
    localparam int TRACE_LEN    = 4096;

    logic clk = 1'b0;
    always #1 clk = ~clk;

    logic reset_n;
    logic [BLOCK_SIZE-1:0][15:0] fp16_in;
    logic                        in_valid;
    logic                        in_ready;
    logic [PACKET_WIDTH-1:0]     packed_vec;
    logic                        out_valid;
    logic                        out_ready;

`ifdef DUT_NVFP4Q
    nvfp4_dyn_quantizer dut (
        .clk        (clk),
        .reset_n    (reset_n),
        .fp16_in    (fp16_in),
        .in_valid   (in_valid),
        .in_ready   (in_ready),
        .packed_vec (packed_vec),
        .out_valid  (out_valid),
        .out_ready  (out_ready)
    );
`else
    log_quantizer dut (
        .clk        (clk),
        .reset_n    (reset_n),
        .fp16_in    (fp16_in),
        .in_valid   (in_valid),
        .in_ready   (in_ready),
        .packed_vec (packed_vec),
        .out_valid  (out_valid),
        .out_ready  (out_ready)
    );
`endif

    logic [255:0] act_mem [TRACE_LEN];

    initial begin
        $readmemh("stim_fp16_act.hex", act_mem);
        reset_n   = 1'b0;
        fp16_in   = '0;
        in_valid  = 1'b0;
        out_ready = 1'b1;

        repeat (4) @(posedge clk);
        reset_n = 1'b1;

        for (int c = 0; c < WARMUP; c++) begin
            @(negedge clk);
            in_valid = 1'b1;
            fp16_in  = act_mem[c % TRACE_LEN];
        end

`ifdef DUMP_SAIF
        $set_toggle_region(tb_quantizer_saif.dut);
        $toggle_start;
`endif
        for (int c = 0; c < CAPTURE; c++) begin
            @(negedge clk);
            in_valid = 1'b1;
            fp16_in  = act_mem[c % TRACE_LEN];
        end
`ifdef DUMP_SAIF
        $toggle_stop;
        $toggle_report("quant_dut.saif", 1.0e-9, "tb_quantizer_saif.dut");
`endif
        $display("[tb_quantizer_saif] Completed %0d cycles cleanly.", CAPTURE);
        $finish;
    end

endmodule
