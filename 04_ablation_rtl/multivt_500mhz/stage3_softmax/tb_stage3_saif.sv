// =============================================================================
// Module: tb_stage3_saif.sv
// Description: 500 MHz (2ns clock) VCS GLS SAIF testbench for Stage 3:
//   +define+DUT_LOG8LLM : log8llm_c3_attn_engine (Q16.16 attention score stream)
//   +define+DUT_SOFTEX  : softex_datapath_16lane_wrap (BF16 2-pass online softmax)
//   +define+DUMP_SAIF   : dumps stage3_dut.saif for Synopsys DC read_saif
// =============================================================================
`timescale 1ns/10ps

`ifdef DUT_SOFTEX
import softex_pkg::*;
`endif

module tb_stage3_saif;
    localparam int NUM_ROWS       = 64;
    localparam int BLOCKS_PER_ROW = 16;
    localparam int TOTAL_BLOCKS   = NUM_ROWS * BLOCKS_PER_ROW; // 1024 blocks

    logic clk = 1'b0;
    logic rst_n;

    // 2 ns clock -> 500 MHz
    always #1 clk = ~clk;

`ifdef DUT_LOG8LLM
    logic         in_valid;
    logic [511:0] score_in;
    logic [15:0]  key_mask;
    logic         row_start;
    logic         clear;
    logic         tile_clear;
    logic [3:0]   query_idx;
    logic [3:0]   drain_query_idx;
    logic         drain_req;
    logic [15:0]  inv_l_mant;
    logic [4:0]   inv_l_exp;
    logic [3:0]   pv_query_i;
    logic [2:0]   pv_k_idx_i;
    logic [10:0]  pv_p_dm_o;
    logic         preload_en_i;
    logic [255:0] rd_data_i;
    logic         rd_valid_i;
    logic         rd_ready_o;
    logic         preload_valid_o;
    logic [3:0]   preload_addr_o;
    logic [511:0] preload_wdata_o;
    logic         p_tile_valid_o;
    logic [71:0]  p_tile_data_o;
    logic         p_tile_empty_o;

    log8llm_c3_attn_engine dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .in_valid        (in_valid),
        .score_in        (score_in),
        .key_mask        (key_mask),
        .row_start       (row_start),
        .clear           (clear),
        .tile_clear      (tile_clear),
        .query_idx       (query_idx),
        .drain_query_idx (drain_query_idx),
        .drain_req       (drain_req),
        .inv_l_mant      (inv_l_mant),
        .inv_l_exp       (inv_l_exp),
        .pv_query_i      (pv_query_i),
        .pv_k_idx_i      (pv_k_idx_i),
        .pv_p_dm_o       (pv_p_dm_o),
        .preload_en_i    (preload_en_i),
        .rd_data_i       (rd_data_i),
        .rd_valid_i      (rd_valid_i),
        .rd_ready_o      (rd_ready_o),
        .preload_valid_o (preload_valid_o),
        .preload_addr_o  (preload_addr_o),
        .preload_wdata_o (preload_wdata_o),
        .p_tile_valid_o  (p_tile_valid_o),
        .p_tile_data_o   (p_tile_data_o),
        .p_tile_empty_o  (p_tile_empty_o)
    );

    logic [511:0] q16_mem [TOTAL_BLOCKS];
    logic [255:0] o32_mem [TOTAL_BLOCKS];
    int p_tile_cnt;
    int preload_cnt;

    task automatic run_rows(input int n_rows, input int count_stats);
        for (int r = 0; r < n_rows; r++) begin
            for (int b = 0; b < BLOCKS_PER_ROW; b++) begin
                int idx = r * BLOCKS_PER_ROW + b;
                @(negedge clk);
                in_valid        = 1'b1;
                score_in        = q16_mem[idx];
                key_mask        = 16'hFFFF;
                row_start       = (b == 0);
                clear           = 1'b0;
                tile_clear      = ((r % 16 == 0) && (b == 0));
                query_idx       = r[3:0];
                drain_query_idx = r[3:0];
                drain_req       = (b == (BLOCKS_PER_ROW - 1));
                pv_query_i      = r[3:0];
                pv_k_idx_i      = b[2:0];
                // Realistic FlashAttention O32 preload duty cycle: 2 beats per row
                preload_en_i    = (b < 2);
                rd_valid_i      = (b < 2);
                rd_data_i       = o32_mem[idx];

                @(posedge clk);
                if (count_stats) begin
                    if (p_tile_valid_o) p_tile_cnt++;
                    if (preload_valid_o) preload_cnt++;
                    if (^p_tile_data_o === 1'bx && p_tile_valid_o) begin
                        $display("ERROR: X on p_tile_data_o at row=%0d blk=%0d", r, b);
                        $fatal(1);
                    end
                end
            end
        end
        @(negedge clk);
        in_valid     = 1'b0;
        drain_req    = 1'b0;
        preload_en_i = 1'b0;
        rd_valid_i   = 1'b0;
        repeat (4) @(posedge clk);
    endtask

    initial begin
        $readmemh("stim_attn_q16.hex", q16_mem);
        $readmemh("stim_o32_rd.hex",   o32_mem);
        rst_n           = 1'b0;
        in_valid        = 1'b0;
        score_in        = '0;
        key_mask        = 16'hFFFF;
        row_start       = 1'b0;
        clear           = 1'b0;
        tile_clear      = 1'b0;
        query_idx       = '0;
        drain_query_idx = '0;
        drain_req       = 1'b0;
        pv_query_i      = '0;
        pv_k_idx_i      = '0;
        preload_en_i    = 1'b0;
        rd_data_i       = '0;
        rd_valid_i      = 1'b0;
        p_tile_cnt      = 0;
        preload_cnt     = 0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        run_rows(4, 0); // Warmup

`ifdef DUMP_SAIF
        $set_toggle_region(tb_stage3_saif.dut);
        $toggle_start;
`endif
        run_rows(NUM_ROWS, 1);
`ifdef DUMP_SAIF
        $toggle_stop;
        $toggle_report("stage3_dut.saif", 1.0e-9, "tb_stage3_saif.dut");
`endif
        $display("[tb_stage3_saif:LOG8LLM] Completed %0d rows (%0d blocks), p_tiles=%0d, preloads=%0d.",
                 NUM_ROWS, TOTAL_BLOCKS, p_tile_cnt, preload_cnt);
        $finish;
    end

`else
    // DUT_SOFTEX: 16-lane BF16 online Softmax datapath
    logic                        clear_i;
    softex_pkg::datapath_ctrl_t  ctrl_i;
    softex_pkg::datapath_flags_t flags_o;
    logic                        in_valid_i;
    logic                        in_ready_o;
    logic [255:0]                in_data_i;
    logic [31:0]                 in_strb_i;
    logic                        out_valid_o;
    logic                        out_ready_i;
    logic [255:0]                out_data_o;
    logic [31:0]                 out_strb_o;

    softex_datapath_16lane_wrap dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .clear_i     (clear_i),
        .ctrl_i      (ctrl_i),
        .flags_o     (flags_o),
        .in_valid_i  (in_valid_i),
        .in_ready_o  (in_ready_o),
        .in_data_i   (in_data_i),
        .in_strb_i   (in_strb_i),
        .out_valid_o (out_valid_o),
        .out_ready_i (out_ready_i),
        .out_data_o  (out_data_o),
        .out_strb_o  (out_strb_o)
    );

    logic [255:0] bf16_mem [TOTAL_BLOCKS];
    int total_cycles;
    int total_out_beats;

    task automatic run_softex_row(input int r, input int count_stats);
        int b, guard, out_beats;

        // Pass 1: online max + scaled-exp denominator accumulation
        @(negedge clk);
        clear_i     = 1'b0;
        ctrl_i      = '0;
        out_ready_i = 1'b1;
        in_strb_i   = 32'hFFFF_FFFF;

        b = 0;
        guard = 0;
        while (b < BLOCKS_PER_ROW) begin
            @(negedge clk);
            in_valid_i = 1'b1;
            in_data_i  = bf16_mem[r * BLOCKS_PER_ROW + b];
            @(posedge clk);
            if (count_stats) total_cycles++;
            if (in_ready_o) b++;
            guard++;
            if (guard > 300) begin
                $display("TIMEOUT SoftEx Pass1 stream row=%0d b=%0d", r, b);
                $fatal(1);
            end
        end
        @(negedge clk);
        in_valid_i = 1'b0;

        // Wait for datapath pipelines to drain
        guard = 0;
        while (flags_o.datapath_busy) begin
            @(posedge clk);
            if (count_stats) total_cycles++;
            guard++;
            if (guard > 300) begin
                $display("TIMEOUT SoftEx datapath_busy row=%0d", r);
                $fatal(1);
            end
        end
        repeat (2) begin
            @(posedge clk);
            if (count_stats) total_cycles++;
        end

        // Trigger denominator reduction + Newton-Raphson inversion
        @(negedge clk);
        ctrl_i.accumulator_ctrl.acc_finished = 1'b1;
        guard = 0;
        while (!flags_o.accumulator_flags.inv_done) begin
            @(posedge clk);
            if (count_stats) total_cycles++;
            guard++;
            if (guard > 300) begin
                $display("TIMEOUT SoftEx inv_done row=%0d acc_done=%b", r, flags_o.accumulator_flags.acc_done);
                $fatal(1);
            end
        end

        // Pass 2: normalize exp(x - max) * inv_l
        @(negedge clk);
        ctrl_i.accumulator_ctrl.acc_finished = 1'b0;
        ctrl_i.disable_max                   = 1'b1;
        ctrl_i.dividing                      = 1'b1;

        b = 0;
        out_beats = 0;
        guard = 0;
        while ((b < BLOCKS_PER_ROW) || (out_beats < BLOCKS_PER_ROW)) begin
            @(negedge clk);
            if (b < BLOCKS_PER_ROW) begin
                in_valid_i = 1'b1;
                in_data_i  = bf16_mem[r * BLOCKS_PER_ROW + b];
            end else begin
                in_valid_i = 1'b0;
            end
            @(posedge clk);
            if (count_stats) total_cycles++;
            if ((b < BLOCKS_PER_ROW) && in_ready_o) b++;
            if (out_valid_o && out_ready_i) begin
                out_beats++;
                if (count_stats) begin
                    total_out_beats++;
                    if (^out_data_o === 1'bx) begin
                        $display("ERROR: X on SoftEx out_data_o at row=%0d beat=%0d", r, out_beats);
                        $fatal(1);
                    end
                end
            end
            guard++;
            if (guard > 400) begin
                $display("TIMEOUT SoftEx Pass2 row=%0d b=%0d out_beats=%0d", r, b, out_beats);
                $fatal(1);
            end
        end

        // Reset state for next row
        @(negedge clk);
        in_valid_i = 1'b0;
        ctrl_i     = '0;
        clear_i    = 1'b1;
        repeat (2) begin
            @(posedge clk);
            if (count_stats) total_cycles++;
        end
        @(negedge clk);
        clear_i = 1'b0;
        @(posedge clk);
        if (count_stats) total_cycles++;
    endtask

    initial begin
        $readmemh("stim_attn_bf16.hex", bf16_mem);
        rst_n           = 1'b0;
        clear_i         = 1'b0;
        ctrl_i          = '0;
        in_valid_i      = 1'b0;
        in_data_i       = '0;
        in_strb_i       = 32'hFFFF_FFFF;
        out_ready_i     = 1'b1;
        total_cycles    = 0;
        total_out_beats = 0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        for (int r = 0; r < 2; r++) run_softex_row(r, 0); // Warmup

`ifdef DUMP_SAIF
        $set_toggle_region(tb_stage3_saif.dut);
        $toggle_start;
`endif
        for (int r = 0; r < NUM_ROWS; r++) run_softex_row(r, 1);
`ifdef DUMP_SAIF
        $toggle_stop;
        $toggle_report("stage3_dut.saif", 1.0e-9, "tb_stage3_saif.dut");
`endif
        $display("[tb_stage3_saif:SOFTEX] Completed %0d rows, out_beats=%0d, capture_cycles=%0d.",
                 NUM_ROWS, total_out_beats, total_cycles);
        $finish;
    end
`endif

endmodule
