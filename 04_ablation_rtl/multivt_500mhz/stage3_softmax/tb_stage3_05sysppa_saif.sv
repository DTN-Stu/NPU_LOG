`timescale 1ns/10ps

// =============================================================================
// Module: tb_stage3_05sysppa_saif.sv
// Description: 500 MHz (2ns clock) VCS GLS SAIF testbench for 05_system_ppa
//   [C3] gate-level netlist blocks (softmax_requantizer + o32_preload_rescaler
//   + l_accumulator) extracted from log8llm_bottomup/netlist_bu/u_core.v.
// =============================================================================
module tb_stage3_05sysppa_saif;
    localparam int NUM_ROWS       = 64;
    localparam int BLOCKS_PER_ROW = 16;
    localparam int TOTAL_BLOCKS   = NUM_ROWS * BLOCKS_PER_ROW;

    logic clk = 1'b0;
    always #1 clk = ~clk;

    logic         rst_n;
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

    logic [3:0]   sm_q_l1_q, sm_q_l2_q;
    logic         sm_row_start_l1_w, sm_row_start_l2_q;
    logic         sm_resc_valid_l1_w, sm_resc_valid_l2_q;
    logic [7:0]   sm_resc_q_l1_w, sm_resc_q_l2_q;
    logic [2:0]   sm_resc_r_l1_w, sm_resc_r_l2_q;

    logic         preload_en_i;
    logic [255:0] rd_data_i;
    logic         rd_valid_i;
    logic         rd_ready_o;
    logic         preload_valid_o;
    logic [3:0]   preload_addr_o;
    logic [511:0] preload_wdata_o;

    logic         p_tile_valid_bar;
    logic [55:0]  p_tile_data_o;
    logic         p_tile_empty_o;

    wire p_tile_valid_o       = ~p_tile_valid_bar;
    wire row_start_bar        = ~row_start;
    wire sm_resc_valid_l2_bar = ~sm_resc_valid_l2_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sm_q_l1_q          <= 4'd0;
            sm_q_l2_q          <= 4'd0;
            sm_row_start_l2_q  <= 1'b0;
            sm_resc_valid_l2_q <= 1'b0;
            sm_resc_q_l2_q     <= 8'd0;
            sm_resc_r_l2_q     <= 3'd0;
        end else begin
            sm_q_l1_q          <= query_idx;
            sm_q_l2_q          <= sm_q_l1_q;
            sm_row_start_l2_q  <= sm_row_start_l1_w;
            sm_resc_valid_l2_q <= sm_resc_valid_l1_w;
            sm_resc_q_l2_q     <= sm_resc_q_l1_w;
            sm_resc_r_l2_q     <= sm_resc_r_l1_w;
        end
    end

    c3_from_05sysppa_top dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .in_valid             (in_valid),
        .score_in             (score_in),
        .key_mask             (key_mask),
        .row_start_bar        (row_start_bar),
        .clear                (clear),
        .tile_clear           (tile_clear),
        .query_idx            (query_idx),
        .drain_query_idx      (drain_query_idx),
        .drain_req            (drain_req),
        .inv_l_mant           (inv_l_mant),
        .inv_l_exp            (inv_l_exp),
        .sm_q_l1_i            (sm_q_l1_q),
        .sm_q_l2_i            (sm_q_l2_q),
        .sm_row_start_l2_i    (sm_row_start_l2_q),
        .sm_resc_valid_l2_bar (sm_resc_valid_l2_bar),
        .sm_resc_q_l2_i       (sm_resc_q_l2_q),
        .sm_resc_r_l2_i       (sm_resc_r_l2_q),
        .sm_row_start_l1_o    (sm_row_start_l1_w),
        .sm_resc_valid_l1_o   (sm_resc_valid_l1_w),
        .sm_resc_q_l1_o       (sm_resc_q_l1_w),
        .sm_resc_r_l1_o       (sm_resc_r_l1_w),
        .l_contrib_hi_zero    (9'd0),
        .preload_en_i         (preload_en_i),
        .rd_data_i            (rd_data_i),
        .rd_valid_i           (rd_valid_i),
        .rd_ready_o           (rd_ready_o),
        .preload_valid_o      (preload_valid_o),
        .preload_addr_o       (preload_addr_o),
        .preload_wdata_o      (preload_wdata_o),
        .p_tile_valid_bar     (p_tile_valid_bar),
        .p_tile_data_o        (p_tile_data_o),
        .p_tile_empty_o       (p_tile_empty_o)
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
        preload_en_i    = 1'b0;
        rd_data_i       = '0;
        rd_valid_i      = 1'b0;
        p_tile_cnt      = 0;
        preload_cnt     = 0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;

        run_rows(4, 0);

`ifdef DUMP_SAIF
        $set_toggle_region(tb_stage3_05sysppa_saif.dut);
        $toggle_start;
`endif
        run_rows(NUM_ROWS, 1);
`ifdef DUMP_SAIF
        $toggle_stop;
        $toggle_report("c3_from_05sysppa_real.saif", 1.0e-9, "tb_stage3_05sysppa_saif.dut");
`endif
        $display("[tb_stage3_05sysppa_saif] Completed %0d rows (%0d blocks), p_tiles=%0d, preloads=%0d.",
                 NUM_ROWS, TOTAL_BLOCKS, p_tile_cnt, preload_cnt);
        $finish;
    end
endmodule
