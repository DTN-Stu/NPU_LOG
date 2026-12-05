// =============================================================================
// Testbench: tb_tcdm_interconnect_llm.sv
// Description: Self-checking verification suite for tcdm_interconnect_llm
//              connected to real multi_bank_tcdm_72b (32 Banks x 1024 x 72b).
//   Tests:
//     1. Cluster-Split Address Decoding & 9-bit Byte-Strobe across all 32 banks
//     2. Sparse Connectivity (WT Bank-Paired, DMA Stride-8, RD/WO Stride-4) +
//        Out-of-Domain address rejection
//     3. Full 6-Way Per-Bank Fixed-Priority Arbitration (wo>act>rd>wt>cpu>dma)
//     4. True Decode Ping-Pong Double-Buffering (16-lane WT + 8-port DMA, 0 stalls)
//     5. 500-Cycle Randomized 34-Port Contention Stress Test vs Golden Scoreboard
// =============================================================================
`timescale 1ns/1ps

module tb_tcdm_interconnect_llm;

    localparam int unsigned DATA_WIDTH    = 72;
    localparam int unsigned STRB_WIDTH    = 9;
    localparam int unsigned ADDR_WIDTH    = 32;
    localparam int unsigned NUM_BANKS     = 32;
    localparam int unsigned BANK_DEPTH    = 1024;
    localparam int unsigned BANK_ADDR_W   = $clog2(BANK_DEPTH);

    logic clk;
    logic rst_n;

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // -------------------------------------------------------------------------
    // DUT Master Ports (34 ports total)
    // -------------------------------------------------------------------------
    logic                                  act_req_valid;
    logic                                  act_req_ready;
    logic [ADDR_WIDTH-1:0]                 act_req_addr;
    logic                                  act_rsp_valid;
    logic [DATA_WIDTH-1:0]                 act_rsp_rdata;

    logic [15:0]                           wt_req_valid;
    logic [15:0]                           wt_req_ready;
    logic [15:0][ADDR_WIDTH-1:0]           wt_req_addr;
    logic [15:0]                           wt_rsp_valid;
    logic [15:0][DATA_WIDTH-1:0]           wt_rsp_rdata;

    logic [3:0]                            rd_req_valid;
    logic [3:0]                            rd_req_ready;
    logic [3:0][ADDR_WIDTH-1:0]            rd_req_addr;
    logic [3:0]                            rd_rsp_valid;
    logic [3:0][DATA_WIDTH-1:0]            rd_rsp_rdata;

    logic [3:0]                            wo_req_valid;
    logic [3:0]                            wo_req_ready;
    logic [3:0][ADDR_WIDTH-1:0]            wo_req_addr;
    logic [3:0][DATA_WIDTH-1:0]            wo_req_wdata;
    logic [3:0][STRB_WIDTH-1:0]            wo_req_strb;

    logic                                  cpu_req_valid;
    logic                                  cpu_req_ready;
    logic [ADDR_WIDTH-1:0]                 cpu_req_addr;
    logic                                  cpu_req_write;
    logic [DATA_WIDTH-1:0]                 cpu_req_wdata;
    logic [STRB_WIDTH-1:0]                 cpu_req_strb;
    logic                                  cpu_rsp_valid;
    logic [DATA_WIDTH-1:0]                 cpu_rsp_rdata;

    logic [7:0]                            dma_req_valid;
    logic [7:0]                            dma_req_ready;
    logic [7:0][ADDR_WIDTH-1:0]            dma_req_addr;
    logic [7:0]                            dma_req_write;
    logic [7:0][DATA_WIDTH-1:0]            dma_req_wdata;
    logic [7:0][STRB_WIDTH-1:0]            dma_req_strb;
    logic [7:0]                            dma_rsp_valid;
    logic [7:0][DATA_WIDTH-1:0]            dma_rsp_rdata;

    // SRAM Bank Wires
    logic [NUM_BANKS-1:0]                  b_req;
    logic [NUM_BANKS-1:0]                  b_write;
    logic [NUM_BANKS-1:0][BANK_ADDR_W-1:0] b_addr;
    logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]  b_wdata;
    logic [NUM_BANKS-1:0][STRB_WIDTH-1:0]  b_strb;
    logic [NUM_BANKS-1:0][DATA_WIDTH-1:0]  b_rdata;
    logic [NUM_BANKS-1:0]                  b_rvalid;

    // -------------------------------------------------------------------------
    // Instantiate DUT + Real 32-Bank 72-bit TCDM
    // -------------------------------------------------------------------------
    tcdm_interconnect_llm #(
        .DATA_WIDTH    (DATA_WIDTH),
        .STRB_WIDTH    (STRB_WIDTH),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .NUM_BANKS     (NUM_BANKS),
        .BANK_DEPTH    (BANK_DEPTH),
        .BYTE_OFFSET_W (4)
    ) dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .act_req_valid_i (act_req_valid),
        .act_req_ready_o (act_req_ready),
        .act_req_addr_i  (act_req_addr),
        .act_rsp_valid_o (act_rsp_valid),
        .act_rsp_rdata_o (act_rsp_rdata),
        .wt_req_valid_i  (wt_req_valid),
        .wt_req_ready_o  (wt_req_ready),
        .wt_req_addr_i   (wt_req_addr),
        .wt_rsp_valid_o  (wt_rsp_valid),
        .wt_rsp_rdata_o  (wt_rsp_rdata),
        .rd_req_valid_i  (rd_req_valid),
        .rd_req_ready_o  (rd_req_ready),
        .rd_req_addr_i   (rd_req_addr),
        .rd_rsp_valid_o  (rd_rsp_valid),
        .rd_rsp_rdata_o  (rd_rsp_rdata),
        .wo_req_valid_i  (wo_req_valid),
        .wo_req_ready_o  (wo_req_ready),
        .wo_req_addr_i   (wo_req_addr),
        .wo_req_wdata_i  (wo_req_wdata),
        .wo_req_strb_i   (wo_req_strb),
        .cpu_req_valid_i (cpu_req_valid),
        .cpu_req_ready_o (cpu_req_ready),
        .cpu_req_addr_i  (cpu_req_addr),
        .cpu_req_write_i (cpu_req_write),
        .cpu_req_wdata_i (cpu_req_wdata),
        .cpu_req_strb_i  (cpu_req_strb),
        .cpu_rsp_valid_o (cpu_rsp_valid),
        .cpu_rsp_rdata_o (cpu_rsp_rdata),
        .dma_req_valid_i (dma_req_valid),
        .dma_req_ready_o (dma_req_ready),
        .dma_req_addr_i  (dma_req_addr),
        .dma_req_write_i (dma_req_write),
        .dma_req_wdata_i (dma_req_wdata),
        .dma_req_strb_i  (dma_req_strb),
        .dma_rsp_valid_o (dma_rsp_valid),
        .dma_rsp_rdata_o (dma_rsp_rdata),
        .b_req_o         (b_req),
        .b_write_o       (b_write),
        .b_addr_o        (b_addr),
        .b_wdata_o       (b_wdata),
        .b_strb_o        (b_strb),
        .b_rdata_i       (b_rdata),
        .b_rvalid_i      (b_rvalid)
    );

    multi_bank_tcdm_72b #(
        .NUM_BANKS  (NUM_BANKS),
        .DATA_WIDTH (DATA_WIDTH),
        .STRB_WIDTH (STRB_WIDTH),
        .BANK_DEPTH (BANK_DEPTH)
    ) u_tcdm (
        .clk           (clk),
        .rst_n         (rst_n),
        .bank_req_i    (b_req),
        .bank_write_i  (b_write),
        .bank_addr_i   (b_addr),
        .bank_wdata_i  (b_wdata),
        .bank_strb_i   (b_strb),
        .bank_rdata_o  (b_rdata),
        .bank_rvalid_o (b_rvalid)
    );

    // -------------------------------------------------------------------------
    // Golden Reference Memory & Helpers
    // -------------------------------------------------------------------------
    logic [DATA_WIDTH-1:0] ref_mem [NUM_BANKS][BANK_DEPTH];
    int err_cnt = 0;

    function automatic logic [ADDR_WIDTH-1:0] make_addr(
        input int bank_id,
        input int row_idx
    );
        logic       cluster_bit;
        logic [3:0] local_bank;
        logic [9:0] row_bits;
        cluster_bit = (bank_id >= 16) ? 1'b1 : 1'b0;
        local_bank  = bank_id[3:0];
        row_bits    = row_idx[9:0];
        return {13'd0, cluster_bit, row_bits, local_bank, 4'd0};
    endfunction

    function automatic logic [DATA_WIDTH-1:0] make_pattern(
        input int tag,
        input int bank_id,
        input int row_idx
    );
        logic [7:0]  t8;
        logic [7:0]  b8;
        logic [15:0] r16;
        t8  = tag[7:0];
        b8  = bank_id[7:0];
        r16 = row_idx[15:0];
        return {t8, b8, r16, 8'hA5, (t8 ^ b8), (r16 ^ 16'h5A3C), 8'hC3};
    endfunction

    task automatic apply_ref_write(
        input int                    bank_id,
        input int                    row_idx,
        input logic [DATA_WIDTH-1:0] wdata,
        input logic [STRB_WIDTH-1:0] strb
    );
        for (int by = 0; by < STRB_WIDTH; by++) begin
            if (strb[by]) begin
                ref_mem[bank_id][row_idx][by*8 +: 8] = wdata[by*8 +: 8];
            end
        end
    endtask

    task automatic clear_inputs();
        act_req_valid = 1'b0;
        act_req_addr  = '0;
        wt_req_valid  = '0;
        wt_req_addr   = '0;
        rd_req_valid  = '0;
        rd_req_addr   = '0;
        wo_req_valid  = '0;
        wo_req_addr   = '0;
        wo_req_wdata  = '0;
        wo_req_strb   = '0;
        cpu_req_valid = 1'b0;
        cpu_req_addr  = '0;
        cpu_req_write = 1'b0;
        cpu_req_wdata = '0;
        cpu_req_strb  = '0;
        dma_req_valid = '0;
        dma_req_addr  = '0;
        dma_req_write = '0;
        dma_req_wdata = '0;
        dma_req_strb  = '0;
    endtask

    task automatic check_eq72(
        input string                 label,
        input logic [DATA_WIDTH-1:0] got,
        input logic [DATA_WIDTH-1:0] exp
    );
        if (got !== exp) begin
            $display("[FAIL] %s: got=0x%018h exp=0x%018h @t=%0t", label, got, exp, $time);
            err_cnt++;
        end
    endtask

    task automatic check_bit(
        input string label,
        input logic  got,
        input logic  exp
    );
        if (got !== exp) begin
            $display("[FAIL] %s: got=%0b exp=%0b @t=%0t", label, got, exp, $time);
            err_cnt++;
        end
    endtask

    // =========================================================================
    // MAIN TEST SEQUENCE
    // =========================================================================
    task automatic run_all_tests();
        // Init golden memory
        for (int b = 0; b < NUM_BANKS; b++)
            for (int r = 0; r < BANK_DEPTH; r++)
                ref_mem[b][r] = '0;

        clear_inputs();
        rst_n = 1'b0;
        repeat (3) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // =====================================================================
        // TEST 1: Cluster-Split Address Decoding & 9-bit Byte Strobe (All 32 Banks)
        // =====================================================================
        $display("=== TEST 1: Cluster-Split Address Decoding & Byte Strobe ===");
        begin
            int test_rows [4] = '{0, 1, 511, 1023};
            for (int ri = 0; ri < 4; ri++) begin
                int r = test_rows[ri];
                for (int b = 0; b < NUM_BANKS; b++) begin
                    logic [DATA_WIDTH-1:0] pat;
                    pat = make_pattern(8'h11, b, r);
                    @(negedge clk);
                    clear_inputs();
                    cpu_req_valid = 1'b1;
                    cpu_req_write = 1'b1;
                    cpu_req_addr  = make_addr(b, r);
                    cpu_req_wdata = pat;
                    cpu_req_strb  = 9'h1FF;
                    #1;
                    check_bit($sformatf("T1 cpu_wr_ready b=%0d r=%0d", b, r), cpu_req_ready, 1'b1);
                    apply_ref_write(b, r, pat, 9'h1FF);
                    @(posedge clk);
                end
            end

            // Partial byte-strobe update on Bank 5 (Cluster A) and Bank 27 (Cluster B)
            for (int idx = 0; idx < 2; idx++) begin
                int b = (idx == 0) ? 5 : 27;
                logic [DATA_WIDTH-1:0] patch = 72'hDE_AD_BE_EF_12_34_56_78_9A;
                logic [STRB_WIDTH-1:0] mask  = (idx == 0) ? 9'b1_0101_0101 : 9'b0_1010_1010;
                @(negedge clk);
                clear_inputs();
                cpu_req_valid = 1'b1;
                cpu_req_write = 1'b1;
                cpu_req_addr  = make_addr(b, 511);
                cpu_req_wdata = patch;
                cpu_req_strb  = mask;
                #1;
                check_bit($sformatf("T1 strb_ready b=%0d", b), cpu_req_ready, 1'b1);
                apply_ref_write(b, 511, patch, mask);
                @(posedge clk);
            end

            // Read back all 32 banks x 4 rows via ACT (and verify 0 spurious CPU rsp)
            for (int ri = 0; ri < 4; ri++) begin
                int r = test_rows[ri];
                for (int b = 0; b < NUM_BANKS; b++) begin
                    @(negedge clk);
                    clear_inputs();
                    act_req_valid = 1'b1;
                    act_req_addr  = make_addr(b, r);
                    #1;
                    check_bit($sformatf("T1 act_rd_ready b=%0d r=%0d", b, r), act_req_ready, 1'b1);
                    @(posedge clk);
                    #1;
                    check_bit($sformatf("T1 act_rsp_vld b=%0d r=%0d", b, r), act_rsp_valid, 1'b1);
                    check_bit($sformatf("T1 cpu_no_spurious b=%0d", b), cpu_rsp_valid, 1'b0);
                    check_eq72($sformatf("T1 act_rdata b=%0d r=%0d", b, r), act_rsp_rdata, ref_mem[b][r]);
                end
            end
        end
        $display("  -> TEST 1 done (errors so far: %0d)", err_cnt);

        // =====================================================================
        // TEST 2: Sparse Connectivity (WT, DMA, RD, WO) + Out-of-Domain Rejection
        // =====================================================================
        $display("=== TEST 2: Sparse Connectivity & Out-of-Domain Rejection ===");
        begin
            // 2a. 16-channel Weight parallel read on Cluster A (row 0) & Cluster B (row 1023)
            for (int cl = 0; cl < 2; cl++) begin
                int r = (cl == 0) ? 0 : 1023;
                @(negedge clk);
                clear_inputs();
                for (int k = 0; k < 16; k++) begin
                    wt_req_valid[k] = 1'b1;
                    wt_req_addr[k]  = make_addr(cl*16 + k, r);
                end
                #1;
                if (wt_req_ready !== 16'hFFFF) begin
                    $display("[FAIL] T2a wt_req_ready cl=%0d got=0x%04h", cl, wt_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
                #1;
                if (wt_rsp_valid !== 16'hFFFF) begin
                    $display("[FAIL] T2a wt_rsp_valid cl=%0d got=0x%04h", cl, wt_rsp_valid);
                    err_cnt++;
                end
                for (int k = 0; k < 16; k++) begin
                    check_eq72($sformatf("T2a wt_rdata cl=%0d k=%0d", cl, k),
                               wt_rsp_rdata[k], ref_mem[cl*16 + k][r]);
                end
            end

            // 2b. Out-of-domain rejection check:
            //   wt[0] -> Bank 1 (illegal), dma[0] -> Bank 1 (illegal),
            //   rd[0] -> Bank 1 (illegal), wo[0]  -> Bank 1 (illegal)
            @(negedge clk);
            clear_inputs();
            wt_req_valid[0]  = 1'b1; wt_req_addr[0]  = make_addr(1, 0);
            dma_req_valid[0] = 1'b1; dma_req_addr[0] = make_addr(1, 0); dma_req_write[0] = 1'b0;
            rd_req_valid[0]  = 1'b1; rd_req_addr[0]  = make_addr(1, 0);
            wo_req_valid[0]  = 1'b1; wo_req_addr[0]  = make_addr(1, 0);
            wo_req_wdata[0]  = 72'hFF_FFFF_FFFF_FFFF_FFFF; wo_req_strb[0] = 9'h1FF;
            #1;
            check_bit("T2b wt[0] reject bank 1",  wt_req_ready[0],  1'b0);
            check_bit("T2b dma[0] reject bank 1", dma_req_ready[0], 1'b0);
            check_bit("T2b rd[0] reject bank 1",  rd_req_ready[0],  1'b0);
            check_bit("T2b wo[0] reject bank 1",  wo_req_ready[0],  1'b0);
            @(posedge clk);

            // 2c. 4-channel Write-Out (Stride-4) write all 32 banks (row 2), then 4-ch Read back
            for (int grp = 0; grp < 8; grp++) begin
                @(negedge clk);
                clear_inputs();
                for (int i = 0; i < 4; i++) begin
                    int b = grp*4 + i;
                    logic [DATA_WIDTH-1:0] pat = make_pattern(8'h22, b, 2);
                    wo_req_valid[i] = 1'b1;
                    wo_req_addr[i]  = make_addr(b, 2);
                    wo_req_wdata[i] = pat;
                    wo_req_strb[i]  = 9'h1FF;
                    apply_ref_write(b, 2, pat, 9'h1FF);
                end
                #1;
                if (wo_req_ready !== 4'hF) begin
                    $display("[FAIL] T2c wo_req_ready grp=%0d got=0x%0h", grp, wo_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
            end
            for (int grp = 0; grp < 8; grp++) begin
                @(negedge clk);
                clear_inputs();
                for (int i = 0; i < 4; i++) begin
                    int b = grp*4 + i;
                    rd_req_valid[i] = 1'b1;
                    rd_req_addr[i]  = make_addr(b, 2);
                end
                #1;
                if (rd_req_ready !== 4'hF) begin
                    $display("[FAIL] T2c rd_req_ready grp=%0d got=0x%0h", grp, rd_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
                #1;
                if (rd_rsp_valid !== 4'hF) begin
                    $display("[FAIL] T2c rd_rsp_valid grp=%0d got=0x%0h", grp, rd_rsp_valid);
                    err_cnt++;
                end
                for (int i = 0; i < 4; i++) begin
                    int b = grp*4 + i;
                    check_eq72($sformatf("T2c rd_rdata b=%0d", b), rd_rsp_rdata[i], ref_mem[b][2]);
                end
            end

            // 2d. 8-channel DMA (Stride-8) write all 32 banks (row 3), then 8-ch DMA read back
            for (int grp = 0; grp < 4; grp++) begin
                @(negedge clk);
                clear_inputs();
                for (int c = 0; c < 8; c++) begin
                    int b = grp*8 + c;
                    logic [DATA_WIDTH-1:0] pat = make_pattern(8'h33, b, 3);
                    dma_req_valid[c] = 1'b1;
                    dma_req_write[c] = 1'b1;
                    dma_req_addr[c]  = make_addr(b, 3);
                    dma_req_wdata[c] = pat;
                    dma_req_strb[c]  = 9'h1FF;
                    apply_ref_write(b, 3, pat, 9'h1FF);
                end
                #1;
                if (dma_req_ready !== 8'hFF) begin
                    $display("[FAIL] T2d dma_wr_ready grp=%0d got=0x%02h", grp, dma_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
            end
            for (int grp = 0; grp < 4; grp++) begin
                @(negedge clk);
                clear_inputs();
                for (int c = 0; c < 8; c++) begin
                    int b = grp*8 + c;
                    dma_req_valid[c] = 1'b1;
                    dma_req_write[c] = 1'b0;
                    dma_req_addr[c]  = make_addr(b, 3);
                end
                #1;
                if (dma_req_ready !== 8'hFF) begin
                    $display("[FAIL] T2d dma_rd_ready grp=%0d got=0x%02h", grp, dma_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
                #1;
                if (dma_rsp_valid !== 8'hFF) begin
                    $display("[FAIL] T2d dma_rsp_valid grp=%0d got=0x%02h", grp, dma_rsp_valid);
                    err_cnt++;
                end
                for (int c = 0; c < 8; c++) begin
                    int b = grp*8 + c;
                    check_eq72($sformatf("T2d dma_rdata b=%0d", b), dma_rsp_rdata[c], ref_mem[b][3]);
                end
            end
        end
        $display("  -> TEST 2 done (errors so far: %0d)", err_cnt);

        // =====================================================================
        // TEST 3: Full 6-Way Fixed-Priority Arbitration (wo > act > rd > wt > cpu > dma)
        // =====================================================================
        $display("=== TEST 3: 6-Way Per-Bank Fixed-Priority Arbitration ===");
        begin
            int test_banks [6] = '{0, 7, 13, 16, 23, 31};
            for (int bi = 0; bi < 6; bi++) begin
                int b      = test_banks[bi];
                int s4_ch  = b % 4;
                int dma_ch = b % 8;
                int wt_ch  = b % 16;
                logic [DATA_WIDTH-1:0] wo_pat = make_pattern(8'h44, b, 4);

                // Step 3.1: All 6 compete -> WO must win (and produce 0 read responses)
                @(negedge clk);
                clear_inputs();
                wo_req_valid[s4_ch]   = 1'b1; wo_req_addr[s4_ch]   = make_addr(b, 4);
                wo_req_wdata[s4_ch]   = wo_pat; wo_req_strb[s4_ch] = 9'h1FF;
                act_req_valid         = 1'b1; act_req_addr         = make_addr(b, 3);
                rd_req_valid[s4_ch]   = 1'b1; rd_req_addr[s4_ch]   = make_addr(b, 3);
                wt_req_valid[wt_ch]   = 1'b1; wt_req_addr[wt_ch]   = make_addr(b, 3);
                cpu_req_valid         = 1'b1; cpu_req_addr         = make_addr(b, 3); cpu_req_write = 1'b0;
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 3); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.1 wo wins b=%0d", b),  wo_req_ready[s4_ch],   1'b1);
                check_bit($sformatf("T3.1 act lose b=%0d", b), act_req_ready,         1'b0);
                check_bit($sformatf("T3.1 rd lose b=%0d", b),  rd_req_ready[s4_ch],   1'b0);
                check_bit($sformatf("T3.1 wt lose b=%0d", b),  wt_req_ready[wt_ch],   1'b0);
                check_bit($sformatf("T3.1 cpu lose b=%0d", b), cpu_req_ready,         1'b0);
                check_bit($sformatf("T3.1 dma lose b=%0d", b), dma_req_ready[dma_ch], 1'b0);
                apply_ref_write(b, 4, wo_pat, 9'h1FF);
                @(posedge clk);
                #1;
                check_bit("T3.1 no act rsp", act_rsp_valid, 1'b0);
                check_bit("T3.1 no rd rsp",  |rd_rsp_valid, 1'b0);
                check_bit("T3.1 no wt rsp",  |wt_rsp_valid, 1'b0);
                check_bit("T3.1 no cpu rsp", cpu_rsp_valid, 1'b0);
                check_bit("T3.1 no dma rsp", |dma_rsp_valid, 1'b0);

                // Step 3.2: act, rd, wt, cpu, dma -> ACT must win (reads newly written row 4)
                @(negedge clk);
                clear_inputs();
                act_req_valid         = 1'b1; act_req_addr         = make_addr(b, 4);
                rd_req_valid[s4_ch]   = 1'b1; rd_req_addr[s4_ch]   = make_addr(b, 3);
                wt_req_valid[wt_ch]   = 1'b1; wt_req_addr[wt_ch]   = make_addr(b, 3);
                cpu_req_valid         = 1'b1; cpu_req_addr         = make_addr(b, 3); cpu_req_write = 1'b0;
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 3); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.2 act wins b=%0d", b), act_req_ready,         1'b1);
                check_bit($sformatf("T3.2 rd lose b=%0d", b),  rd_req_ready[s4_ch],   1'b0);
                check_bit($sformatf("T3.2 wt lose b=%0d", b),  wt_req_ready[wt_ch],   1'b0);
                check_bit($sformatf("T3.2 cpu lose b=%0d", b), cpu_req_ready,         1'b0);
                check_bit($sformatf("T3.2 dma lose b=%0d", b), dma_req_ready[dma_ch], 1'b0);
                @(posedge clk);
                #1;
                check_bit("T3.2 act rsp vld", act_rsp_valid, 1'b1);
                check_eq72("T3.2 act rdata",  act_rsp_rdata, ref_mem[b][4]);

                // Step 3.3: rd, wt, cpu, dma -> RD must win
                @(negedge clk);
                clear_inputs();
                rd_req_valid[s4_ch]   = 1'b1; rd_req_addr[s4_ch]   = make_addr(b, 4);
                wt_req_valid[wt_ch]   = 1'b1; wt_req_addr[wt_ch]   = make_addr(b, 3);
                cpu_req_valid         = 1'b1; cpu_req_addr         = make_addr(b, 3); cpu_req_write = 1'b0;
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 3); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.3 rd wins b=%0d", b),  rd_req_ready[s4_ch],   1'b1);
                check_bit($sformatf("T3.3 wt lose b=%0d", b),  wt_req_ready[wt_ch],   1'b0);
                check_bit($sformatf("T3.3 cpu lose b=%0d", b), cpu_req_ready,         1'b0);
                check_bit($sformatf("T3.3 dma lose b=%0d", b), dma_req_ready[dma_ch], 1'b0);
                @(posedge clk);
                #1;
                check_bit("T3.3 rd rsp vld", rd_rsp_valid[s4_ch], 1'b1);
                check_eq72("T3.3 rd rdata",  rd_rsp_rdata[s4_ch], ref_mem[b][4]);

                // Step 3.4: wt, cpu, dma -> WT must win
                @(negedge clk);
                clear_inputs();
                wt_req_valid[wt_ch]   = 1'b1; wt_req_addr[wt_ch]   = make_addr(b, 4);
                cpu_req_valid         = 1'b1; cpu_req_addr         = make_addr(b, 3); cpu_req_write = 1'b0;
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 3); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.4 wt wins b=%0d", b),  wt_req_ready[wt_ch],   1'b1);
                check_bit($sformatf("T3.4 cpu lose b=%0d", b), cpu_req_ready,         1'b0);
                check_bit($sformatf("T3.4 dma lose b=%0d", b), dma_req_ready[dma_ch], 1'b0);
                @(posedge clk);
                #1;
                check_bit("T3.4 wt rsp vld", wt_rsp_valid[wt_ch], 1'b1);
                check_eq72("T3.4 wt rdata",  wt_rsp_rdata[wt_ch], ref_mem[b][4]);

                // Step 3.5: cpu, dma -> CPU must win
                @(negedge clk);
                clear_inputs();
                cpu_req_valid         = 1'b1; cpu_req_addr         = make_addr(b, 4); cpu_req_write = 1'b0;
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 3); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.5 cpu wins b=%0d", b), cpu_req_ready,         1'b1);
                check_bit($sformatf("T3.5 dma lose b=%0d", b), dma_req_ready[dma_ch], 1'b0);
                @(posedge clk);
                #1;
                check_bit("T3.5 cpu rsp vld", cpu_rsp_valid, 1'b1);
                check_eq72("T3.5 cpu rdata",  cpu_rsp_rdata, ref_mem[b][4]);

                // Step 3.6: dma alone -> DMA wins
                @(negedge clk);
                clear_inputs();
                dma_req_valid[dma_ch] = 1'b1; dma_req_addr[dma_ch] = make_addr(b, 4); dma_req_write[dma_ch] = 1'b0;
                #1;
                check_bit($sformatf("T3.6 dma wins b=%0d", b), dma_req_ready[dma_ch], 1'b1);
                @(posedge clk);
                #1;
                check_bit("T3.6 dma rsp vld", dma_rsp_valid[dma_ch], 1'b1);
                check_eq72("T3.6 dma rdata",  dma_rsp_rdata[dma_ch], ref_mem[b][4]);
            end
        end
        $display("  -> TEST 3 done (errors so far: %0d)", err_cnt);

        // =====================================================================
        // TEST 4: True Decode Ping-Pong Double-Buffering (0-Stall Lockstep)
        //   Phase Ping (16 cycles): WT[0..15] reads Cluster A (rows 10..25)
        //                           DMA[0..7] writes Cluster B (rows 10..17, 16 banks)
        //   Phase Pong (8 cycles):  WT[0..15] reads newly written Cluster B (rows 10..17)
        //                           DMA[0..7] writes Cluster A (rows 30..33)
        // =====================================================================
        $display("=== TEST 4: True Decode Ping-Pong Double-Buffering (0-Stall) ===");
        begin
            // Pre-fill Cluster A rows 10..25 via DMA
            for (int row = 10; row < 26; row++) begin
                for (int half = 0; half < 2; half++) begin
                    @(negedge clk);
                    clear_inputs();
                    for (int c = 0; c < 8; c++) begin
                        int b = half*8 + c;
                        logic [DATA_WIDTH-1:0] pat = make_pattern(8'h55, b, row);
                        dma_req_valid[c] = 1'b1;
                        dma_req_write[c] = 1'b1;
                        dma_req_addr[c]  = make_addr(b, row);
                        dma_req_wdata[c] = pat;
                        dma_req_strb[c]  = 9'h1FF;
                        apply_ref_write(b, row, pat, 9'h1FF);
                    end
                    @(posedge clk);
                end
            end

            // Phase Ping: 16 back-to-back cycles, 16x WT (Cluster A) + 8x DMA (Cluster B)
            for (int cyc = 0; cyc < 16; cyc++) begin
                int wt_r   = 10 + cyc;
                int dma_r  = 10 + (cyc / 2);
                int half   = cyc % 2;
                @(negedge clk);
                clear_inputs();
                for (int k = 0; k < 16; k++) begin
                    wt_req_valid[k] = 1'b1;
                    wt_req_addr[k]  = make_addr(k, wt_r);
                end
                for (int c = 0; c < 8; c++) begin
                    int b = 16 + half*8 + c;
                    logic [DATA_WIDTH-1:0] pat = make_pattern(8'h66, b, dma_r);
                    dma_req_valid[c] = 1'b1;
                    dma_req_write[c] = 1'b1;
                    dma_req_addr[c]  = make_addr(b, dma_r);
                    dma_req_wdata[c] = pat;
                    dma_req_strb[c]  = 9'h1FF;
                    apply_ref_write(b, dma_r, pat, 9'h1FF);
                end
                #1;
                if (wt_req_ready !== 16'hFFFF || dma_req_ready !== 8'hFF) begin
                    $display("[FAIL] T4 Ping cyc=%0d wt_rdy=0x%04h dma_rdy=0x%02h",
                             cyc, wt_req_ready, dma_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
                #1;
                if (wt_rsp_valid !== 16'hFFFF) begin
                    $display("[FAIL] T4 Ping cyc=%0d wt_rsp_vld=0x%04h", cyc, wt_rsp_valid);
                    err_cnt++;
                end
                for (int k = 0; k < 16; k++) begin
                    check_eq72($sformatf("T4 Ping cyc=%0d wt[%0d]", cyc, k),
                               wt_rsp_rdata[k], ref_mem[k][wt_r]);
                end
            end

            // Phase Pong: immediately flip addr[18]! WT reads Cluster B (rows 10..17), DMA writes Cluster A
            for (int cyc = 0; cyc < 8; cyc++) begin
                int wt_r  = 10 + cyc;
                int dma_r = 30 + (cyc / 2);
                int half  = cyc % 2;
                @(negedge clk);
                clear_inputs();
                for (int k = 0; k < 16; k++) begin
                    wt_req_valid[k] = 1'b1;
                    wt_req_addr[k]  = make_addr(16 + k, wt_r);
                end
                for (int c = 0; c < 8; c++) begin
                    int b = half*8 + c;
                    logic [DATA_WIDTH-1:0] pat = make_pattern(8'h77, b, dma_r);
                    dma_req_valid[c] = 1'b1;
                    dma_req_write[c] = 1'b1;
                    dma_req_addr[c]  = make_addr(b, dma_r);
                    dma_req_wdata[c] = pat;
                    dma_req_strb[c]  = 9'h1FF;
                    apply_ref_write(b, dma_r, pat, 9'h1FF);
                end
                #1;
                if (wt_req_ready !== 16'hFFFF || dma_req_ready !== 8'hFF) begin
                    $display("[FAIL] T4 Pong cyc=%0d wt_rdy=0x%04h dma_rdy=0x%02h",
                             cyc, wt_req_ready, dma_req_ready);
                    err_cnt++;
                end
                @(posedge clk);
                #1;
                if (wt_rsp_valid !== 16'hFFFF) begin
                    $display("[FAIL] T4 Pong cyc=%0d wt_rsp_vld=0x%04h", cyc, wt_rsp_valid);
                    err_cnt++;
                end
                for (int k = 0; k < 16; k++) begin
                    check_eq72($sformatf("T4 Pong cyc=%0d wt[%0d]", cyc, k),
                               wt_rsp_rdata[k], ref_mem[16 + k][wt_r]);
                end
            end
        end
        $display("  -> TEST 4 done (errors so far: %0d)", err_cnt);

        // =====================================================================
        // TEST 5: 500-Cycle Randomized 34-Port Stress Test vs Golden Scoreboard
        // =====================================================================
        $display("=== TEST 5: 500-Cycle Randomized 34-Port Stress Test ===");
        begin
            logic                  exp_act_vld;
            logic [DATA_WIDTH-1:0] exp_act_dat;
            logic [15:0]           exp_wt_vld;
            logic [15:0][DATA_WIDTH-1:0] exp_wt_dat;
            logic [3:0]            exp_rd_vld;
            logic [3:0][DATA_WIDTH-1:0]  exp_rd_dat;
            logic                  exp_cpu_vld;
            logic [DATA_WIDTH-1:0] exp_cpu_dat;
            logic [7:0]            exp_dma_vld;
            logic [7:0][DATA_WIDTH-1:0]  exp_dma_dat;

            int total_grants = 0;
            int total_reads  = 0;
            int total_writes = 0;
            int unsigned rng = 32'hCAFE_BABE;

            // Pre-initialize all 32 banks x rows 0..15 so 4-state SRAM matches ref_mem
            for (int row = 0; row < 16; row++) begin
                for (int grp = 0; grp < 4; grp++) begin
                    @(negedge clk);
                    clear_inputs();
                    for (int c = 0; c < 8; c++) begin
                        int b = grp*8 + c;
                        logic [DATA_WIDTH-1:0] pat = make_pattern(8'hAA, b, row);
                        dma_req_valid[c] = 1'b1;
                        dma_req_write[c] = 1'b1;
                        dma_req_addr[c]  = make_addr(b, row);
                        dma_req_wdata[c] = pat;
                        dma_req_strb[c]  = 9'h1FF;
                        apply_ref_write(b, row, pat, 9'h1FF);
                    end
                    @(posedge clk);
                end
            end

            // Flush pipeline 1 cycle
            @(negedge clk);
            clear_inputs();
            @(posedge clk);

            for (int cyc = 0; cyc < 500; cyc++) begin
                int b_act, r_act, b_cpu, r_cpu;
                int b_wt[16], r_wt[16];
                int b_rd[4],  r_rd[4];
                int b_wo[4],  r_wo[4];
                int b_dma[8], r_dma[8];

                @(negedge clk);
                clear_inputs();

                // Randomize all 34 ports using deterministic LCG
                rng = rng * 32'd1664525 + 32'd1013904223;
                act_req_valid = (rng[3:0] < 4'd10);
                b_act         = rng[8:4];
                r_act         = {6'd0, rng[12:9]};
                act_req_addr  = make_addr(b_act, r_act);

                rng = rng * 32'd1664525 + 32'd1013904223;
                cpu_req_valid = (rng[3:0] < 4'd8);
                cpu_req_write = rng[4];
                b_cpu         = rng[9:5];
                r_cpu         = {6'd0, rng[13:10]};
                cpu_req_addr  = make_addr(b_cpu, r_cpu);
                cpu_req_wdata = make_pattern(cyc[7:0] ^ 8'hC0, b_cpu, r_cpu);
                cpu_req_strb  = (rng[22:14] == 9'd0) ? 9'h1FF : rng[22:14];

                for (int k = 0; k < 16; k++) begin
                    rng = rng * 32'd1664525 + 32'd1013904223;
                    wt_req_valid[k] = (rng[3:0] < 4'd10);
                    b_wt[k]         = (rng[4] ? 16 : 0) + k;
                    r_wt[k]         = {6'd0, rng[8:5]};
                    wt_req_addr[k]  = make_addr(b_wt[k], r_wt[k]);
                end

                for (int i = 0; i < 4; i++) begin
                    rng = rng * 32'd1664525 + 32'd1013904223;
                    rd_req_valid[i] = (rng[3:0] < 4'd8);
                    b_rd[i]         = (rng[6:4] * 4) + i;
                    r_rd[i]         = {6'd0, rng[10:7]};
                    rd_req_addr[i]  = make_addr(b_rd[i], r_rd[i]);

                    rng = rng * 32'd1664525 + 32'd1013904223;
                    wo_req_valid[i] = (rng[3:0] < 4'd6);
                    b_wo[i]         = (rng[6:4] * 4) + i;
                    r_wo[i]         = {6'd0, rng[10:7]};
                    wo_req_addr[i]  = make_addr(b_wo[i], r_wo[i]);
                    wo_req_wdata[i] = make_pattern(cyc[7:0] ^ 8'h80, b_wo[i], r_wo[i]);
                    wo_req_strb[i]  = (rng[19:11] == 9'd0) ? 9'h1FF : rng[19:11];
                end

                for (int c = 0; c < 8; c++) begin
                    rng = rng * 32'd1664525 + 32'd1013904223;
                    dma_req_valid[c] = (rng[3:0] < 4'd9);
                    dma_req_write[c] = rng[4];
                    b_dma[c]         = (rng[6:5] * 8) + c;
                    r_dma[c]         = {6'd0, rng[10:7]};
                    dma_req_addr[c]  = make_addr(b_dma[c], r_dma[c]);
                    dma_req_wdata[c] = make_pattern(cyc[7:0] ^ 8'h40, b_dma[c], r_dma[c]);
                    dma_req_strb[c]  = (rng[19:11] == 9'd0) ? 9'h1FF : rng[19:11];
                end

                #1; // Let combinational arbitration settle

                // Snapshot expected 1-cycle read responses & update golden memory on writes
                exp_act_vld = 1'b0; exp_act_dat = '0;
                exp_wt_vld  = '0;   exp_wt_dat  = '0;
                exp_rd_vld  = '0;   exp_rd_dat  = '0;
                exp_cpu_vld = 1'b0; exp_cpu_dat = '0;
                exp_dma_vld = '0;   exp_dma_dat = '0;

                if (act_req_valid && act_req_ready) begin
                    exp_act_vld = 1'b1;
                    exp_act_dat = ref_mem[b_act][r_act];
                    total_grants++; total_reads++;
                end
                for (int k = 0; k < 16; k++) begin
                    if (wt_req_valid[k] && wt_req_ready[k]) begin
                        exp_wt_vld[k] = 1'b1;
                        exp_wt_dat[k] = ref_mem[b_wt[k]][r_wt[k]];
                        total_grants++; total_reads++;
                    end
                end
                for (int i = 0; i < 4; i++) begin
                    if (rd_req_valid[i] && rd_req_ready[i]) begin
                        exp_rd_vld[i] = 1'b1;
                        exp_rd_dat[i] = ref_mem[b_rd[i]][r_rd[i]];
                        total_grants++; total_reads++;
                    end
                end
                if (cpu_req_valid && cpu_req_ready) begin
                    total_grants++;
                    if (cpu_req_write) begin
                        apply_ref_write(b_cpu, r_cpu, cpu_req_wdata, cpu_req_strb);
                        total_writes++;
                    end else begin
                        exp_cpu_vld = 1'b1;
                        exp_cpu_dat = ref_mem[b_cpu][r_cpu];
                        total_reads++;
                    end
                end
                for (int i = 0; i < 4; i++) begin
                    if (wo_req_valid[i] && wo_req_ready[i]) begin
                        apply_ref_write(b_wo[i], r_wo[i], wo_req_wdata[i], wo_req_strb[i]);
                        total_grants++; total_writes++;
                    end
                end
                for (int c = 0; c < 8; c++) begin
                    if (dma_req_valid[c] && dma_req_ready[c]) begin
                        total_grants++;
                        if (dma_req_write[c]) begin
                            apply_ref_write(b_dma[c], r_dma[c], dma_req_wdata[c], dma_req_strb[c]);
                            total_writes++;
                        end else begin
                            exp_dma_vld[c] = 1'b1;
                            exp_dma_dat[c] = ref_mem[b_dma[c]][r_dma[c]];
                            total_reads++;
                        end
                    end
                end

                // Advance clock and verify all 1-cycle responses
                @(posedge clk);
                #1;

                check_bit($sformatf("T5 c=%0d act_vld", cyc), act_rsp_valid, exp_act_vld);
                if (exp_act_vld) check_eq72($sformatf("T5 c=%0d act_dat", cyc), act_rsp_rdata, exp_act_dat);

                check_bit($sformatf("T5 c=%0d cpu_vld", cyc), cpu_rsp_valid, exp_cpu_vld);
                if (exp_cpu_vld) check_eq72($sformatf("T5 c=%0d cpu_dat", cyc), cpu_rsp_rdata, exp_cpu_dat);

                for (int k = 0; k < 16; k++) begin
                    check_bit($sformatf("T5 c=%0d wt[%0d]_vld", cyc, k), wt_rsp_valid[k], exp_wt_vld[k]);
                    if (exp_wt_vld[k]) check_eq72($sformatf("T5 c=%0d wt[%0d]_dat", cyc, k), wt_rsp_rdata[k], exp_wt_dat[k]);
                end
                for (int i = 0; i < 4; i++) begin
                    check_bit($sformatf("T5 c=%0d rd[%0d]_vld", cyc, i), rd_rsp_valid[i], exp_rd_vld[i]);
                    if (exp_rd_vld[i]) check_eq72($sformatf("T5 c=%0d rd[%0d]_dat", cyc, i), rd_rsp_rdata[i], exp_rd_dat[i]);
                end
                for (int c = 0; c < 8; c++) begin
                    check_bit($sformatf("T5 c=%0d dma[%0d]_vld", cyc, c), dma_rsp_valid[c], exp_dma_vld[c]);
                    if (exp_dma_vld[c]) check_eq72($sformatf("T5 c=%0d dma[%0d]_dat", cyc, c), dma_rsp_rdata[c], exp_dma_dat[c]);
                end
            end

            $display("  -> TEST 5 done: 500 cycles, %0d total grants (%0d reads, %0d writes), errors=%0d",
                     total_grants, total_reads, total_writes, err_cnt);
        end

        // =====================================================================
        // FINAL SUMMARY
        // =====================================================================
        if (err_cnt == 0) begin
            $display("============================================================");
            $display("  [PASS] ALL TESTS PASSED FOR tcdm_interconnect_llm (0 errors)");
            $display("============================================================");
        end else begin
            $display("============================================================");
            $display("  [FAIL] tcdm_interconnect_llm FAILED with %0d errors", err_cnt);
            $display("============================================================");
            $fatal(1, "Simulation failed");
        end

        $finish;
    endtask

    initial begin
        run_all_tests();
    end

endmodule
