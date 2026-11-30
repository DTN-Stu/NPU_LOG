// =============================================================================
// Testbench: tb_log8llm_gemm_tiled.sv
// Description: Bit-Exact Verification of `log8llm_top` + `log8llm_tile_fsm`
//              against Python Golden Model `log8llm_gemm_model.py`:
//   [CASE A] Prefill N-Outer + Ping-Pong DMA (M=32, K=64, N=64 -> 2,048 FP16)
//   [CASE B] Decode Level-1 X-Stat + True Ping-Pong DMA (M=1, K=64, N=64 -> 64 FP16)
//   [CASE C] K-Split Raw O_32b Save + Pre-load (M=16, K=64, N=16, K_sub=32 -> 256 FP16)
//   100% driven by hardware `log8llm_tile_fsm` (ZERO manual fsm_* stimulus!)
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_gemm_tiled;

    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;

    logic clk = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk;

    int TEST_TH = 0;
    int overlap_cycles_a = 0;
    int overlap_cycles_b = 0;

    initial begin
        $dumpfile("tb_log8llm_gemm_tiled.fst");
        $dumpvars(0, tb_log8llm_gemm_tiled);
    end

    // Live hardware concurrency monitor: counts cycles where DMA & Tile FSM run SIMULTANEOUSLY!
    always_ff @(posedge clk) begin
        if (rst_n && !dut.dma_ready && dut.tile_fsm_busy) begin
            if (TEST_TH == 1) overlap_cycles_a <= overlap_cycles_a + 1;
            if (TEST_TH == 2) overlap_cycles_b <= overlap_cycles_b + 1;
        end
    end

    // DUT Signals (manual fsm_* tied off — 100% driven by internal u_tile_fsm!)
    logic                     csr_req_valid, csr_req_ready, csr_req_write;
    logic [11:0]              csr_req_addr;
    logic [31:0]              csr_req_wdata;
    logic                     csr_rsp_valid;
    logic [31:0]              csr_rsp_rdata;

    logic                     cpu_req_valid, cpu_req_ready, cpu_req_write;
    logic [ADDR_WIDTH-1:0]    cpu_req_addr;
    logic [DATA_WIDTH-1:0]    cpu_req_wdata;
    logic [STRB_WIDTH-1:0]    cpu_req_strb;
    logic                     cpu_rsp_valid;
    logic [DATA_WIDTH-1:0]    cpu_rsp_rdata;

    logic                     dram_req_valid, dram_req_ready, dram_req_write;
    logic [ADDR_WIDTH-1:0]    dram_req_addr;
    logic [DRAM_DATA_W-1:0]   dram_req_wdata;
    logic [DRAM_DATA_W/8-1:0] dram_req_strb;
    logic                     dram_rsp_valid;
    logic [DRAM_DATA_W-1:0]   dram_rsp_rdata;

    logic                     irq_done;

    log8llm_top #(
        .DATA_WIDTH    (DATA_WIDTH),
        .STRB_WIDTH    (STRB_WIDTH),
        .ADDR_WIDTH    (ADDR_WIDTH),
        .NUM_BANKS     (32),
        .BANK_DEPTH    (1024),
        .NUM_LANES     (16),
        .ACC_DEPTH     (16),
        .SFU_ALU_LANES (8),
        .DRAM_DATA_W   (DRAM_DATA_W),
        .ACC_USE_FF    (1'b0)
    ) dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .csr_req_valid_i      (csr_req_valid),
        .csr_req_ready_o      (csr_req_ready),
        .csr_req_write_i      (csr_req_write),
        .csr_req_addr_i       (csr_req_addr),
        .csr_req_wdata_i      (csr_req_wdata),
        .csr_rsp_valid_o      (csr_rsp_valid),
        .csr_rsp_rdata_o      (csr_rsp_rdata),
        .cpu_tcdm_req_valid_i (cpu_req_valid),
        .cpu_tcdm_req_ready_o (cpu_req_ready),
        .cpu_tcdm_req_addr_i  (cpu_req_addr),
        .cpu_tcdm_req_write_i (cpu_req_write),
        .cpu_tcdm_req_wdata_i (cpu_req_wdata),
        .cpu_tcdm_req_strb_i  (cpu_req_strb),
        .cpu_tcdm_rsp_valid_o (cpu_rsp_valid),
        .cpu_tcdm_rsp_rdata_o (cpu_rsp_rdata),
        .dram_req_valid_o     (dram_req_valid),
        .dram_req_ready_i     (dram_req_ready),
        .dram_req_addr_o      (dram_req_addr),
        .dram_req_write_o     (dram_req_write),
        .dram_req_wdata_o     (dram_req_wdata),
        .dram_req_strb_o      (dram_req_strb),
        .dram_rsp_valid_i     (dram_rsp_valid),
        .dram_rsp_rdata_i     (dram_rsp_rdata),
        .fsm_drain_req_i      (1'b0),
        .fsm_drain_ready_o    (),
        .fsm_drain_slot_i     (4'd0),
        .fsm_drain_clear_i    (1'b0),
        .fsm_acc_slot_i       (4'd0),
        .fsm_lane_mask_i      (16'hFFFF),
        .irq_done_o           (irq_done)
    );

    // =========================================================================
    // Mock 512-bit DRAM (32 KB, 1-cycle latency)
    // =========================================================================
    logic [7:0] dram_mem [0:32767];
    assign dram_req_ready = 1'b1;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready) begin
                logic [14:0] base_b;
                base_b = {dram_req_addr[14:6], 6'd0};
                if (dram_req_write) begin
                    for (int b = 0; b < 64; b++)
                        if (dram_req_strb[b])
                            dram_mem[base_b + b[14:0]] <= dram_req_wdata[b*8 +: 8];
                end else begin
                    dram_rsp_valid <= 1'b1;
                    for (int b = 0; b < 64; b++)
                        dram_rsp_rdata[b*8 +: 8] <= dram_mem[base_b + b[14:0]];
                end
            end
        end
    end

    // Hex vector arrays loaded from Python golden model
    logic [71:0] pref_x [0:127];    // 32 * 4
    logic [71:0] pref_w [0:255];    // 4 * 4 * 16
    logic [15:0] pref_y [0:2047];   // 32 * 64

    logic [71:0] dec_x  [0:3];      // 1 * 4
    logic [71:0] dec_w  [0:255];    // 4 * 4 * 16
    logic [15:0] dec_y  [0:63];     // 1 * 64

    logic [71:0] ksp_x  [0:63];     // 16 * 4
    logic [71:0] ksp_w  [0:63];     // 1 * 4 * 16
    logic [15:0] ksp_y  [0:255];    // 16 * 16

    int err_cnt = 0;

    // Helper Tasks
    task automatic csr_write(input logic [11:0] addr, input logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1; csr_req_write = 1'b1;
        csr_req_addr  = addr; csr_req_wdata = data;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0; csr_req_write = 1'b0;
    endtask

    task automatic csr_read(input logic [11:0] addr, output logic [31:0] data);
        @(negedge clk);
        csr_req_valid = 1'b1; csr_req_write = 1'b0; csr_req_addr = addr;
        @(posedge clk);
        @(negedge clk);
        csr_req_valid = 1'b0;
        data = csr_rsp_rdata;
    endtask

    task automatic cpu_write72(input logic [31:0] addr, input logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1; cpu_req_write = 1'b1;
        cpu_req_addr  = addr; cpu_req_wdata = data; cpu_req_strb = 9'h1FF;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0; cpu_req_write = 1'b0;
    endtask

    task automatic cpu_read72(input logic [31:0] addr, output logic [71:0] data);
        @(negedge clk);
        cpu_req_valid = 1'b1; cpu_req_write = 1'b0;
        cpu_req_addr  = addr; cpu_req_strb  = 9'h000;
        do @(posedge clk); while (!cpu_req_ready);
        @(negedge clk);
        cpu_req_valid = 1'b0;
        @(posedge clk);
        data = cpu_rsp_rdata;
    endtask

    task automatic wait_status_clear(input logic [31:0] mask, input int max_cyc, input string tag);
        logic [31:0] st;
        int cyc = 0;
        repeat (2) @(posedge clk);
        do begin
            csr_read(12'h008, st);
            cyc++;
            if (cyc > max_cyc) begin
                $display("[FAIL] Timeout waiting for %s (status=0x%08x)", tag, st);
                err_cnt++;
                return;
            end
        end while ((st & mask) != 32'd0);
    endtask

    // Pack 72-bit packets contiguously (9B each) into DRAM starting at dram_base
    task automatic load_w_to_dram(
        input int dram_base,
        input int start_pkt,
        input int num_pkts,
        input logic is_decode
    );
        for (int i = 0; i < num_pkts; i++) begin
            logic [71:0] pkt;
            pkt = is_decode ? dec_w[start_pkt + i] : pref_w[start_pkt + i];
            for (int b = 0; b < 9; b++) begin
                dram_mem[dram_base + i*9 + b] = pkt[b*8 +: 8];
            end
        end
    endtask

    // Pack 72-bit X_tile[m_blk] (4 k_blocks x 16 tokens = 64 pkts = 576B) into DRAM
    task automatic load_x_tile_to_dram(input int dram_base, input int m_blk);
        int idx = 0;
        for (int kb = 0; kb < 4; kb++) begin
            for (int tok = 0; tok < 16; tok++) begin
                logic [71:0] pkt;
                pkt = pref_x[(m_blk*16 + tok)*4 + kb];
                for (int b = 0; b < 9; b++) begin
                    dram_mem[dram_base + idx*9 + b] = pkt[b*8 +: 8];
                end
                idx++;
            end
        end
    endtask

    // Launch DMA DRAM->TCDM (dir=0: contiguous +0x10 inside target Cluster)
    task automatic start_dma_fill(input logic [31:0] dram_addr, input logic [31:0] tcdm_addr, input int nbytes);
        csr_write(12'h010, 32'd0);
        csr_write(12'h014, dram_addr);
        csr_write(12'h018, tcdm_addr);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001); // bit [0] = DMA start
    endtask

    // Configure DMA CSRs without launching yet (for simultaneous 32'h0201 Async launch!)
    task automatic prep_dma_fill(input logic [31:0] dram_addr, input logic [31:0] tcdm_addr, input int nbytes);
        csr_write(12'h010, 32'd0);
        csr_write(12'h014, dram_addr);
        csr_write(12'h018, tcdm_addr);
        csr_write(12'h01C, nbytes);
    endtask

    // =========================================================================
    // Main Verification Suite
    // =========================================================================
    initial begin
        $readmemh("sim_vecs/prefill_x.hex",      pref_x);
        $readmemh("sim_vecs/prefill_w.hex",      pref_w);
        $readmemh("sim_vecs/prefill_y_gold.hex", pref_y);

        $readmemh("sim_vecs/decode_x.hex",       dec_x);
        $readmemh("sim_vecs/decode_w.hex",       dec_w);
        $readmemh("sim_vecs/decode_y_gold.hex",  dec_y);

        $readmemh("sim_vecs/ksplit_x.hex",       ksp_x);
        $readmemh("sim_vecs/ksplit_w.hex",       ksp_w);
        $readmemh("sim_vecs/ksplit_y_gold.hex",  ksp_y);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;
        for (int i = 0; i < 32768; i++) dram_mem[i] = 8'd0;

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // CASE A: Prefill Dynamic N-Outer + 100% Async Ping-Pong DMA (0 cpu_write72!)
        //   M=32, K=64, N=64 -> N_sub=32 (2 N-tiles/Cluster), M_tile=16
        //   BOTH W_sub and X_tile are loaded from DRAM via Async DMA in parallel
        //   with `u_tile_fsm` using simultaneous trigger `csr[0x00] = 32'h0201`!
        // =====================================================================
        TEST_TH = 1;
        $display("\n=== [CASE A] Prefill N-Outer + 100%% Async Ping-Pong DMA (M=32, K=64, N=64) ===");
        begin
            int case_err = 0;
            // Place ALL W_sub & X_tile in DRAM (0 CPU TCDM writes!)
            load_w_to_dram(16'h0000,   0, 128, 1'b0); // W_sub[0] (1,152 B)
            load_w_to_dram(16'h1000, 128, 128, 1'b0); // W_sub[1] (1,152 B)
            load_x_tile_to_dram(16'h4000, 0);         // X_tile[0] (576 B)
            load_x_tile_to_dram(16'h4800, 1);         // X_tile[1] (576 B)

            // Bootstrap: DMA preload W_sub[0] -> Cluster A @ 0x00000 & X_tile[0] -> Cluster B @ 0x42000
            start_dma_fill(32'h0000, 32'h00000, 1152);
            wait_status_clear(32'h0004, 300, "Case A Bootstrap DMA W_sub[0]");
            start_dma_fill(32'h4000, 32'h42000, 576);
            wait_status_clear(32'h0004, 300, "Case A Bootstrap DMA X_tile[0]");

            // N-OUTER LOOP: n_blk=0 (W in Cluster A) -> n_blk=1 (W in Cluster B)
            for (int n_blk = 0; n_blk < 2; n_blk++) begin
                logic [31:0] w_base  = (n_blk == 0) ? 32'h00000 : 32'h40000;
                logic [31:0] x_slot0 = (n_blk == 0) ? 32'h42000 : 32'h02000;
                logic [31:0] x_slot1 = (n_blk == 0) ? 32'h42800 : 32'h02800;
                logic [31:0] y_slot0 = (n_blk == 0) ? 32'h44000 : 32'h04000;
                logic [31:0] y_slot1 = (n_blk == 0) ? 32'h44800 : 32'h04800;

                // At start of n_blk==1, load X_tile[0] into Cluster A @ 0x02000 via DMA
                if (n_blk == 1) begin
                    start_dma_fill(32'h4000, x_slot0, 576);
                    wait_status_clear(32'h0004, 300, "Case A DMA X_tile[0] -> Cluster A");
                end

                for (int m_blk = 0; m_blk < 2; m_blk++) begin
                    logic [31:0] x_base = (m_blk == 0) ? x_slot0 : x_slot1;
                    logic [31:0] y_base = (m_blk == 0) ? y_slot0 : y_slot1;

                    // Configure Streamers & Tile FSM
                    csr_write(12'h004, 32'hFFFF_0000);
                    csr_write(12'h0B0, 32'd0);
                    csr_write(12'h020, w_base);  csr_write(12'h024, 32'd16);
                    csr_write(12'h028, 32'd4);   csr_write(12'h02C, 32'h100);
                    csr_write(12'h030, 32'd2);   csr_write(12'h034, 32'h100);
                    csr_write(12'h040, x_base);  csr_write(12'h044, 32'd16);
                    csr_write(12'h048, 32'h10);  csr_write(12'h04C, 32'd4);
                    csr_write(12'h050, 32'h100); csr_write(12'h054, 32'd2);
                    csr_write(12'h080, 32'd1);   csr_write(12'h084, y_base);
                    csr_write(12'h088, 32'd32);  csr_write(12'h08C, 32'h40);
                    csr_write(12'h0C0, {1'b0, 1'b0, 9'd0, 5'd16, 16'hFFFF});
                    csr_write(12'h0C4, {16'd2, 16'd4});

                    // ASYNC DOUBLE-BUFFERING: launch DMA + Tile FSM IN THE EXACT SAME CYCLE!
                    if (m_blk == 0) begin
                        // Compute m_blk=0 while Async DMA preloads X_tile[1] into x_slot1!
                        prep_dma_fill(32'h4800, x_slot1, 576);
                        csr_write(12'h000, 32'h0201); // SIMULTANEOUS tile_start + dma_start!
                        wait_status_clear(32'h0404, 500, "Case A Async (Compute m0 || DMA X1)");
                    end else if (n_blk == 0) begin
                        // Compute (n0, m1) on Cluster A while Async DMA preloads W_sub[1] -> Cluster B!
                        prep_dma_fill(32'h1000, 32'h40000, 1152);
                        csr_write(12'h000, 32'h0201); // SIMULTANEOUS tile_start + dma_start!
                        wait_status_clear(32'h0404, 500, "Case A Async (Compute n0m1 || DMA W1)");
                    end else begin
                        // Final tile (n1, m1): compute only
                        csr_write(12'h000, 32'h0200);
                        wait_status_clear(32'h0400, 500, "Case A Final Tile (n1, m1)");
                    end
                end

                // Verify all 1,024 FP16 outputs for this n_blk (both m_blk=0 & m_blk=1)
                for (int m_blk = 0; m_blk < 2; m_blk++) begin
                    logic [31:0] y_base = (m_blk == 0) ? y_slot0 : y_slot1;
                    for (int nt = 0; nt < 2; nt++) begin
                        for (int tok = 0; tok < 16; tok++) begin
                            int vec_idx = nt * 16 + tok;
                            for (int w = 0; w < 4; w++) begin
                                logic [71:0] rd_w;
                                cpu_read72(y_base + (vec_idx << 6) + (w << 4), rd_w);
                                for (int e = 0; e < 4; e++) begin
                                    int m_g = m_blk * 16 + tok;
                                    int n_g = n_blk * 32 + nt * 16 + w * 4 + e;
                                    logic [15:0] got_h = rd_w[e*16 +: 16];
                                    logic [15:0] exp_h = pref_y[m_g * 64 + n_g];
                                    if (got_h !== exp_h) begin
                                        if (case_err < 5)
                                            $display("[FAIL] Case A Y[%0d,%0d]: got 0x%04x exp 0x%04x",
                                                     m_g, n_g, got_h, exp_h);
                                        case_err++;
                                        err_cnt++;
                                    end
                                end
                            end
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE A: 2,048 / 2,048 FP16 BIT-EXACT! (True Async DMA||MAC overlap = %0d cycles)",
                         overlap_cycles_a);
        end

        // =====================================================================
        // CASE B: Decode Level-1 X-Stat + True Ping-Pong DMA (M=1, K=64, N=64)
        // =====================================================================
        TEST_TH = 2;
        $display("\n=== [CASE B] Decode M=1 + Simultaneous Ping-Pong DMA + Rolling Drain (64 FP16) ===");
        begin
            int case_err = 0;
            load_w_to_dram(16'h2000,   0, 128, 1'b1);
            load_w_to_dram(16'h3000, 128, 128, 1'b1);

            // Mirror tiny X (4 packets = 36 B) in BOTH Cluster A (0x02000) & Cluster B (0x42000)
            for (int kb = 0; kb < 4; kb++) begin
                cpu_write72(32'h02000 + (kb << 4), dec_x[kb]);
                cpu_write72(32'h42000 + (kb << 4), dec_x[kb]);
            end

            // Load W_sub[0] into Cluster A @ 0x00000
            start_dma_fill(32'h2000, 32'h00000, 1152);
            wait_status_clear(32'h0004, 300, "Case B DMA W_sub[0]");

            for (int n_blk = 0; n_blk < 2; n_blk++) begin
                logic [31:0] w_base = (n_blk == 0) ? 32'h00000 : 32'h40000;
                logic [31:0] x_base = (n_blk == 0) ? 32'h42000 : 32'h02000;
                logic [31:0] y_base = (n_blk == 0) ? 32'h44000 : 32'h04000;

                // Configure Decode Tile (M=1, rep=1, kblks=4, ntiles=2)
                csr_write(12'h004, 32'hFFFF_0000);
                csr_write(12'h0B0, 32'd0);
                csr_write(12'h020, w_base);  csr_write(12'h024, 32'd1);
                csr_write(12'h028, 32'd4);   csr_write(12'h02C, 32'h100);
                csr_write(12'h030, 32'd2);   csr_write(12'h034, 32'h100);
                csr_write(12'h040, x_base);  csr_write(12'h044, 32'd1);
                csr_write(12'h048, 32'h10);  csr_write(12'h04C, 32'd4);
                csr_write(12'h050, 32'h10);  csr_write(12'h054, 32'd2);
                csr_write(12'h080, 32'd1);   csr_write(12'h084, y_base);
                csr_write(12'h088, 32'd2);   csr_write(12'h08C, 32'h40);
                csr_write(12'h0C0, {1'b0, 1'b0, 9'd0, 5'd1, 16'hFFFF});
                csr_write(12'h0C4, {16'd2, 16'd4});

                // SIMULTANEOUS TRUE PING-PONG: launch DMA(W_sub[1]->Cluster B) + TileFSM(W_sub[0] on Cluster A)!
                if (n_blk == 0) begin
                    csr_write(12'h010, 32'd0);
                    csr_write(12'h014, 32'h3000);
                    csr_write(12'h018, 32'h40000);
                    csr_write(12'h01C, 32'd1152);
                    csr_write(12'h000, 32'h0201); // SIMULTANEOUS bit[9]=tile_start + bit[0]=dma_start!
                    wait_status_clear(32'h0404, 500, "Case B Simultaneous Ping-Pong");
                end else begin
                    csr_write(12'h000, 32'h0200);
                    wait_status_clear(32'h0400, 500, "Case B Tile FSM n_blk=1");
                end

                // Check 2 N-tiles x 16 lanes = 32 FP16 outputs
                for (int nt = 0; nt < 2; nt++) begin
                    for (int w = 0; w < 4; w++) begin
                        logic [71:0] rd_w;
                        cpu_read72(y_base + (nt << 6) + (w << 4), rd_w);
                        for (int e = 0; e < 4; e++) begin
                            int n_g = n_blk * 32 + nt * 16 + w * 4 + e;
                            logic [15:0] got_h = rd_w[e*16 +: 16];
                            logic [15:0] exp_h = dec_y[n_g];
                            if (got_h !== exp_h) begin
                                $display("[FAIL] Case B Y[0,%0d]: got 0x%04x exp 0x%04x",
                                         n_g, got_h, exp_h);
                                case_err++;
                                err_cnt++;
                            end
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE B: 64 / 64 Decode FP16 BIT-EXACT! (True Async DMA||MAC overlap = %0d cycles)",
                         overlap_cycles_b);
        end

        // =====================================================================
        // CASE C: K-Split Raw O_32b Save + Pre-load (M=16, K=64, N=16, K_sub=32)
        // =====================================================================
        TEST_TH = 3;
        $display("\n=== [CASE C] K-Split Raw O_32b Save & Pre-load (M=16, K=64->2x32, N=16 -> 256 FP16) ===");
        begin
            int case_err = 0;
            // Load X (16 toks x 4 k_blks) @ 0x42000, W (4 k_blks x 16 lanes) @ 0x00000
            for (int kb = 0; kb < 4; kb++) begin
                for (int tok = 0; tok < 16; tok++)
                    cpu_write72(32'h42000 + (kb << 8) + (tok << 4), ksp_x[tok*4 + kb]);
                for (int l = 0; l < 16; l++)
                    cpu_write72(32'h00000 + (kb << 8) + (l << 4),   ksp_w[kb*16 + l]);
            end

            // Split 0 (kb=0..1): preload=0, raw_o32=1 -> saves 32 beats (1 KB) to TCDM @ 0x45000
            csr_write(12'h004, 32'hFFFF_0000);
            csr_write(12'h0B0, 32'd0);
            csr_write(12'h020, 32'h00000); csr_write(12'h024, 32'd16);
            csr_write(12'h028, 32'd2);     csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);     csr_write(12'h034, 32'h100);
            csr_write(12'h040, 32'h42000); csr_write(12'h044, 32'd16);
            csr_write(12'h048, 32'h10);    csr_write(12'h04C, 32'd2);
            csr_write(12'h050, 32'h100);   csr_write(12'h054, 32'd1);
            csr_write(12'h080, 32'd1);     csr_write(12'h084, 32'h45000);
            csr_write(12'h088, 32'd32);    csr_write(12'h08C, 32'h40); // 16 slots x 2 beats
            csr_write(12'h0C0, {1'b1, 1'b0, 9'd0, 5'd16, 16'hFFFF});  // raw_o32=1, preload=0
            csr_write(12'h0C4, {16'd1, 16'd2});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 500, "Case C K-Split 0 (Raw O_32b Save)");

            // Split 1 (kb=2..3): preload=1 (reads @ 0x45000, 32 beats), raw_o32=0 -> final FP16 @ 0x46000
            csr_write(12'h060, 32'd0);     csr_write(12'h064, 32'h45000);
            csr_write(12'h068, 32'd32);    csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h020, 32'h00200); // kb=2..3 of W
            csr_write(12'h040, 32'h42200); // kb=2..3 of X
            csr_write(12'h084, 32'h46000); csr_write(12'h088, 32'd16); // 16 FP16 vectors
            csr_write(12'h0C0, {1'b0, 1'b1, 9'd0, 5'd16, 16'hFFFF});   // raw_o32=0, preload=1
            csr_write(12'h0C4, {16'd1, 16'd2});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 500, "Case C K-Split 1 (Pre-load + Final FP16)");

            for (int tok = 0; tok < 16; tok++) begin
                for (int w = 0; w < 4; w++) begin
                    logic [71:0] rd_w;
                    cpu_read72(32'h46000 + (tok << 6) + (w << 4), rd_w);
                    for (int e = 0; e < 4; e++) begin
                        int n_g = w * 4 + e;
                        logic [15:0] got_h = rd_w[e*16 +: 16];
                        logic [15:0] exp_h = ksp_y[tok * 16 + n_g];
                        if (got_h !== exp_h) begin
                            if (case_err < 5)
                                $display("[FAIL] Case C Y[%0d,%0d]: got 0x%04x exp 0x%04x",
                                         tok, n_g, got_h, exp_h);
                            case_err++;
                            err_cnt++;
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE C: 256 / 256 K-Split FP16 outputs 100%% BIT-EXACT vs Python!");
        end

        $display("\n=====================================================================");
        if (err_cnt == 0)
            $display("  ALL 2,368 TILED GEMM OUTPUTS PASSED 100%% BIT-EXACT! (0 ERRORS)");
        else
            $display("  TILED GEMM VERIFICATION FAILED WITH %0d ERROR(S)!", err_cnt);
        $display("=====================================================================\n");
        $finish;
    end

endmodule
