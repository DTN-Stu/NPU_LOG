// =============================================================================
// Testbench: tb_log8llm_llm_bench.sv
// Description: Real-Scale Llama-3.2-1B GEMM Benchmark (K=2048, N=2048)
//   - Benchmark 1 (Prefill): M=64, K=2048, N=2048 (1,048,576 ideal MAC cycles)
//       N-Outer Dynamic Tiling: N_sub=64 (4 N-tiles = 72 KB / Cluster), M_tile=16
//       Full Time-Multiplexed Async DMA Read + DMA Write overlapped with MAC!
//   - Benchmark 2 (Decode):  M=1,  K=2048, N=2048 (16,384 ideal MAC cycles)
//       Level-1 X-Stationary + Async Ping-Pong DMA Read + DMA Write!
//   - Reports exact cycle breakdown, MAC PE util, DMA util, Bandwidth @ 500 MHz,
//     and supports programmable DRAM bandwidth throttling (default = Max DMA BW).
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_llm_bench;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;

    // Real Llama-3.2-1B q_proj / o_proj dimensions (K=2048, N=2048)
    localparam int K_DIM       = 2048;
    localparam int N_DIM       = 2048;
    localparam int K_BLKS      = K_DIM / 16;          // 128
    localparam int NT_PER_SUB  = 4;                   // 4 N-tiles = 64 cols / Cluster
    localparam int N_SUB       = NT_PER_SUB * 16;     // 64
    localparam int NUM_N_SUB   = N_DIM / N_SUB;       // 32
    localparam int M_PREFILL   = 64;                  // 4 M-tiles (16 tok each)
    localparam int NUM_M_BLK   = M_PREFILL / 16;      // 4

    // Exact byte sizes (72-bit = 9B per TCDM word)
    localparam int W_SUB_BYTES  = NT_PER_SUB * K_BLKS * 16 * 9; // 73,728 B (72 KB)
    localparam int X_TILE_BYTES = 16 * K_BLKS * 9;              // 18,432 B (18 KB)
    localparam int Y_PREF_BYTES = NT_PER_SUB * 16 * 4 * 9;      //  2,304 B (FP16)
    localparam int X_DEC_BYTES  = 1 * K_BLKS * 9;               //  1,152 B
    localparam int Y_DEC_BYTES  = NT_PER_SUB * 1 * 4 * 9;       //    144 B

    // Runtime DRAM Bandwidth Throttle (Token-Bucket @ 500 MHz, Peak = 32,000 MB/s)
    // Override at runtime without recompiling: ./obj_dir/sim +DRAM_BW_MBPS=25600
    localparam int BW_PEAK_MBPS = 32000;
    localparam int TOKEN_CAP    = BW_PEAK_MBPS * 2;
    int bw_target_mbps = 32000;

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk;

    // Profiler
    int   BENCH_ID = 0;
    logic prof_en  = 1'b0;

    typedef struct {
        longint total_cyc;
        longint mac_active_cyc;
        longint dma_active_cyc;
        longint dma_rd_cyc;
        longint dma_wr_cyc;
        longint both_pe_dma_cyc;
        longint pe_only_cyc;
        longint dma_only_cyc;
        longint both_idle_cyc;
        longint fsm_drain_idle_cyc;
        longint full_sys_idle_cyc;
        longint overlap_rd_fsm_cyc;
        longint overlap_wr_fsm_cyc;
        longint dram_rd_beats;
        longint dram_wr_beats;
    } bench_prof_t;

    bench_prof_t prof_pref, prof_dec;

    // DUT signals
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
    // Fast Procedural 512-bit DRAM Model (Zero-Memory, Token-Bucket BW Throttle)
    // =========================================================================
    int tokens_q;
    assign dram_req_ready = (bw_target_mbps >= BW_PEAK_MBPS) ? 1'b1 : (tokens_q >= BW_PEAK_MBPS);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tokens_q       <= TOKEN_CAP;
            dram_rsp_valid <= 1'b0;
            dram_rsp_rdata <= '0;
        end else begin
            int nxt_tok;
            nxt_tok = tokens_q + bw_target_mbps;
            if (dram_req_valid && dram_req_ready) nxt_tok = nxt_tok - BW_PEAK_MBPS;
            if (nxt_tok > TOKEN_CAP)              nxt_tok = TOKEN_CAP;
            tokens_q <= nxt_tok;

            dram_rsp_valid <= 1'b0;
            if (dram_req_valid && dram_req_ready && !dram_req_write) begin
                dram_rsp_valid <= 1'b1;
                // Deterministic non-zero Log8-FP4 pattern (valid scale + codes)
                for (int w = 0; w < 16; w++)
                    dram_rsp_rdata[w*32 +: 32] <= dram_req_addr ^ (32'h1234_5678 + w);
            end
        end
    end

    // Live Cycle-Accurate Profiler
    always_ff @(posedge clk) begin
        if (rst_n && prof_en) begin
            logic pe_act, dma_act, fsm_act, dr_rd, dr_wr;
            pe_act  = dut.u_core.mac_fire_o;
            dma_act = !dut.dma_ready;
            fsm_act = dut.tile_fsm_busy;
            dr_rd   = dram_req_valid && dram_req_ready && !dram_req_write;
            dr_wr   = dram_req_valid && dram_req_ready &&  dram_req_write;

            if (BENCH_ID == 1) begin
                prof_pref.total_cyc <= prof_pref.total_cyc + 1;
                if (pe_act) prof_pref.mac_active_cyc <= prof_pref.mac_active_cyc + 1;
                if (dr_rd)  prof_pref.dram_rd_beats  <= prof_pref.dram_rd_beats + 1;
                if (dr_wr)  prof_pref.dram_wr_beats  <= prof_pref.dram_wr_beats + 1;
                if (dma_act) begin
                    prof_pref.dma_active_cyc <= prof_pref.dma_active_cyc + 1;
                    if (!dut.csr_dma_dir_q[0]) prof_pref.dma_rd_cyc <= prof_pref.dma_rd_cyc + 1;
                    else                       prof_pref.dma_wr_cyc <= prof_pref.dma_wr_cyc + 1;
                end
                if (pe_act && dma_act)        prof_pref.both_pe_dma_cyc <= prof_pref.both_pe_dma_cyc + 1;
                else if (pe_act && !dma_act)  prof_pref.pe_only_cyc     <= prof_pref.pe_only_cyc + 1;
                else if (!pe_act && dma_act)  prof_pref.dma_only_cyc    <= prof_pref.dma_only_cyc + 1;
                else begin
                    prof_pref.both_idle_cyc <= prof_pref.both_idle_cyc + 1;
                    if (fsm_act) prof_pref.fsm_drain_idle_cyc <= prof_pref.fsm_drain_idle_cyc + 1;
                    else         prof_pref.full_sys_idle_cyc  <= prof_pref.full_sys_idle_cyc + 1;
                end
                if (dma_act && fsm_act) begin
                    if (!dut.csr_dma_dir_q[0]) prof_pref.overlap_rd_fsm_cyc <= prof_pref.overlap_rd_fsm_cyc + 1;
                    else                       prof_pref.overlap_wr_fsm_cyc <= prof_pref.overlap_wr_fsm_cyc + 1;
                end
            end else if (BENCH_ID == 2) begin
                prof_dec.total_cyc <= prof_dec.total_cyc + 1;
                if (pe_act) prof_dec.mac_active_cyc <= prof_dec.mac_active_cyc + 1;
                if (dr_rd)  prof_dec.dram_rd_beats  <= prof_dec.dram_rd_beats + 1;
                if (dr_wr)  prof_dec.dram_wr_beats  <= prof_dec.dram_wr_beats + 1;
                if (dma_act) begin
                    prof_dec.dma_active_cyc <= prof_dec.dma_active_cyc + 1;
                    if (!dut.csr_dma_dir_q[0]) prof_dec.dma_rd_cyc <= prof_dec.dma_rd_cyc + 1;
                    else                       prof_dec.dma_wr_cyc <= prof_dec.dma_wr_cyc + 1;
                end
                if (pe_act && dma_act)        prof_dec.both_pe_dma_cyc <= prof_dec.both_pe_dma_cyc + 1;
                else if (pe_act && !dma_act)  prof_dec.pe_only_cyc     <= prof_dec.pe_only_cyc + 1;
                else if (!pe_act && dma_act)  prof_dec.dma_only_cyc    <= prof_dec.dma_only_cyc + 1;
                else begin
                    prof_dec.both_idle_cyc <= prof_dec.both_idle_cyc + 1;
                    if (fsm_act) prof_dec.fsm_drain_idle_cyc <= prof_dec.fsm_drain_idle_cyc + 1;
                    else         prof_dec.full_sys_idle_cyc  <= prof_dec.full_sys_idle_cyc + 1;
                end
                if (dma_act && fsm_act) begin
                    if (!dut.csr_dma_dir_q[0]) prof_dec.overlap_rd_fsm_cyc <= prof_dec.overlap_rd_fsm_cyc + 1;
                    else                       prof_dec.overlap_wr_fsm_cyc <= prof_dec.overlap_wr_fsm_cyc + 1;
                end
            end
        end
    end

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

    task automatic wait_status_clear(input logic [31:0] mask, input int max_cyc, input string tag);
        logic [31:0] st;
        int cyc = 0;
        repeat (2) @(posedge clk);
        do begin
            csr_read(12'h008, st);
            cyc++;
            if (cyc > max_cyc) begin
                $display("[FAIL] Timeout waiting for %s (status=0x%08x)", tag, st);
                $finish;
            end
        end while ((st & mask) != 32'd0);
    endtask

    task automatic start_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001);
    endtask

    task automatic prep_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
    endtask

    task automatic print_report(input string title, input bench_prof_t p, input longint ideal_mac_cyc);
        real tot, mac_u, dma_u, both_p, pe_o, dma_o, idl_p, fsm_p, csr_p;
        real rd_gbs_active, wr_gbs_active, avg_dram_gbs, gops_500m;
        tot = real'(p.total_cyc);
        mac_u  = 100.0 * real'(p.mac_active_cyc)     / tot;
        dma_u  = 100.0 * real'(p.dma_active_cyc)     / tot;
        both_p = 100.0 * real'(p.both_pe_dma_cyc)    / tot;
        pe_o   = 100.0 * real'(p.pe_only_cyc)        / tot;
        dma_o  = 100.0 * real'(p.dma_only_cyc)       / tot;
        idl_p  = 100.0 * real'(p.both_idle_cyc)      / tot;
        fsm_p  = 100.0 * real'(p.fsm_drain_idle_cyc) / tot;
        csr_p  = 100.0 * real'(p.full_sys_idle_cyc)  / tot;
        rd_gbs_active = (p.dma_rd_cyc > 0) ? (real'(p.dram_rd_beats) * 64.0 / real'(p.dma_rd_cyc) * 0.5) : 0.0;
        wr_gbs_active = (p.dma_wr_cyc > 0) ? (real'(p.dram_wr_beats) * 64.0 / real'(p.dma_wr_cyc) * 0.5) : 0.0;
        avg_dram_gbs  = real'(p.dram_rd_beats + p.dram_wr_beats) * 64.0 / tot * 0.5;
        gops_500m     = real'(p.mac_active_cyc) * 512.0 / tot * 0.5; // 256 MAC = 512 Ops/cyc @ 0.5 GHz

        $display("\n+========================================================================+");
        $display("| %-70s |", title);
        $display("+========================================================================+");
        $display("| Total Measured Cycles             : %9d cyc (100.00%%)            |", p.total_cyc);
        $display("|   1) BOTH DMA & MAC PE Active     : %9d cyc (%6.2f%%)            |", p.both_pe_dma_cyc, both_p);
        $display("|   2) MAC PE Only (DMA Idle)       : %9d cyc (%6.2f%%)            |", p.pe_only_cyc, pe_o);
        $display("|   3) DMA Only (MAC PE Idle)       : %9d cyc (%6.2f%%)            |", p.dma_only_cyc, dma_o);
        $display("|   4) BOTH DMA & MAC PE IDLE       : %9d cyc (%6.2f%%)            |", p.both_idle_cyc, idl_p);
        $display("|        - TileFSM Launch/Drain     : %9d cyc (%6.2f%%)            |", p.fsm_drain_idle_cyc, fsm_p);
        $display("|        - Full IDLE (CSR Config)   : %9d cyc (%6.2f%%)            |", p.full_sys_idle_cyc, csr_p);
        $display("+------------------------------------------------------------------------+");
        $display("| MAC PE Active / Ideal             : %9d / %9d (%6.2f%% util) |", p.mac_active_cyc, ideal_mac_cyc, mac_u);
        $display("| DMA Active (RD + WR)              : %9d (%7d + %6d, %5.2f%%) |", p.dma_active_cyc, p.dma_rd_cyc, p.dma_wr_cyc, dma_u);
        $display("| DMA || TileFSM Overlap (RD / WR)  : %9d RD / %9d WR cyc      |", p.overlap_rd_fsm_cyc, p.overlap_wr_fsm_cyc);
        $display("| DRAM Traffic (RD / WR Beats 64B)  : %9d RD / %9d WR          |", p.dram_rd_beats, p.dram_wr_beats);
        $display("| Active DMA BW @ 500 MHz (RD / WR) : %6.2f GB/s RD | %6.2f GB/s WR       |", rd_gbs_active, wr_gbs_active);
        $display("| Sustained @ 500 MHz               : %6.2f GOPS  | %6.2f GB/s avg DRAM |", gops_500m, avg_dram_gbs);
        $display("| Bottleneck Verdict                : %-34s |",
                 (mac_u > 80.0) ? "COMPUTE-BOUND (MAC Array Saturated)" : "MEMORY-BOUND (DRAM/DMA Limited)");
        $display("+========================================================================+");
    endtask

    // =========================================================================
    // Main Real-Scale Benchmark Sequence
    // =========================================================================
    initial begin
        void'($value$plusargs("DRAM_BW_MBPS=%d", bw_target_mbps));
        $display("\n>>> [CONFIG] Running Llama-3.2-1B Benchmark @ 500 MHz | DRAM_BW = %.1f GB/s (%0d MB/s) <<<",
                 real'(bw_target_mbps) / 1000.0, bw_target_mbps);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // BENCHMARK 1: LLAMA-3.2-1B PREFILL (M=64, K=2048, N=2048)
        //   N_sub=64 (4 N-tiles = 72 KB / Cluster), M_tile=16 -> 32 N_sub x 4 M_blk
        // =====================================================================
        BENCH_ID  = 1;
        prof_pref = '{default: 0};
        prof_en   = 1'b1;

        // Static CSRs programmed ONCE before the layer (no redundant writes per tile!)
        csr_write(12'h004, 32'hFFFF_0000);
        csr_write(12'h0B0, 32'd0);
        csr_write(12'h024, 32'd16);          // wt rep = 16 tokens
        csr_write(12'h028, K_BLKS);          // wt kblks = 128
        csr_write(12'h02C, 32'h100);         // wt kstride
        csr_write(12'h030, NT_PER_SUB);      // wt ntiles = 4
        csr_write(12'h034, 32'h100);         // wt tile_step
        csr_write(12'h044, 32'd16);          // act toks = 16
        csr_write(12'h048, 32'h10);          // act tstride
        csr_write(12'h04C, K_BLKS);          // act kblks = 128
        csr_write(12'h050, 32'h100);         // act kstride
        csr_write(12'h054, NT_PER_SUB);      // act ntiles = 4
        csr_write(12'h080, 32'd1);           // wo MODE_FP16
        csr_write(12'h088, NT_PER_SUB * 16); // 64 FP16 vectors
        csr_write(12'h08C, 32'h40);          // wo lstride
        csr_write(12'h0C0, {1'b0, 1'b0, 9'd0, 5'd16, 16'hFFFF});
        csr_write(12'h0C4, {16'(NT_PER_SUB), 16'(K_BLKS)});

        // Bootstrap: preload W_sub[0] -> Cluster A (0x00000) & X_tile[0] -> Cluster B (0x60000)
        start_dma(1'b0, 32'h0000_0000, 32'h00000, W_SUB_BYTES);
        wait_status_clear(32'h0004, 50000, "Prefill Bootstrap W0");
        start_dma(1'b0, 32'h0100_0000, 32'h60000, X_TILE_BYTES);
        wait_status_clear(32'h0004, 50000, "Prefill Bootstrap X0");

        for (int n_blk = 0; n_blk < NUM_N_SUB; n_blk++) begin
            logic [31:0] cl_w    = (n_blk[0] == 1'b0) ? 32'h00000 : 32'h40000;
            logic [31:0] cl_xy   = (n_blk[0] == 1'b0) ? 32'h40000 : 32'h00000;
            logic [31:0] x_slot0 = cl_xy + 32'h20000;
            logic [31:0] x_slot1 = cl_xy + 32'h28000;
            logic [31:0] y_slot0 = cl_xy + 32'h30000;
            logic [31:0] y_slot1 = cl_xy + 32'h32000;

            // Update W base once per n_blk
            csr_write(12'h020, cl_w);

            // Transition between n_blk-1 and n_blk: drain last Y & load X_tile[0] into new XY cluster
            if (n_blk > 0) begin
                logic [31:0] prev_y_last = cl_w + 32'h32000;
                start_dma(1'b1, 32'h0200_0000 + n_blk * 32'h4000, prev_y_last, Y_PREF_BYTES);
                wait_status_clear(32'h0004, 50000, "Prefill Transition DMA Write Y_last");
                start_dma(1'b0, 32'h0100_0000, x_slot0, X_TILE_BYTES);
                wait_status_clear(32'h0004, 50000, "Prefill Transition DMA Read X0");
            end

            for (int m_blk = 0; m_blk < NUM_M_BLK; m_blk++) begin
                logic [31:0] x_cur  = (m_blk[0] == 1'b0) ? x_slot0 : x_slot1;
                logic [31:0] x_nxt  = (m_blk[0] == 1'b0) ? x_slot1 : x_slot0;
                logic [31:0] y_cur  = (m_blk[0] == 1'b0) ? y_slot0 : y_slot1;
                logic [31:0] y_prev = (m_blk[0] == 1'b0) ? y_slot1 : y_slot0;

                // Only update changing base addresses (2 CSRs!)
                csr_write(12'h040, x_cur);
                csr_write(12'h084, y_cur);

                if (m_blk == 0) begin
                    // Compute m=0 || DMA Read X[1]
                    prep_dma(1'b0, 32'h0100_0000 + X_TILE_BYTES, x_nxt, X_TILE_BYTES);
                    csr_write(12'h000, 32'h0201);
                    wait_status_clear(32'h0404, 50000, "Prefill m0 || DMA Read X1");
                end else if (m_blk < NUM_M_BLK - 1) begin
                    // Compute m || Time-Multiplexed: DMA Write Y[m-1] -> DMA Read X[m+1]
                    prep_dma(1'b1, 32'h0200_0000 + (n_blk * NUM_M_BLK + m_blk - 1) * Y_PREF_BYTES, y_prev, Y_PREF_BYTES);
                    csr_write(12'h000, 32'h0201);
                    wait_status_clear(32'h0004, 50000, "Prefill DMA Write Y_prev");
                    start_dma(1'b0, 32'h0100_0000 + (m_blk + 1) * X_TILE_BYTES, x_nxt, X_TILE_BYTES);
                    wait_status_clear(32'h0404, 50000, "Prefill Compute || DMA Read X_nxt");
                end else if (n_blk < NUM_N_SUB - 1) begin
                    // Last m_blk of n_blk: Compute || Time-Multiplexed: DMA Write Y[m-1] -> DMA Read W_sub[n+1]
                    prep_dma(1'b1, 32'h0200_0000 + (n_blk * NUM_M_BLK + m_blk - 1) * Y_PREF_BYTES, y_prev, Y_PREF_BYTES);
                    csr_write(12'h000, 32'h0201);
                    wait_status_clear(32'h0004, 50000, "Prefill DMA Write Y_prev (last m)");
                    start_dma(1'b0, (n_blk + 1) * W_SUB_BYTES, cl_xy, W_SUB_BYTES);
                    wait_status_clear(32'h0404, 50000, "Prefill Compute || DMA Read W_nxt");
                end else begin
                    // Final tile of entire layer: Compute || DMA Write Y[m-1]
                    prep_dma(1'b1, 32'h0200_0000 + (n_blk * NUM_M_BLK + m_blk - 1) * Y_PREF_BYTES, y_prev, Y_PREF_BYTES);
                    csr_write(12'h000, 32'h0201);
                    wait_status_clear(32'h0404, 50000, "Prefill Final Tile || DMA Write Y_prev");
                end
            end
        end

        // Epilogue: drain final Y tile to DRAM
        start_dma(1'b1, 32'h020F_0000, 32'h00000 + 32'h32000, Y_PREF_BYTES);
        wait_status_clear(32'h0004, 50000, "Prefill Epilogue DMA Write");
        prof_en = 1'b0;

        print_report("LLAMA-3.2-1B PREFILL (M=64, K=2048, N=2048) @ 500 MHz, Max DMA BW",
                     prof_pref, longint'(M_PREFILL) * longint'(K_DIM) * longint'(N_DIM) / 256);

        // =====================================================================
        // BENCHMARK 2: LLAMA-3.2-1B DECODE (M=1, K=2048, N=2048)
        //   Level-1 X-Stationary (X=1,152 B mirrored in both clusters)
        //   N_sub=64 (4 N-tiles = 72 KB / Cluster) -> 32 W_sub Ping-Pong
        // =====================================================================
        BENCH_ID = 2;
        prof_dec = '{default: 0};
        prof_en  = 1'b1;

        // Static CSRs programmed ONCE for Decode
        csr_write(12'h004, 32'hFFFF_0000);
        csr_write(12'h0B0, 32'd0);
        csr_write(12'h024, 32'd1);           // wt rep = 1 token
        csr_write(12'h028, K_BLKS);          // wt kblks = 128
        csr_write(12'h02C, 32'h100);
        csr_write(12'h030, NT_PER_SUB);      // 4 N-tiles
        csr_write(12'h034, 32'h100);
        csr_write(12'h044, 32'd1);           // act toks = 1
        csr_write(12'h048, 32'h10);
        csr_write(12'h04C, K_BLKS);          // 128 kblks
        csr_write(12'h050, 32'h10);          // contiguous X
        csr_write(12'h054, NT_PER_SUB);      // replay X 4 times
        csr_write(12'h080, 32'd1);           // wo MODE_FP16
        csr_write(12'h088, NT_PER_SUB);      // 4 FP16 vectors
        csr_write(12'h08C, 32'h40);
        csr_write(12'h0C0, {1'b0, 1'b0, 9'd0, 5'd1, 16'hFFFF});
        csr_write(12'h0C4, {16'(NT_PER_SUB), 16'(K_BLKS)});

        // Bootstrap: mirror tiny X (1,152 B) in both Clusters + load W_sub[0] -> Cluster A
        start_dma(1'b0, 32'h0100_0000, 32'h20000, X_DEC_BYTES);
        wait_status_clear(32'h0004, 50000, "Decode Bootstrap X_A");
        start_dma(1'b0, 32'h0100_0000, 32'h60000, X_DEC_BYTES);
        wait_status_clear(32'h0004, 50000, "Decode Bootstrap X_B");
        start_dma(1'b0, 32'h0000_0000, 32'h00000, W_SUB_BYTES);
        wait_status_clear(32'h0004, 50000, "Decode Bootstrap W0");

        for (int n_blk = 0; n_blk < NUM_N_SUB; n_blk++) begin
            logic [31:0] cl_w   = (n_blk[0] == 1'b0) ? 32'h00000 : 32'h40000;
            logic [31:0] cl_xy  = (n_blk[0] == 1'b0) ? 32'h40000 : 32'h00000;
            logic [31:0] x_cur  = cl_xy + 32'h20000;
            logic [31:0] y_cur  = cl_xy + 32'h30000;
            logic [31:0] y_prev = cl_w  + 32'h30000;

            csr_write(12'h020, cl_w);
            csr_write(12'h040, x_cur);
            csr_write(12'h084, y_cur);

            if (n_blk == 0) begin
                // Compute n=0 || DMA Read W_sub[1]
                prep_dma(1'b0, W_SUB_BYTES, cl_xy, W_SUB_BYTES);
                csr_write(12'h000, 32'h0201);
                wait_status_clear(32'h0404, 50000, "Decode n0 || DMA Read W1");
            end else if (n_blk < NUM_N_SUB - 1) begin
                // Compute n (W on cl_w) || DMA Read W_sub[n+1] (on opposite cl_xy -> 0 bank conflict!)
                // Then DMA Write Y[n-1] (only 144 B = ~3 cyc, after MAC finished -> cl_w is 100% free!)
                prep_dma(1'b0, (n_blk + 1) * W_SUB_BYTES, cl_xy, W_SUB_BYTES);
                csr_write(12'h000, 32'h0201);
                wait_status_clear(32'h0404, 50000, "Decode Compute || DMA Read W_nxt");
                start_dma(1'b1, 32'h0200_0000 + (n_blk - 1) * Y_DEC_BYTES, y_prev, Y_DEC_BYTES);
                wait_status_clear(32'h0004, 50000, "Decode DMA Write Y_prev");
            end else begin
                // Final n_blk: Compute first, then DMA Write Y[n-1] (0 starvation!)
                csr_write(12'h000, 32'h0200);
                wait_status_clear(32'h0400, 50000, "Decode Final Compute");
                start_dma(1'b1, 32'h0200_0000 + (n_blk - 1) * Y_DEC_BYTES, y_prev, Y_DEC_BYTES);
                wait_status_clear(32'h0004, 50000, "Decode Final DMA Write Y_prev");
            end
        end

        // Epilogue: drain final Decode Y
        start_dma(1'b1, 32'h0200_F000, 32'h00000 + 32'h30000, Y_DEC_BYTES);
        wait_status_clear(32'h0004, 50000, "Decode Epilogue DMA Write");
        prof_en = 1'b0;

        print_report("LLAMA-3.2-1B DECODE  (M=1,  K=2048, N=2048) @ 500 MHz, Max DMA BW",
                     prof_dec, longint'(1) * longint'(K_DIM) * longint'(N_DIM) / 256);

        $finish;
    end
endmodule
