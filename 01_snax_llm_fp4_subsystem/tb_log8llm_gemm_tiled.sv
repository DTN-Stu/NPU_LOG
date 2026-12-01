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
    logic prof_en = 1'b0;

    typedef struct {
        int total_cyc;
        int mac_active_cyc;     // PE array actually computing (dut.u_core.mac_fire_o)
        int dma_active_cyc;     // DMA busy (!dut.dma_ready)
        int dma_rd_cyc;         // DMA Read busy
        int dma_wr_cyc;         // DMA Write busy
        int both_pe_dma_cyc;    // BOTH PE array (mac_fire_o) AND DMA active simultaneously
        int pe_only_cyc;        // Only PE array active, DMA idle
        int dma_only_cyc;       // Only DMA active, PE array idle
        int both_idle_cyc;      // BOTH PE array AND DMA idle
        int fsm_drain_idle_cyc; // Subset of both_idle: Tile FSM busy (launch/drain), PE & DMA idle
        int full_sys_idle_cyc;  // Subset of both_idle: BOTH Tile FSM & DMA idle (CSR config gap)
        int overlap_rd_fsm_cyc; // DMA Read || Tile FSM busy
        int overlap_wr_fsm_cyc; // DMA Write || Tile FSM busy
    } gemm_prof_t;

    gemm_prof_t prof_a, prof_b;

    task automatic print_prof(input string title, input gemm_prof_t p, input int ideal_mac_cyc);
        real mac_util, dma_util, both_pct, idle_pct, csr_pct;
        mac_util = (p.total_cyc > 0) ? (100.0 * p.mac_active_cyc / p.total_cyc) : 0.0;
        dma_util = (p.total_cyc > 0) ? (100.0 * p.dma_active_cyc / p.total_cyc) : 0.0;
        both_pct = (p.total_cyc > 0) ? (100.0 * p.both_pe_dma_cyc / p.total_cyc) : 0.0;
        idle_pct = (p.total_cyc > 0) ? (100.0 * p.both_idle_cyc / p.total_cyc) : 0.0;
        csr_pct  = (p.total_cyc > 0) ? (100.0 * p.full_sys_idle_cyc / p.total_cyc) : 0.0;
        $display("  +------------------------------------------------------------------+");
        $display("  | CYCLE PROFILE: %-49s |", title);
        $display("  +------------------------------------------------------------------+");
        $display("  | Total GEMM Task Cycles         : %5d cyc (100.0%%)              |", p.total_cyc);
        $display("  |   1) BOTH DMA & MAC PE Active  : %5d cyc (%5.1f%%)              |", p.both_pe_dma_cyc, both_pct);
        $display("  |   2) MAC PE Only (DMA Idle)    : %5d cyc (%5.1f%%)              |", p.pe_only_cyc,
                 (p.total_cyc > 0) ? (100.0 * p.pe_only_cyc / p.total_cyc) : 0.0);
        $display("  |   3) DMA Only (MAC PE Idle)    : %5d cyc (%5.1f%%)              |", p.dma_only_cyc,
                 (p.total_cyc > 0) ? (100.0 * p.dma_only_cyc / p.total_cyc) : 0.0);
        $display("  |   4) BOTH DMA & MAC PE IDLE    : %5d cyc (%5.1f%%)              |", p.both_idle_cyc, idle_pct);
        $display("  |        - TileFSM Launch/Drain  : %5d cyc (%5.1f%%)              |", p.fsm_drain_idle_cyc,
                 (p.total_cyc > 0) ? (100.0 * p.fsm_drain_idle_cyc / p.total_cyc) : 0.0);
        $display("  |        - Full IDLE (CSR Config): %5d cyc (%5.1f%%)              |", p.full_sys_idle_cyc, csr_pct);
        $display("  +------------------------------------------------------------------+");
        $display("  | MAC PE Active Total            : %5d / %5d ideal (%5.1f%% util)|",
                 p.mac_active_cyc, ideal_mac_cyc, mac_util);
        $display("  | DMA Active Total (RD / WR)     : %5d (%3d RD + %3d WR, %5.1f%%) |",
                 p.dma_active_cyc, p.dma_rd_cyc, p.dma_wr_cyc, dma_util);
        $display("  | DMA || TileFSM Overlap (RD/WR) : %5d RD / %5d WR cyc          |",
                 p.overlap_rd_fsm_cyc, p.overlap_wr_fsm_cyc);
        $display("  +------------------------------------------------------------------+");
    endtask

    initial begin
`ifdef FST_TRACE
        $dumpfile("tb_log8llm_gemm_tiled.fst");
`else
        $dumpfile("tb_log8llm_gemm_tiled.vcd");
`endif
        $dumpvars(0, tb_log8llm_gemm_tiled);
    end

    // Live cycle-accurate hardware profiler
    always_ff @(posedge clk) begin
        if (rst_n && prof_en) begin
            logic pe_act, dma_act, fsm_act;
            pe_act  = dut.u_core.mac_fire_o;
            dma_act = !dut.dma_ready;
            fsm_act = dut.tile_fsm_busy;

            if (TEST_TH == 1) begin
                prof_a.total_cyc <= prof_a.total_cyc + 1;
                if (pe_act)  prof_a.mac_active_cyc <= prof_a.mac_active_cyc + 1;
                if (dma_act) begin
                    prof_a.dma_active_cyc <= prof_a.dma_active_cyc + 1;
                    if (dut.csr_dma_dir_q[0] == 1'b0) prof_a.dma_rd_cyc <= prof_a.dma_rd_cyc + 1;
                    else                              prof_a.dma_wr_cyc <= prof_a.dma_wr_cyc + 1;
                end
                if (pe_act && dma_act)        prof_a.both_pe_dma_cyc <= prof_a.both_pe_dma_cyc + 1;
                else if (pe_act && !dma_act)  prof_a.pe_only_cyc     <= prof_a.pe_only_cyc + 1;
                else if (!pe_act && dma_act)  prof_a.dma_only_cyc    <= prof_a.dma_only_cyc + 1;
                else begin
                    prof_a.both_idle_cyc <= prof_a.both_idle_cyc + 1;
                    if (fsm_act) prof_a.fsm_drain_idle_cyc <= prof_a.fsm_drain_idle_cyc + 1;
                    else         prof_a.full_sys_idle_cyc  <= prof_a.full_sys_idle_cyc + 1;
                end
                if (dma_act && fsm_act) begin
                    if (dut.csr_dma_dir_q[0] == 1'b0) prof_a.overlap_rd_fsm_cyc <= prof_a.overlap_rd_fsm_cyc + 1;
                    else                              prof_a.overlap_wr_fsm_cyc <= prof_a.overlap_wr_fsm_cyc + 1;
                end
            end else if (TEST_TH == 2) begin
                prof_b.total_cyc <= prof_b.total_cyc + 1;
                if (pe_act)  prof_b.mac_active_cyc <= prof_b.mac_active_cyc + 1;
                if (dma_act) begin
                    prof_b.dma_active_cyc <= prof_b.dma_active_cyc + 1;
                    if (dut.csr_dma_dir_q[0] == 1'b0) prof_b.dma_rd_cyc <= prof_b.dma_rd_cyc + 1;
                    else                              prof_b.dma_wr_cyc <= prof_b.dma_wr_cyc + 1;
                end
                if (pe_act && dma_act)        prof_b.both_pe_dma_cyc <= prof_b.both_pe_dma_cyc + 1;
                else if (pe_act && !dma_act)  prof_b.pe_only_cyc     <= prof_b.pe_only_cyc + 1;
                else if (!pe_act && dma_act)  prof_b.dma_only_cyc    <= prof_b.dma_only_cyc + 1;
                else begin
                    prof_b.both_idle_cyc <= prof_b.both_idle_cyc + 1;
                    if (fsm_act) prof_b.fsm_drain_idle_cyc <= prof_b.fsm_drain_idle_cyc + 1;
                    else         prof_b.full_sys_idle_cyc  <= prof_b.full_sys_idle_cyc + 1;
                end
                if (dma_act && fsm_act) begin
                    if (dut.csr_dma_dir_q[0] == 1'b0) prof_b.overlap_rd_fsm_cyc <= prof_b.overlap_rd_fsm_cyc + 1;
                    else                              prof_b.overlap_wr_fsm_cyc <= prof_b.overlap_wr_fsm_cyc + 1;
                end
            end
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

    // Configure DMA DRAM->TCDM CSRs without launching yet (for simultaneous 32'h0201 launch!)
    task automatic prep_dma_fill(input logic [31:0] dram_addr, input logic [31:0] tcdm_addr, input int nbytes);
        csr_write(12'h010, 32'd0);
        csr_write(12'h014, dram_addr);
        csr_write(12'h018, tcdm_addr);
        csr_write(12'h01C, nbytes);
    endtask

    // Launch DMA TCDM->DRAM (dir=1: contiguous +0x10 inside source Cluster)
    task automatic start_dma_drain(input logic [31:0] dram_addr, input logic [31:0] tcdm_addr, input int nbytes);
        csr_write(12'h010, 32'd1);
        csr_write(12'h014, dram_addr);
        csr_write(12'h018, tcdm_addr);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001); // bit [0] = DMA start
    endtask

    // Configure DMA TCDM->DRAM CSRs without launching yet (for simultaneous 32'h0201 launch!)
    task automatic prep_dma_drain(input logic [31:0] dram_addr, input logic [31:0] tcdm_addr, input int nbytes);
        csr_write(12'h010, 32'd1);
        csr_write(12'h014, dram_addr);
        csr_write(12'h018, tcdm_addr);
        csr_write(12'h01C, nbytes);
    endtask

    // =========================================================================
    // Main Verification Suite
    // =========================================================================
    initial begin
        string vec_dir;
        int fd_probe;
        fd_probe = $fopen("sim_vecs/prefill_x.hex", "r");
        if (fd_probe != 0) begin
            $fclose(fd_probe);
            vec_dir = "sim_vecs";
        end else begin
            vec_dir = "../01_snax_llm_fp4_subsystem/sim_vecs";
        end

        $readmemh({vec_dir, "/prefill_x.hex"},      pref_x);
        $readmemh({vec_dir, "/prefill_w.hex"},      pref_w);
        $readmemh({vec_dir, "/prefill_y_gold.hex"}, pref_y);

        $readmemh({vec_dir, "/decode_x.hex"},       dec_x);
        $readmemh({vec_dir, "/decode_w.hex"},       dec_w);
        $readmemh({vec_dir, "/decode_y_gold.hex"},  dec_y);

        $readmemh({vec_dir, "/ksplit_x.hex"},       ksp_x);
        $readmemh({vec_dir, "/ksplit_w.hex"},       ksp_w);
        $readmemh({vec_dir, "/ksplit_y_gold.hex"},  ksp_y);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        cpu_req_valid = 0; cpu_req_write = 0; cpu_req_addr = 0; cpu_req_wdata = 0; cpu_req_strb = 0;
        for (int i = 0; i < 32768; i++) dram_mem[i] = 8'd0;

        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // CASE A: Prefill Dynamic N-Outer + 100% Async Ping-Pong DMA (Read + Write!)
        //   M=32, K=64, N=64 -> N_sub=32 (2 N-tiles/Cluster), M_tile=16
        //   - 0 cpu_write72, 0 cpu_read72! ALL W/X loaded via DMA Read, ALL Y
        //     drained back to DRAM via DMA Write (Time-Multiplexed Half-Duplex
        //     DMA Write -> DMA Read overlapped with MAC Compute!), verified 100%
        //     directly from `dram_mem[]`!
        // =====================================================================
        TEST_TH = 1;
        $display("\n=== [CASE A] Prefill N-Outer + Async DMA Read & Write -> Verify on DRAM (M=32, K=64, N=64) ===");
        begin
            int case_err = 0;
            // Place ALL W_sub & X_tile in DRAM (0 CPU TCDM writes!)
            load_w_to_dram(16'h0000,   0, 128, 1'b0); // W_sub[0] (1,152 B)
            load_w_to_dram(16'h1000, 128, 128, 1'b0); // W_sub[1] (1,152 B)
            load_x_tile_to_dram(16'h4000, 0);         // X_tile[0] (576 B)
            load_x_tile_to_dram(16'h4800, 1);         // X_tile[1] (576 B)

            // Bootstrap: DMA preload W_sub[0] -> Cluster A @ 0x00000 & X_tile[0] -> Cluster B @ 0x42000
            prof_a = '{default: 0};
            prof_en = 1'b1;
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
                logic [31:0] dram_y0 = (n_blk == 0) ? 32'h5000  : 32'h6000;
                logic [31:0] dram_y1 = (n_blk == 0) ? 32'h5800  : 32'h6800;

                // At transition n_blk==0 -> n_blk==1:
                //   1) DMA Write Y(n0,m1) from Cluster B (0x44800) -> DRAM 0x5800
                //   2) DMA Read  X_tile[0] from DRAM 0x4000 -> Cluster A (0x02000)
                if (n_blk == 1) begin
                    start_dma_drain(32'h5800, 32'h44800, 1152);
                    wait_status_clear(32'h0004, 300, "Case A DMA Write Y(n0,m1) -> DRAM");
                    start_dma_fill(32'h4000, x_slot0, 576);
                    wait_status_clear(32'h0004, 300, "Case A DMA Read X_tile[0] -> Cluster A");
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

                    // ASYNC DOUBLE-BUFFERING + TIME-MULTIPLEXED HALF-DUPLEX DMA:
                    if (m_blk == 0) begin
                        // Compute m_blk=0 while Async DMA Read preloads X_tile[1] -> x_slot1!
                        prep_dma_fill(32'h4800, x_slot1, 576);
                        csr_write(12'h000, 32'h0201); // SIMULTANEOUS tile_start + dma_start!
                        wait_status_clear(32'h0404, 500, "Case A Async (Compute m0 || DMA Read X1)");
                    end else if (n_blk == 0) begin
                        // Compute (n0, m1) on Cluster A while Half-Duplex DMA runs BACK-TO-BACK:
                        //   1) DMA Write Y(n0, m0) from Cluster B (0x44000) -> DRAM 0x5000
                        //   2) DMA Read  W_sub[1]  from DRAM 0x1000 -> Cluster B (0x40000)
                        prep_dma_drain(dram_y0, y_slot0, 1152);
                        csr_write(12'h000, 32'h0201); // SIMULTANEOUS tile_start + dma_write!
                        wait_status_clear(32'h0004, 300, "Case A Async DMA Write Y(n0,m0) || Compute");
                        start_dma_fill(32'h1000, 32'h40000, 1152);
                        wait_status_clear(32'h0404, 500, "Case A Async DMA Read W1 || Compute (n0,m1)");
                    end else begin
                        // Final tile (n1, m1): Compute while Async DMA Write drains Y(n1, m0) -> DRAM 0x6000!
                        prep_dma_drain(dram_y0, y_slot0, 1152);
                        csr_write(12'h000, 32'h0201); // SIMULTANEOUS tile_start + dma_write!
                        wait_status_clear(32'h0404, 500, "Case A Async (Compute n1m1 || DMA Write Y_n1m0)");
                    end
                end
            end

            // Epilogue: DMA Write final tile Y(n1, m1) from Cluster A (0x04800) -> DRAM 0x6800
            start_dma_drain(32'h6800, 32'h04800, 1152);
            wait_status_clear(32'h0004, 300, "Case A Epilogue DMA Write Y(n1,m1) -> DRAM");
            prof_en = 1'b0;

            // Verify ALL 2,048 FP16 outputs DIRECTLY FROM DRAM (0 cpu_read72!)
            for (int n_blk = 0; n_blk < 2; n_blk++) begin
                for (int m_blk = 0; m_blk < 2; m_blk++) begin
                    int dram_y_base = (n_blk == 0) ? ((m_blk == 0) ? 16'h5000 : 16'h5800)
                                                   : ((m_blk == 0) ? 16'h6000 : 16'h6800);
                    for (int nt = 0; nt < 2; nt++) begin
                        for (int tok = 0; tok < 16; tok++) begin
                            int vec_idx = nt * 16 + tok;
                            for (int w = 0; w < 4; w++) begin
                                int word_byte = dram_y_base + (vec_idx * 4 + w) * 9;
                                for (int e = 0; e < 4; e++) begin
                                    int m_g = m_blk * 16 + tok;
                                    int n_g = n_blk * 32 + nt * 16 + w * 4 + e;
                                    logic [15:0] got_h = {dram_mem[word_byte + e*2 + 1],
                                                          dram_mem[word_byte + e*2]};
                                    logic [15:0] exp_h = pref_y[m_g * 64 + n_g];
                                    if (got_h !== exp_h) begin
                                        if (case_err < 5)
                                            $display("[FAIL] Case A DRAM Y[%0d,%0d]: got 0x%04x exp 0x%04x",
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
            if (case_err == 0) begin
                $display("[PASS] CASE A: 2,048 / 2,048 DRAM FP16 BIT-EXACT!");
                print_prof("CASE A Prefill (M=32, K=64, N=64)", prof_a, 512);
            end
        end

        // =====================================================================
        // CASE B: Decode Level-1 X-Stat + True Ping-Pong DMA (Read + Write -> DRAM!)
        // =====================================================================
        TEST_TH = 2;
        $display("\n=== [CASE B] Decode M=1 + Async DMA Read & Write -> Verify on DRAM (64 FP16) ===");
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
            prof_b = '{default: 0};
            prof_en = 1'b1;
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

                // SIMULTANEOUS TRUE PING-PONG:
                if (n_blk == 0) begin
                    // Launch DMA Read (W_sub[1] -> Cluster B) || TileFSM (W_sub[0] on Cluster A)
                    prep_dma_fill(32'h3000, 32'h40000, 1152);
                    csr_write(12'h000, 32'h0201); // SIMULTANEOUS bit[9]=tile_start + bit[0]=dma_start!
                    wait_status_clear(32'h0404, 500, "Case B Simultaneous Ping-Pong (Read W1 || Compute n0)");
                end else begin
                    // Launch DMA Write (Y[n0] 0x44000 -> DRAM 0x7000, 72 B) || TileFSM (W_sub[1] on Cluster B)
                    prep_dma_drain(32'h7000, 32'h44000, 72);
                    csr_write(12'h000, 32'h0201);
                    wait_status_clear(32'h0404, 500, "Case B Simultaneous (DMA Write Y_n0 || Compute n1)");
                end
            end

            // Epilogue: DMA Write Y[n1] (0x04000 -> DRAM 0x7100, 72 B)
            start_dma_drain(32'h7100, 32'h04000, 72);
            wait_status_clear(32'h0004, 300, "Case B Epilogue DMA Write Y_n1 -> DRAM");
            prof_en = 1'b0;

            // Check ALL 64 Decode FP16 outputs DIRECTLY FROM DRAM
            for (int n_blk = 0; n_blk < 2; n_blk++) begin
                int dram_y_base = (n_blk == 0) ? 16'h7000 : 16'h7100;
                for (int nt = 0; nt < 2; nt++) begin
                    for (int w = 0; w < 4; w++) begin
                        int word_byte = dram_y_base + (nt * 4 + w) * 9;
                        for (int e = 0; e < 4; e++) begin
                            int n_g = n_blk * 32 + nt * 16 + w * 4 + e;
                            logic [15:0] got_h = {dram_mem[word_byte + e*2 + 1],
                                                  dram_mem[word_byte + e*2]};
                            logic [15:0] exp_h = dec_y[n_g];
                            if (got_h !== exp_h) begin
                                $display("[FAIL] Case B DRAM Y[0,%0d]: got 0x%04x exp 0x%04x",
                                         n_g, got_h, exp_h);
                                case_err++;
                                err_cnt++;
                            end
                        end
                    end
                end
            end
            if (case_err == 0) begin
                $display("[PASS] CASE B: 64 / 64 DRAM Decode FP16 BIT-EXACT!");
                print_prof("CASE B Decode (M=1, K=64, N=64)", prof_b, 16);
            end
        end

        // =====================================================================
        // CASE C: K-Split Raw O_32b Save + Pre-load -> DMA Write Final Y to DRAM!
        // =====================================================================
        TEST_TH = 3;
        $display("\n=== [CASE C] K-Split Raw O_32b Save & Pre-load -> DMA Write to DRAM (256 FP16) ===");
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

            // DMA Write final FP16 Y (64 words = 576 B) from TCDM 0x46000 -> DRAM 0x7400
            start_dma_drain(32'h7400, 32'h46000, 576);
            wait_status_clear(32'h0004, 300, "Case C DMA Write Final Y -> DRAM");

            // Check ALL 256 K-Split FP16 outputs DIRECTLY FROM DRAM
            for (int tok = 0; tok < 16; tok++) begin
                for (int w = 0; w < 4; w++) begin
                    int word_byte = 16'h7400 + (tok * 4 + w) * 9;
                    for (int e = 0; e < 4; e++) begin
                        int n_g = w * 4 + e;
                        logic [15:0] got_h = {dram_mem[word_byte + e*2 + 1],
                                              dram_mem[word_byte + e*2]};
                        logic [15:0] exp_h = ksp_y[tok * 16 + n_g];
                        if (got_h !== exp_h) begin
                            if (case_err < 5)
                                $display("[FAIL] Case C DRAM Y[%0d,%0d]: got 0x%04x exp 0x%04x",
                                         tok, n_g, got_h, exp_h);
                            case_err++;
                            err_cnt++;
                        end
                    end
                end
            end
            if (case_err == 0)
                $display("[PASS] CASE C: 256 / 256 DRAM K-Split FP16 outputs 100%% BIT-EXACT vs Python!");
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
