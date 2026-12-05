// =============================================================================
// Testbench: tb_log8llm_llama3_1b_prefill_window_gls.sv
// Description: Full-Shape Real-Weight Llama-3.2-1B Layer 0
//   (d_model=2048, d_ff=8192, H_q=32, H_kv=8, d_h=64) Prefill M=16
//   Windowed SAIF Post-P&R Zero-Delay GLS @ 500 MHz (`log8llm_top_pnr.v`)
//   - 25.6 GB/s LPDDR5-6400 token-bucket DRAM throttle @ 500 MHz
//   - Boundary CSR/DRAM/IRQ X-monitor (X_ERRORS == 0)
//   - Warm-up phase -> $stop (with +SAIF_WIN=1) -> Steady-state window -> $stop
// =============================================================================
`timescale 1ns/1ps

module tb_log8llm_llama3_1b_prefill_window_gls;
    localparam int unsigned DATA_WIDTH  = 72;
    localparam int unsigned STRB_WIDTH  = 9;
    localparam int unsigned ADDR_WIDTH  = 32;
    localparam int unsigned DRAM_DATA_W = 512;
    localparam int unsigned DRAM_SIZE   = 40 * 1024 * 1024; // 40 MB

    // Token-Bucket DRAM Bandwidth Throttle (@ 500 MHz, Peak = 32,000 MB/s)
    localparam int BW_PEAK_MBPS = 32000;
    localparam int TOKEN_CAP    = BW_PEAK_MBPS * 2;
    int bw_target_mbps = 25600; // 25.6 GB/s LPDDR5-6400

    // Real Llama-3.2-1B 40 MB DRAM Memory Map (matching llama3_1b_e2e_verify.py)
    localparam logic [31:0] DRAM_X_IN     = 32'h0000_0000;
    localparam logic [31:0] DRAM_GAMMA1   = 32'h0000_2000;
    localparam logic [31:0] DRAM_GAMMA2   = 32'h0000_4000;
    localparam logic [31:0] DRAM_ROPE_Q   = 32'h0000_6000;
    localparam logic [31:0] DRAM_ROPE_K   = 32'h0000_8000;
    localparam logic [31:0] DRAM_K_CACHE  = 32'h0001_0000;
    localparam logic [31:0] DRAM_V_CACHE  = 32'h0002_0000;
    localparam logic [31:0] DRAM_WQ       = 32'h0010_0000;
    localparam logic [31:0] DRAM_WGATE    = 32'h0118_0000;
    localparam logic [31:0] DRAM_Q_OUT    = 32'h0250_5000;
    localparam logic [31:0] DRAM_TMP_X    = 32'h0250_8000;

    // Ping-Pong Disjoint TCDM Map (Cluster A: 0x00000..0x3FFFF, Cluster B: 0x40000..0x7FFFF)
    // Cluster A
    localparam logic [31:0] TCDM_W_PING   = 32'h00000; // 0x10000 span (36,864 B)
    localparam logic [31:0] TCDM_X_NORM_A = 32'h10000; // 0x08000 span (18,432 B: M=16, K=2048)
    localparam logic [31:0] TCDM_Y_A      = 32'h18000; // 0x01000 span
    localparam logic [31:0] TCDM_OPB_A    = 32'h1A000; // 0x01000 span (SFU OpB Chunk 1)
    localparam logic [31:0] TCDM_GAMMA1   = 32'h20000; // 0x02000 span (4,608 B)
    localparam logic [31:0] TCDM_K_BUF    = 32'h24000; // 0x00800 span (1,152 B)
    localparam logic [31:0] TCDM_V_BUF    = 32'h25000; // 0x00800 span (1,152 B)

    // Cluster B
    localparam logic [31:0] TCDM_W_PONG   = 32'h40000; // 0x10000 span (36,864 B)
    localparam logic [31:0] TCDM_X_NORM_B = 32'h50000; // 0x08000 span (18,432 B: M=16, K=2048)
    localparam logic [31:0] TCDM_OPB_B    = 32'h5A000; // 0x01000 span (SFU OpB Chunk 0)
    localparam logic [31:0] TCDM_X_IN     = 32'h60000; // 0x02000 span (4,608 B)
    localparam logic [31:0] TCDM_Q_FA     = 32'h62000; // 0x00400 span (M=16, d_h=64: 576 B)
    localparam logic [31:0] TCDM_P_FA     = 32'h63000; // 0x00400 span
    localparam logic [31:0] TCDM_O32_FA   = 32'h64000; // 0x02000 span (4 dv * 0x800)
    localparam logic [31:0] TCDM_O_ATTN   = 32'h68000; // 0x00400 span
    localparam logic [31:0] TCDM_RMS_OUT  = 32'h6A000; // 0x00800 span

    logic clk   = 1'b0;
    logic rst_n = 1'b0;
    always #1 clk = ~clk; // 500 MHz (2.000 ns period)

    logic                     csr_req_valid, csr_req_ready, csr_req_write;
    logic [11:0]              csr_req_addr;
    logic [31:0]              csr_req_wdata;
    logic                     csr_rsp_valid;
    logic [31:0]              csr_rsp_rdata;

    logic                     dram_req_valid, dram_req_ready, dram_req_write;
    logic [ADDR_WIDTH-1:0]    dram_req_addr;
    logic [DRAM_DATA_W-1:0]   dram_req_wdata;
    logic [DRAM_DATA_W/8-1:0] dram_req_strb;
    logic                     dram_rsp_valid;
    logic [DRAM_DATA_W-1:0]   dram_rsp_rdata;
    logic                     irq_done;

    // Gate-level DUT instantiation (NO parameter overrides, ZERO RTL probes)
    log8llm_top dut (
        .clk                  (clk),
        .rst_n                (rst_n),
        .csr_req_valid_i      (csr_req_valid),
        .csr_req_ready_o      (csr_req_ready),
        .csr_req_write_i      (csr_req_write),
        .csr_req_addr_i       (csr_req_addr),
        .csr_req_wdata_i      (csr_req_wdata),
        .csr_rsp_valid_o      (csr_rsp_valid),
        .csr_rsp_rdata_o      (csr_rsp_rdata),
        .cpu_tcdm_req_valid_i (1'b0),
        .cpu_tcdm_req_ready_o (),
        .cpu_tcdm_req_addr_i  (32'd0),
        .cpu_tcdm_req_write_i (1'b0),
        .cpu_tcdm_req_wdata_i (72'd0),
        .cpu_tcdm_req_strb_i  (9'd0),
        .cpu_tcdm_rsp_valid_o (),
        .cpu_tcdm_rsp_rdata_o (),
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

    // Cycle counter & boundary X-propagation monitor
    longint unsigned cyc_total = 0;
    int unsigned x_err_cnt = 0;
    always @(posedge clk) begin
        if (rst_n) begin
            cyc_total <= cyc_total + 1;
            if (^csr_req_ready === 1'bx || ^csr_rsp_valid === 1'bx ||
                ^dram_req_valid === 1'bx || irq_done === 1'bx) begin
                if (x_err_cnt < 10)
                    $display("[X-ERR] cyc=%0d csr_rdy=%b csr_rsp_v=%b dram_v=%b irq=%b",
                             cyc_total, csr_req_ready, csr_rsp_valid, dram_req_valid, irq_done);
                x_err_cnt++;
            end
            if (dram_req_valid && dram_req_ready && dram_req_write) begin
                if (^dram_req_addr === 1'bx || ^dram_req_strb === 1'bx) begin
                    if (x_err_cnt < 10)
                        $display("[X-ERR] cyc=%0d DRAM write X in addr/strb", cyc_total);
                    x_err_cnt++;
                end else begin
                    for (int b = 0; b < 64; b++) begin
                        if (dram_req_strb[b] && (^dram_req_wdata[b*8 +: 8] === 1'bx)) begin
                            if (x_err_cnt < 10)
                                $display("[X-ERR] cyc=%0d DRAM write X byte=%0d addr=0x%08x",
                                         cyc_total, b, dram_req_addr);
                            x_err_cnt++;
                        end
                    end
                end
            end
        end
    end

    // 40 MB Byte-Addressable Mock DRAM with 25.6 GB/s LPDDR5-6400 Token-Bucket Throttle
    logic [7:0] dram_mem [0:DRAM_SIZE-1];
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
            if (dram_req_valid && dram_req_ready) begin
                int unsigned base_b;
                base_b = {dram_req_addr[25:6], 6'd0};
                if (dram_req_write) begin
                    for (int b = 0; b < 64; b++)
                        if (dram_req_strb[b] && (base_b + b < DRAM_SIZE))
                            dram_mem[base_b + b] <= dram_req_wdata[b*8 +: 8];
                end else begin
                    dram_rsp_valid <= 1'b1;
                    for (int b = 0; b < 64; b++)
                        dram_rsp_rdata[b*8 +: 8] <= (base_b + b < DRAM_SIZE) ? dram_mem[base_b + b] : 8'd0;
                end
            end
        end
    end

    // Helpers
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
            if (^st === 1'bx) begin
                $display("[FAIL] X detected in CSR status during %s (status=0x%08x) at cyc=%0d", tag, st, cyc_total);
                $finish;
            end
            cyc++;
            if (cyc > max_cyc) begin
                $display("[FAIL] Timeout waiting for %s (status=0x%08x) at cyc=%0d", tag, st, cyc_total);
                $finish;
            end
        end while ((st & mask) != 32'd0);
    endtask

    task automatic run_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
        csr_write(12'h000, 32'h0001);
        wait_status_clear(32'h0004, 100000, "DMA");
    endtask

    task automatic prep_dma(input logic dir_wr, input logic [31:0] dram_a, input logic [31:0] tcdm_a, input int nbytes);
        csr_write(12'h010, {31'd0, dir_wr});
        csr_write(12'h014, dram_a);
        csr_write(12'h018, tcdm_a);
        csr_write(12'h01C, nbytes);
    endtask

    function automatic logic [31:0] pack_c0(
        input logic        preload,
        input logic [4:0]  num_dv,
        input logic        row_start,
        input logic        keep_dm,
        input logic [1:0]  op_mode,
        input logic [4:0]  m_toks,
        input logic [15:0] last_mask
    );
        return {1'b0, preload, num_dv, row_start, keep_dm, op_mode, m_toks, last_mask};
    endfunction

    // Stage Helper: RMSNorm (D=2048 -> 128 vecs -> SLQ [C1] -> 128 pkts Log8-FP4)
    task automatic run_rmsnorm_2048(
        input logic [31:0] x_base,
        input logic [31:0] gamma_base,
        input logic [31:0] y_base,
        input logic [31:0] wo_stride
    );
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        csr_write(12'h0B0, {16'd128, 10'd0, 3'd2, 1'b0, 1'b0, 1'b1}); // nvecs=128, RMSNorm, SLQ
        csr_write(12'h0B4, 32'h3A00_0000); // 1/2048 in IEEE FP32
        csr_write(12'h0B8, 32'h3727_C5AC); // eps = 1e-5 in IEEE FP32

        csr_write(12'h064, x_base);
        csr_write(12'h068, 32'd128);
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);
        csr_write(12'h074, 32'd0);
        csr_write(12'h078, gamma_base);
        csr_write(12'h07C, 32'h40);

        csr_write(12'h080, 32'd0); // MODE_FP4
        csr_write(12'h084, y_base);
        csr_write(12'h088, 32'd128);
        csr_write(12'h08C, wo_stride);

        csr_write(12'h060, 32'd0);
        csr_write(12'h000, 32'h0028);
        wait_status_clear(32'h0020, 20000, "RMSNorm2048 P1");

        csr_write(12'h060, 32'd1);
        csr_write(12'h000, 32'h0018);
        wait_status_clear(32'h00E0, 20000, "RMSNorm2048 P2");
        csr_write(12'h0B0, 32'd0);
    endtask

    // Stage Helper: Prefill M=16 FlashAttention Head (d_h=64, N_KV=32 [2 kv blks], Auto-dv=4)
    task automatic run_prefill_fa_16_dh64(input logic [31:0] q_base, input logic [31:0] o_base);
        csr_write(12'h0B0, 32'd0);
        csr_write(12'h000, 32'h0080); // attn_clear

        for (int kv = 0; kv < 2; kv++) begin
            logic is_first = (kv == 0);
            logic is_last  = (kv == 1);

            // Launch 1: QK^T (16x64 x 64x16 -> 16x16) + Exp-Free Softmax [C3] -> P_tile
            csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b1, 1'b0, 1'b0, is_first, 2'd1});
            csr_write(12'h020, TCDM_K_BUF + kv * 32'h400);
            csr_write(12'h024, 32'd16);
            csr_write(12'h028, 32'd4);      // d_h=64 -> k_blks=4
            csr_write(12'h02C, 32'h100);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, q_base);
            csr_write(12'h044, 32'd16);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd4);
            csr_write(12'h050, 32'h100);
            csr_write(12'h054, 32'd1);
            csr_write(12'h080, 32'd0);
            csr_write(12'h084, TCDM_P_FA);
            csr_write(12'h088, 32'd16);
            csr_write(12'h08C, 32'h10);
            csr_write(12'h0C0, pack_c0(1'b0, 5'd1, is_first, 1'b0, 2'd1, 5'd16, 16'hFFFF));
            csr_write(12'h0C4, {16'd1, 16'd4});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 10000, "FA Prefill QK");

            // Launch 2: Auto-dv=4 P*V + Rescale -> O_32b (kv=0) or 1/l + SLQ [C1] -> O (kv=1)
            csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, is_last ? 2'd2 : 2'd3});
            csr_write(12'h020, TCDM_V_BUF + kv * 32'h400);
            csr_write(12'h024, 32'd16);
            csr_write(12'h028, 32'd1);
            csr_write(12'h02C, 32'h400);
            csr_write(12'h030, 32'd1);
            csr_write(12'h034, 32'h100);
            csr_write(12'h040, TCDM_P_FA);
            csr_write(12'h044, 32'd16);
            csr_write(12'h048, 32'h10);
            csr_write(12'h04C, 32'd1);
            csr_write(12'h050, 32'h100);
            csr_write(12'h054, 32'd1);
            csr_write(12'h060, 32'd0);
            csr_write(12'h064, TCDM_O32_FA);
            csr_write(12'h068, 32'd32);
            csr_write(12'h06C, 32'h40);
            csr_write(12'h070, 32'd1);
            csr_write(12'h080, is_last ? 32'd0  : 32'd1);
            csr_write(12'h084, is_last ? o_base : TCDM_O32_FA);
            csr_write(12'h088, is_last ? 32'd16 : 32'd32);
            csr_write(12'h08C, is_last ? 32'h10 : 32'h40);
            csr_write(12'h0C8, 32'h100);
            csr_write(12'h0CC, 32'h800);
            csr_write(12'h0D0, is_last ? 32'h100 : 32'h800);
            csr_write(12'h0C0, pack_c0(!is_first, 5'd4, 1'b0, 1'b1, is_last ? 2'd2 : 2'd3, 5'd16, 16'hFFFF));
            csr_write(12'h0C4, {16'd1, 16'd1});
            csr_write(12'h000, 32'h0200);
            wait_status_clear(32'h0400, 10000, "FA Prefill PV");
        end
    endtask

    initial begin
        string bin_path;
        int fd_in, nread;
        bit saif_win;
        longint unsigned c_win_start, c_gemm, c_fa, c_rms, c_win_total;

        void'($value$plusargs("DRAM_BW_MBPS=%d", bw_target_mbps));
        saif_win = $test$plusargs("SAIF_WIN");

        bin_path = "../../../01_snax_llm_fp4_subsystem/sim_vecs/llama3_1b_dram_init.bin";
        fd_in = $fopen(bin_path, "rb");
        if (fd_in == 0) begin
            bin_path = "sim_vecs/llama3_1b_dram_init.bin";
            fd_in = $fopen(bin_path, "rb");
        end
        if (fd_in == 0) begin
            $display("[FAIL] Cannot open llama3_1b_dram_init.bin!");
            $finish;
        end
        nread = $fread(dram_mem, fd_in);
        $fclose(fd_in);
        $display("\n=== [LLAMA-3.2-1B PREFILL WINDOW GLS @ 500MHz] Loaded %0d B (%s) | BW=%.1f GB/s ===",
                 nread, bin_path, real'(bw_target_mbps)/1000.0);

        csr_req_valid = 0; csr_req_write = 0; csr_req_addr = 0; csr_req_wdata = 0;
        rst_n = 1'b0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // =====================================================================
        // WARM-UP PHASE (BEFORE SAIF CAPTURE)
        // =====================================================================
        run_dma(1'b0, DRAM_X_IN,    TCDM_X_IN,   4608);
        run_dma(1'b0, DRAM_GAMMA1,  TCDM_GAMMA1, 4608);
        run_dma(1'b0, DRAM_ROPE_Q,               TCDM_OPB_B, 1152);
        run_dma(1'b0, DRAM_ROPE_Q + 32'd1152,    TCDM_OPB_A, 1152);
        run_dma(1'b0, DRAM_K_CACHE, TCDM_K_BUF,  1152);
        run_dma(1'b0, DRAM_V_CACHE, TCDM_V_BUF,  1152);

        // Build real M=16, K=2048 (18,432 B) Log8-FP4 activations in tile-major layout
        if ($test$plusargs("FAST_WARMUP")) begin
            int fd_xn, n_xn;
            logic [7:0] xnorm_buf [0:18431];
            fd_xn = $fopen("sim_vecs/x_norm_18kb.bin", "rb");
            if (fd_xn == 0) begin
                $display("[FAIL] Cannot open sim_vecs/x_norm_18kb.bin!");
                $finish;
            end
            n_xn = $fread(xnorm_buf, fd_xn);
            $fclose(fd_xn);
            for (int i = 0; i < 18432; i++) dram_mem[DRAM_TMP_X + i] = xnorm_buf[i];
            $display("  [FAST_WARMUP] Loaded %0d B precomputed real X_norm -> DMA to Cluster B & A", n_xn);
            run_dma(1'b0, DRAM_TMP_X, TCDM_X_NORM_B, 18432);
            run_dma(1'b0, DRAM_TMP_X, TCDM_X_NORM_A, 18432);
        end else begin
            for (int m = 0; m < 16; m++) begin
                run_rmsnorm_2048(TCDM_X_IN, TCDM_GAMMA1, TCDM_X_NORM_B + m * 32'h10, 32'h100);
            end
            // Mirror X_norm_B (Cluster B) -> Cluster A (X_norm_A) for 0-contention Ping-Pong GEMM
            run_dma(1'b1, DRAM_TMP_X, TCDM_X_NORM_B, 18432);
            if ($test$plusargs("DUMP_X_NORM")) begin
                int fd_xn;
                fd_xn = $fopen("sim_vecs/x_norm_18kb.bin", "wb");
                for (int i = 0; i < 18432; i++) $fwrite(fd_xn, "%c", dram_mem[DRAM_TMP_X + i]);
                $fclose(fd_xn);
                $display("  [DUMP_X_NORM] Saved 18432 B real hardware X_norm to sim_vecs/x_norm_18kb.bin");
            end
            run_dma(1'b0, DRAM_TMP_X, TCDM_X_NORM_A, 18432);
        end

        // Preload initial Ping Weight Chunk (nt_sub=2, k_blks=128 = 36,864 B) from real DRAM_WQ
        run_dma(1'b0, DRAM_WQ, TCDM_W_PING, 36864);

        $display("=== [WARMUP COMPLETE] cyc=%0d X_ERRORS=%0d -> Entering Steady-State Window ===",
                 cyc_total, x_err_cnt);

        if (saif_win) $stop; // <-- SAIF WINDOW START HOOK

        // =====================================================================
        // STEADY-STATE MEASUREMENT WINDOW (SAIF ON)
        // =====================================================================
        c_win_start = cyc_total;

        // 1. Full-Shape Prefill GEMM + Overlapped Ping-Pong DMA (2 chunks: M=16, K=2048, nt_sub=2)
        //    + Fused SFU (RoPE) + SLQ [C1] Writeback
        csr_write(12'h004, {16'hFFFF, 8'hD0, 2'd0, 1'b0, 1'b0, 1'b0, 1'b0, 2'd0});
        csr_write(12'h0B0, {16'd1, 10'd0, 3'd3, 1'b0, 1'b1, 1'b1}); // Fused RoPE + SLQ (out_fp16=0)
        csr_write(12'h060, 32'd0);
        csr_write(12'h068, 32'd32); // nt_sub*16 = 32 vectors
        csr_write(12'h06C, 32'h40);
        csr_write(12'h070, 32'd1);
        csr_write(12'h074, 32'd0);

        csr_write(12'h024, 32'd16);
        csr_write(12'h028, 32'd128); // K=2048 -> k_blks=128
        csr_write(12'h02C, 32'h100);
        csr_write(12'h030, 32'd2);   // nt_sub=2
        csr_write(12'h034, 32'h100);

        csr_write(12'h044, 32'd16);
        csr_write(12'h048, 32'h10);
        csr_write(12'h04C, 32'd128);
        csr_write(12'h050, 32'h100);
        csr_write(12'h054, 32'd2);

        csr_write(12'h080, 32'd0);   // MODE_FP4 (SLQ [C1])
        csr_write(12'h088, 32'd32);
        csr_write(12'h08C, 32'h10);

        csr_write(12'h0C0, pack_c0(1'b0, 5'd1, 1'b0, 1'b0, 2'd0, 5'd16, 16'hFFFF));
        csr_write(12'h0C4, {16'd2, 16'd128});

        // Chunk 0: W_ping (Cluster A) x X_norm_B (Cluster B) + RoPE -> TCDM_Q_FA || DMA Read W_pong (Cluster B)
        csr_write(12'h020, TCDM_W_PING);
        csr_write(12'h040, TCDM_X_NORM_B);
        csr_write(12'h064, TCDM_OPB_B);
        csr_write(12'h084, TCDM_Q_FA);
        prep_dma(1'b0, DRAM_WQ + 32'd36864, TCDM_W_PONG, 36864);
        csr_write(12'h000, 32'h0209); // mac_start(0x200) | rd_start(0x008) | dma_start(0x001)
        wait_status_clear(32'h04E4, 100000, "Win GEMM Chunk0 || DMA Pong");

        // Chunk 1: W_pong (Cluster B) x X_norm_A (Cluster A) + RoPE -> TCDM_Y_A || DMA Read W_gate -> W_ping
        csr_write(12'h020, TCDM_W_PONG);
        csr_write(12'h040, TCDM_X_NORM_A);
        csr_write(12'h064, TCDM_OPB_A);
        csr_write(12'h084, TCDM_Y_A);
        prep_dma(1'b0, DRAM_WGATE, TCDM_W_PING, 36864);
        csr_write(12'h000, 32'h0209);
        wait_status_clear(32'h04E4, 100000, "Win GEMM Chunk1 || DMA Ping");
        csr_write(12'h0B0, 32'd0);

        // Assemble real 2nd half of Q (d_h=64) into TCDM_Q_FA + 0x200 & write Q checkpoint
        run_dma(1'b1, DRAM_Q_OUT, TCDM_Y_A,          288);
        run_dma(1'b0, DRAM_Q_OUT, TCDM_Q_FA + 32'h200, 288);
        c_gemm = cyc_total - c_win_start;
        $display("  [Win 1/3] Prefill GEMM+DMA+SFU(RoPE)+SLQ DONE (cycles=%0d)", c_gemm);

        // 2. Full-Shape Prefill FlashAttention (M=16, d_h=64, N_KV=32 [2 blks], Auto-dv=4)
        run_prefill_fa_16_dh64(TCDM_Q_FA, TCDM_O_ATTN);
        c_fa = cyc_total - c_win_start - c_gemm;
        $display("  [Win 2/3] Prefill FlashAttention (M=16, d_h=64, Auto-dv=4) DONE (cycles=%0d)", c_fa);

        // 3. Full-Shape Input RMSNorm + SLQ (K=2048, 2-pass)
        run_rmsnorm_2048(TCDM_X_IN, TCDM_GAMMA1, TCDM_RMS_OUT, 32'h10);
        c_rms = cyc_total - c_win_start - c_gemm - c_fa;
        $display("  [Win 3/3] Input RMSNorm (K=2048) + SLQ [C1] DONE (cycles=%0d)", c_rms);

        c_win_total = cyc_total - c_win_start;
        $display("  [CHECK] DRAM_Q_OUT[0..7]=%02x%02x%02x%02x_%02x%02x%02x%02x",
                 dram_mem[DRAM_Q_OUT+7], dram_mem[DRAM_Q_OUT+6], dram_mem[DRAM_Q_OUT+5], dram_mem[DRAM_Q_OUT+4],
                 dram_mem[DRAM_Q_OUT+3], dram_mem[DRAM_Q_OUT+2], dram_mem[DRAM_Q_OUT+1], dram_mem[DRAM_Q_OUT+0]);
        $display("=== [WINDOW COMPLETE] GEMM=%0d FA=%0d RMSNorm=%0d TOTAL_WINDOW_CYCLES=%0d X_ERRORS=%0d ===",
                 c_gemm, c_fa, c_rms, c_win_total, x_err_cnt);

        if (saif_win) $stop; // <-- SAIF WINDOW END HOOK
        $finish;
    end
endmodule
